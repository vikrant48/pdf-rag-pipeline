import os
import time
import logging
from typing import List, Tuple
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_groq import ChatGroq
from langchain_core.language_models.fake import FakeListLLM

from index import IndexBundle
from retrieve import hybrid_search
from rerank import rerank_results
from context import build_context, count_tokens

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

class RAGChain:
    """
    Encapsulates a QA generation chain structured with LCEL and featuring 
    an instance-level conversation memory for multi-turn dialogue.
    """

    def __init__(
        self, 
        index_bundle: IndexBundle, 
        model_name: str = None, 
        temperature: float = None,
        k: int = None,
        rrf_k: int = None,
        rerank_top_n: int = None,
        max_tokens: int = None
    ):
        self.index_bundle = index_bundle
        
        # Load hyperparameters from environment or default parameters
        self.model_name = model_name or os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        temp_env = os.getenv("LLM_TEMPERATURE", "0.2")
        self.temperature = temperature if temperature is not None else float(temp_env)
        
        self.k = k if k is not None else int(os.getenv("RETRIEVAL_K", "15"))
        self.rrf_k = rrf_k if rrf_k is not None else int(os.getenv("RRF_K", "60"))
        self.rerank_top_n = rerank_top_n if rerank_top_n is not None else int(os.getenv("RERANK_TOP_N", "5"))
        self.max_tokens = max_tokens if max_tokens is not None else int(os.getenv("MAX_TOKENS", "2000"))

        # Build the LLM instance
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key or "your_groq_api_key" in groq_api_key:
            logger.warning("GROQ_API_KEY is not defined or is placeholder. Using FakeListLLM for verification.")
            self.llm = FakeListLLM(responses=[
                "This is a fake response about photosynthesis. Green plants use sunlight.",
                "This is a second fake response about photosynthesis."
            ])
        else:
            fallback_models_env = os.getenv("FALLBACK_LLM_MODELS", "llama-3.1-8b-instant,groq/compound,openai/gpt-oss-20b")
            fallback_model_names = [m.strip() for m in fallback_models_env.split(",") if m.strip()]
            fallback_model_names = [m for m in fallback_model_names if m != self.model_name]
            model_names = [self.model_name] + fallback_model_names

            # Every model except the last fails over immediately (max_retries=0) so a
            # rate limit (429) switches to the next model instead of waiting. The last
            # model has nowhere to fall back to, so it lets the Groq client retry
            # (which honours the server's retry-after header).
            last_model_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
            # Per-call timeout so a stuck model fails over instead of hanging
            request_timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "30"))
            logger.info(
                f"Initializing ChatGroq: primary={self.model_name}, fallbacks={fallback_model_names} "
                f"(temp={self.temperature}, last-model retries={last_model_retries})..."
            )
            llms = [
                ChatGroq(
                    model=m,
                    temperature=self.temperature,
                    groq_api_key=groq_api_key,
                    max_retries=last_model_retries if i == len(model_names) - 1 else 0,
                    timeout=request_timeout
                )
                for i, m in enumerate(model_names)
            ]
            self.llm = llms[0].with_fallbacks(llms[1:]) if len(llms) > 1 else llms[0]

        # Build prompt template
        self.prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant. Use the following context and chat history to answer "
            "the user's question. If you do not know the answer, state that you do not know.\n\n"
            "Context:\n{context}\n\n"
            "Chat History:\n{chat_history_str}\n\n"
            "Question: {question}\n"
            "Answer:"
        )

        # Assemble the LCEL chain
        self.chain = self._build_lcel_chain()

    def _build_lcel_chain(self):
        """Assembles the retrieval-augmented generation chain in LCEL."""
        
        # 1. Retrieve candidates via hybrid search
        retrieve_step = RunnablePassthrough.assign(
            docs=RunnableLambda(
                lambda inputs: hybrid_search(
                    query=inputs["question"],
                    index_bundle=self.index_bundle,
                    k=self.k,
                    rrf_k=self.rrf_k,
                    metadata_filter=inputs.get("metadata_filter")
                )
            )
        )

        # 2. Rerank retrieve output candidate docs
        rerank_step = RunnablePassthrough.assign(
            reranked_docs=RunnableLambda(
                lambda inputs: rerank_results(
                    query=inputs["question"],
                    docs=[doc for doc, _ in inputs["docs"]],
                    top_n=self.rerank_top_n
                )
            )
        )

        # 3. Compile context string satisfying token budget guard limits
        context_step = RunnablePassthrough.assign(
            context=RunnableLambda(
                lambda inputs: build_context(
                    reranked_docs=inputs["reranked_docs"],
                    max_tokens=self.max_tokens
                )
            )
        )

        # Pipe components: fetch context -> compile prompt -> query LLM -> parse string output
        lcel_chain = (
            retrieve_step
            | rerank_step
            | context_step
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        return lcel_chain

    def get_session_history(self, session_id: str, limit: int = None) -> List[Tuple[str, str]]:
        """Returns the dialogue history list for a session_id from the database."""
        from db import db_get_chat_history
        return db_get_chat_history(session_id, limit=limit)

    def _format_chat_history(self, session_id: str) -> str:
        """
        Builds the chat-history prompt section from the most recent turns that
        fit within CHAT_HISTORY_MAX_TURNS and CHAT_HISTORY_MAX_TOKENS, so long
        conversations cannot overflow the model's context window.
        """
        max_turns = int(os.getenv("CHAT_HISTORY_MAX_TURNS", "6"))
        max_tokens = int(os.getenv("CHAT_HISTORY_MAX_TOKENS", "1000"))
        if max_turns <= 0 or max_tokens <= 0:
            return "No previous chat history."

        recent = self.get_session_history(session_id, limit=max_turns)

        # Walk newest -> oldest, keeping turns while they fit in the token budget
        kept, used = [], 0
        for q, a in reversed(recent):
            turn = f"User: {q}\nAssistant: {a}"
            turn_tokens = count_tokens(turn)
            if used + turn_tokens > max_tokens:
                break
            kept.append(turn)
            used += turn_tokens

        if not kept:
            return "No previous chat history."
        kept.reverse()
        return "\n".join(kept)

    def _append_session_dialogue(self, session_id: str, question: str, response: str):
        """Appends a new query-response dialogue pair to the database."""
        from db import db_save_chat
        db_save_chat(session_id, question, response)

    @property
    def chat_history(self) -> List[Tuple[str, str]]:
        """Legacy property mapping to 'default' session history. Reads/writes from DB."""
        return self.get_session_history("default")

    @chat_history.setter
    def chat_history(self, val):
        # Allow clearing 'default' for legacy compatibility
        if not val:
            from db import get_connection, is_postgres_conn
            try:
                conn = get_connection()
                cursor = conn.cursor()
                is_pg = is_postgres_conn(conn)
                if is_pg:
                    cursor.execute("DELETE FROM chat_history_logs WHERE session_id = %s;", ("default",))
                else:
                    cursor.execute("DELETE FROM chat_history_logs WHERE session_id = ?;", ("default",))
                conn.commit()
                cursor.close()
                conn.close()
            except Exception as e:
                logger.error(f"Failed to clear default session history: {e}")

    def query(self, question: str, metadata_filter: dict = None, session_id: str = "default") -> str:
        """
        Queries the RAG chain on a question. Computes multi-turn chat history context,
        updates the persistent session history, and returns the response.
        """
        logger.info(f"Received query: '{question}' for session: '{session_id}' with filter: {metadata_filter}")
        
        # 1. Format recent chat history (bounded by turn and token limits)
        chat_history_str = self._format_chat_history(session_id)

        # 2. Prepare inputs for LCEL chain
        inputs = {
            "question": question,
            "chat_history_str": chat_history_str,
            "metadata_filter": metadata_filter
        }

        # 3. Execute
        response = self.chain.invoke(inputs)

        # 4. Append dialogue session context to chat memory
        self._append_session_dialogue(session_id, question, response)

        return response

    def _run_query(self, question: str, metadata_filter: dict = None, session_id: str = "default"):
        """
        Runs each pipeline step explicitly so its output can be measured.
        Returns (answer, [(score, doc) used in the prompt], trace dict).
        """
        def elapsed_ms(start):
            return round((time.perf_counter() - start) * 1000)

        started = time.perf_counter()
        trace = {}

        # Format recent chat history (bounded by turn and token limits)
        chat_history_str = self._format_chat_history(session_id)

        # 1. Hybrid retrieval (BM25 + dense, fused with RRF)
        t = time.perf_counter()
        search_stats = {}
        docs_with_scores = hybrid_search(
            query=question,
            index_bundle=self.index_bundle,
            k=self.k,
            rrf_k=self.rrf_k,
            metadata_filter=metadata_filter,
            stats=search_stats
        )
        trace["retrieve"] = {**search_stats, "k": self.k, "rrf_k": self.rrf_k, "ms": elapsed_ms(t)}

        # 2. Rerank with the cross-encoder
        t = time.perf_counter()
        rerank_stats = {}
        reranked_docs_with_scores = rerank_results(
            query=question,
            docs=[doc for doc, _ in docs_with_scores],
            top_n=self.rerank_top_n,
            stats=rerank_stats
        )
        trace["rerank"] = {**rerank_stats, "ms": elapsed_ms(t)}

        # 3. Compile pruned context string based on token budget
        t = time.perf_counter()
        context_str = build_context(
            reranked_docs=reranked_docs_with_scores,
            max_tokens=self.max_tokens
        )
        used = [(score, doc) for score, doc in reranked_docs_with_scores if doc.page_content in context_str]
        trace["context"] = {
            "included": len(used),
            "tokens": count_tokens(context_str) if context_str else 0,
            "max_tokens": self.max_tokens,
            "ms": elapsed_ms(t)
        }

        # 4. Generate the answer
        t = time.perf_counter()
        prompt_val = self.prompt.format_prompt(
            context=context_str,
            chat_history_str=chat_history_str,
            question=question
        )
        response_msg = self.llm.invoke(prompt_val.to_messages())
        if hasattr(response_msg, "content"):
            response = response_msg.content
            model_used = (getattr(response_msg, "response_metadata", None) or {}).get("model_name") or self.model_name
        else:
            response = str(response_msg)
            model_used = "fake-llm (GROQ_API_KEY not set)"
        trace["llm"] = {"model": model_used, "ms": elapsed_ms(t)}
        trace["total_ms"] = elapsed_ms(started)

        # Update chat history
        self._append_session_dialogue(session_id, question, response)
        return response, used, trace

    def query_with_trace(self, question: str, metadata_filter: dict = None, session_id: str = "default") -> dict:
        """
        Answers a question and returns the answer together with per-step pipeline
        metrics (trace) and the source passages that were placed in the prompt.
        """
        logger.info(f"Received traced query: '{question}' for session: '{session_id}' with filter: {metadata_filter}")
        answer, used, trace = self._run_query(question, metadata_filter, session_id)
        sources = []
        for score, doc in used:
            try:
                page = int(doc.metadata.get("page", 0)) + 1
            except (TypeError, ValueError):
                page = None
            sources.append({
                "source": doc.metadata.get("source", "unknown"),
                "doc_id": doc.metadata.get("doc_id"),
                "page": page,
                "score": round(float(score), 4),
                "snippet": doc.page_content[:400]
            })
        return {"answer": answer, "trace": trace, "sources": sources}

    def query_with_contexts(self, question: str, metadata_filter: dict = None, session_id: str = "default") -> Tuple[str, List[Document]]:
        """
        Runs the query through the retrieval pipeline, returning both the final answer
        and the list of reranked candidate Document objects that were compiled into
        the final prompt.
        """
        logger.info(f"Received query with contexts: '{question}' for session: '{session_id}' with filter: {metadata_filter}")
        answer, used, _ = self._run_query(question, metadata_filter, session_id)
        return answer, [doc for _, doc in used]

    def query_stream(self, question: str, metadata_filter: dict = None, session_id: str = "default"):
        """
        Queries the RAG chain on a question and yields chunks of the response in real time.
        Appends the consolidated response to the dialog session memory.
        """
        logger.info(f"Received query stream: '{question}' for session: '{session_id}' with filter: {metadata_filter}")
        
        # Format recent chat history (bounded by turn and token limits)
        chat_history_str = self._format_chat_history(session_id)

        inputs = {
            "question": question,
            "chat_history_str": chat_history_str,
            "metadata_filter": metadata_filter
        }

        full_response_parts = []
        for chunk in self.chain.stream(inputs):
            full_response_parts.append(chunk)
            yield chunk

        consolidated = "".join(full_response_parts)
        self._append_session_dialogue(session_id, question, consolidated)
        logger.info("Dialogue appended to chat history after streaming completed.")
