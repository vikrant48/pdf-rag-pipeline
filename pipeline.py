import os
import logging
from dataclasses import dataclass
from typing import List, Optional
from dotenv import load_dotenv

from ingest import ingest_pdfs
from clean import clean_documents
from chunk import chunk_documents
from index import build_indexes
from chain import RAGChain

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

@dataclass
class RAGConfig:
    """Configuration class for the RAGPipeline."""
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "400"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    # Retrieve a wider candidate pool than RERANK_TOP_N so the reranker can filter
    k: int = int(os.getenv("RETRIEVAL_K", "15"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    rerank_top_n: int = int(os.getenv("RERANK_TOP_N", "5"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

import time
import threading


def local_upload_path(session_id: str, doc_id: str, filename: str) -> str:
    """Local storage path for an uploaded PDF: data/uploads/<session>/<doc_id>/<filename>."""
    return os.path.join("data", "uploads", session_id, doc_id, filename)

class RAGPipeline:
    """
    Orchestration class that coordinates loading, cleaning, chunking, 
    indexing, and querying arbitrary PDF files.
    """
    def __init__(self, config: RAGConfig):
        self.config = config
        self.chain = None
        self.selected_doc_ids = {}
        # Serializes index mutations (uploads vs. startup recovery)
        self._index_lock = threading.RLock()
        logger.info(f"Initialized RAGPipeline with config: {config}")

    def list_documents(self, session_id: Optional[str] = None):
        """Lists all indexed documents registered in the database, sorted by filename."""
        from db import db_list_docs
        docs = db_list_docs(session_id)
        docs.sort(key=lambda x: x["filename"])
        return docs

    def select_documents(self, indices, session_id: Optional[str] = None):
        """Sets selected_doc_ids filter based on selection list (e.g. [1,3], integer or 'all')."""
        docs = self.list_documents(session_id)
        sess = session_id or "default"
        if not docs:
            self.selected_doc_ids[sess] = None
            return
            
        if isinstance(indices, str):
            if indices.strip().lower() == "all":
                self.selected_doc_ids[sess] = None
                return
            try:
                parts = [int(p.strip()) for p in indices.split(",") if p.strip()]
                indices = parts
            except ValueError:
                self.selected_doc_ids[sess] = None
                return

        if isinstance(indices, int):
            indices = [indices]
            
        selected_ids = []
        for idx in indices:
            if 1 <= idx <= len(docs):
                selected_ids.append(docs[idx - 1]["doc_id"])
        self.selected_doc_ids[sess] = selected_ids if selected_ids else None

    def ingest(self, pdf_paths: List[str], s3_metadata: dict = None, session_id: str = "system", progress=None):
        """
        Coordinates full ingestion phase:
        ingest -> clean -> chunk -> index -> generation chain

        `progress(stage, status, **info)` is called as each stage starts and
        finishes (stages: parse, clean, chunk, embed, store, index).
        """
        with self._index_lock:
            self._ingest_locked(pdf_paths, s3_metadata, session_id, progress)

    def _ingest_locked(self, pdf_paths: List[str], s3_metadata: dict = None, session_id: str = "system", progress=None):
        emit = progress or (lambda *args, **kwargs: None)

        def elapsed_ms(start):
            return round((time.perf_counter() - start) * 1000)

        logger.info(f"Starting pipeline ingestion for {len(pdf_paths)} files...")
        # Clear retrieval cache for fresh ingestion queries
        from retrieve import clear_retrieval_cache
        clear_retrieval_cache()

        # 1. Ingest (PDF -> text, tables -> Markdown)
        emit("parse", "running")
        t = time.perf_counter()
        raw_docs = ingest_pdfs(pdf_paths)
        if not raw_docs:
            message = "No readable pages. The PDF may be encrypted, empty or corrupted."
            emit("parse", "error", message=message)
            raise ValueError(message)
        chars_raw = sum(len(d.page_content) for d in raw_docs)
        tables = sum(
            1 for d in raw_docs for line in d.page_content.splitlines() if line.startswith("| ---")
        )
        emit("parse", "done", pages=len(raw_docs), chars=chars_raw, tables=tables, ms=elapsed_ms(t))

        # 2. Clean
        emit("clean", "running")
        t = time.perf_counter()
        logger.info("Normalizing text content...")
        cleaned_docs = clean_documents(raw_docs)
        chars_clean = sum(len(d.page_content) for d in cleaned_docs)
        emit("clean", "done", chars_before=chars_raw, chars_after=chars_clean, ms=elapsed_ms(t))

        # 3. Chunk
        emit("chunk", "running")
        t = time.perf_counter()
        logger.info(f"Structuring chunks (size={self.config.chunk_size}, overlap={self.config.chunk_overlap})...")
        chunks = chunk_documents(
            cleaned_docs,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        avg_chars = round(sum(len(c.page_content) for c in chunks) / len(chunks)) if chunks else 0
        emit("chunk", "done", chunks=len(chunks), avg_chars=avg_chars,
             chunk_size=self.config.chunk_size, overlap=self.config.chunk_overlap, ms=elapsed_ms(t))

        # 4. Index (embed -> store in Chroma -> BM25)
        logger.info("Building hybrid indices...")
        index_bundle = build_indexes(chunks, progress=emit)

        # 5. Chain Integration
        self._set_chain(index_bundle)

        # 6. Update Database
        from ingest import calculate_sha256
        from db import db_save_doc
        for path in pdf_paths:
            try:
                if os.path.exists(path):
                    doc_id = calculate_sha256(path)
                    filename = os.path.basename(path)
                    pages_count = sum(1 for d in raw_docs if d.metadata.get("doc_id") == doc_id)
                    if pages_count > 0:
                        s3_key = None
                        public_url = None
                        if s3_metadata and path in s3_metadata:
                            s3_key, public_url = s3_metadata[path]
                        db_save_doc(doc_id, filename, s3_key, public_url, pages_count, session_id)
                    else:
                        # If file failed validation, remove it from DB if it exists
                        from db import get_connection, is_postgres_conn
                        conn = get_connection()
                        cursor = conn.cursor()
                        is_pg = is_postgres_conn(conn)
                        if is_pg:
                            cursor.execute("DELETE FROM uploaded_pdfs WHERE doc_id = %s;", (doc_id,))
                        else:
                            cursor.execute("DELETE FROM uploaded_pdfs WHERE doc_id = ?;", (doc_id,))
                        conn.commit()
                        cursor.close()
                        conn.close()
            except Exception as e:
                logger.error(f"Failed to update database registry for {path}: {e}")
        
        logger.info("Ingestion successfully completed. System is ready to query.")

    def _set_chain(self, index_bundle):
        """Wires a new generation chain around the given index bundle."""
        logger.info("Wiring generation chain...")
        self.chain = RAGChain(
            index_bundle=index_bundle,
            model_name=self.config.llm_model,
            k=self.config.k,
            rrf_k=self.config.rrf_k,
            rerank_top_n=self.config.rerank_top_n
        )

    def indexed_doc_ids(self) -> set:
        """Returns the set of doc_ids currently searchable by the chain."""
        if self.chain is None:
            return set()
        return {str(c.metadata.get("doc_id")) for c in self.chain.index_bundle.chunks}

    def load_existing(self) -> bool:
        """
        Rebuilds the chain from chunks already stored in Chroma, without
        parsing or embedding any PDFs. Returns True if anything was loaded.
        """
        from index import load_indexes
        from retrieve import clear_retrieval_cache
        with self._index_lock:
            bundle = load_indexes()
            if bundle is None:
                return False
            clear_retrieval_cache()
            self._set_chain(bundle)
        logger.info(f"Loaded existing index with {len(bundle.chunks)} chunks from Chroma.")
        return True

    def remove_documents(self, doc_ids: List[str]) -> None:
        """
        Deletes the given documents from the vector store and rebuilds the
        in-memory indexes over whatever remains (or clears them if nothing does).
        """
        if not doc_ids:
            return
        from index import delete_documents, load_indexes
        from retrieve import clear_retrieval_cache
        with self._index_lock:
            delete_documents(doc_ids)
            clear_retrieval_cache()
            bundle = load_indexes()
            if bundle is None:
                self.chain = None
            else:
                self._set_chain(bundle)

    def recover_missing_documents(self):
        """
        Re-ingests documents that are registered in the database but missing
        from the vector store (e.g. after a restart on an ephemeral disk).
        Uses the local upload copy if present, otherwise downloads from S3.
        """
        from collections import defaultdict
        from db import db_list_docs
        from ingest import calculate_sha256
        from s3 import download_pdf_from_s3

        indexed = self.indexed_doc_ids()
        missing = [d for d in db_list_docs() if d["doc_id"] not in indexed]
        if not missing:
            logger.info("All registered documents are present in the vector store.")
            return

        logger.info(f"Recovering {len(missing)} registered document(s) missing from the vector store...")
        batches = defaultdict(lambda: ([], {}))
        for doc in missing:
            sess = doc.get("session_id") or "system"
            doc_id = doc["doc_id"]
            local_path = local_upload_path(sess, doc_id, doc["filename"])
            legacy_path = os.path.join("data", "uploads", sess, doc["filename"])  # pre-doc_id layout

            def matches(path):
                return os.path.exists(path) and calculate_sha256(path) == doc_id

            if matches(local_path):
                pass
            elif matches(legacy_path):
                local_path = legacy_path
            elif not (download_pdf_from_s3(doc.get("s3_key"), local_path) and matches(local_path)):
                logger.warning(f"Cannot recover '{doc['filename']}' ({doc_id}): no matching local copy or S3 object.")
                continue
            paths, s3_meta = batches[sess]
            paths.append(local_path)
            s3_meta[local_path] = (doc.get("s3_key"), doc.get("public_url"))

        for sess, (paths, s3_meta) in batches.items():
            try:
                self.ingest(paths, s3_metadata=s3_meta, session_id=sess)
            except Exception as e:
                logger.error(f"Failed to recover documents for session '{sess}': {e}")

    def query(self, question: str, metadata_filter: dict = None, session_id: str = "default") -> str:
        """Queries the underlying generation chain."""
        if self.chain is None:
            raise ValueError("Pipeline has not ingested any documents. Call ingest() first.")
        selected = self.selected_doc_ids.get(session_id or "default")
        if selected:
            if metadata_filter is None:
                metadata_filter = {}
            metadata_filter["doc_id"] = selected
        return self.chain.query(question, metadata_filter=metadata_filter, session_id=session_id)

    def query_stream(self, question: str, metadata_filter: dict = None, session_id: str = "default"):
        """Queries the underlying generation chain yielding chunks in real time."""
        if self.chain is None:
            raise ValueError("Pipeline has not ingested any documents. Call ingest() first.")
        selected = self.selected_doc_ids.get(session_id or "default")
        if selected:
            if metadata_filter is None:
                metadata_filter = {}
            metadata_filter["doc_id"] = selected
        yield from self.chain.query_stream(question, metadata_filter=metadata_filter, session_id=session_id)

    def query_with_trace(self, question: str, metadata_filter: dict = None, session_id: str = "default") -> dict:
        """Answers a question, returning {answer, trace, sources} for the UI."""
        if self.chain is None:
            raise ValueError("Pipeline has not ingested any documents. Call ingest() first.")
        selected = self.selected_doc_ids.get(session_id or "default")
        if selected:
            if metadata_filter is None:
                metadata_filter = {}
            metadata_filter["doc_id"] = selected
        return self.chain.query_with_trace(question, metadata_filter=metadata_filter, session_id=session_id)
