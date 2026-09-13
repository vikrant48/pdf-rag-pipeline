import os
import logging
import tiktoken
from typing import List, Tuple
from dotenv import load_dotenv
from langchain_core.documents import Document

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

def count_tokens(text: str) -> int:
    """Safely estimates token count for text using tiktoken or character ratio fallback."""
    try:
        import ssl
        ssl_ctx = ssl._create_default_https_context
        ssl._create_default_https_context = ssl._create_unverified_context
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        finally:
            ssl._create_default_https_context = ssl_ctx
    except Exception:
        return len(text) // 4

def build_context(
    reranked_docs: List[Tuple[float, Document]], 
    max_tokens: int = None, 
    encoding_name: str = "cl100k_base"
) -> str:
    """
    Builds a formatted LLM context string from reranked (score, doc) tuples.
    
    Format per chunk:
    [Source {i+1}: {filename}, page {page}] (Relevance: {score:.4f})
    {chunk_text}
    
    Includes a token-budget guard. If the total context string
    exceeds max_tokens, the lowest-ranked chunks 
    are discarded sequentially until it fits within limit.
    """
    if max_tokens is None:
        max_tokens = int(os.getenv("MAX_TOKENS", "2000"))

    if not reranked_docs:
        logger.warning("Empty reranked document list, returning empty context.")
        return ""

    logger.info(f"Building context for {len(reranked_docs)} chunks with token limit: {max_tokens}")


    # Clone the input list so we can modify it (pop from bottom)
    current_docs = list(reranked_docs)

    while current_docs:
        # Build the current context string representation
        blocks = []
        for i, (score, doc) in enumerate(current_docs):
            filename = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", 0)
            
            header = f"[Source {i+1}: {filename}, page {page}] (Relevance: {score:.4f})"
            block = f"{header}\n{doc.page_content}"
            blocks.append(block)
            
        context_str = "\n\n".join(blocks)
        
        # Tokenize and compute context length using count_tokens guard
        num_tokens = count_tokens(context_str)
        
        if num_tokens <= max_tokens:
            logger.info(f"Context compiled successfully. Token count: ~{num_tokens}/{max_tokens}")
            return context_str
            
        # If budget exceeded, discard the lowest-ranked document chunk (always at the end)
        logger.info(f"Current token count (~{num_tokens}) exceeds budget ({max_tokens}). Dropping the lowest-ranked chunk...")
        current_docs.pop()

    logger.warning("No documents could fit in the specified token budget.")
    return ""
