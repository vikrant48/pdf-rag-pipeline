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

_encoder = None
_encoder_unavailable = False

def _get_encoder():
    """
    Loads the tiktoken encoding once. tiktoken downloads it on first use (the
    Docker build pre-downloads it); if that fails, token counts fall back to an
    estimate instead of retrying the download on every call.
    """
    global _encoder, _encoder_unavailable
    if _encoder is None and not _encoder_unavailable:
        try:
            _encoder = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            _encoder_unavailable = True
            logger.warning(f"tiktoken encoding unavailable ({e}); estimating tokens as characters / 4.")
    return _encoder

def count_tokens(text: str) -> int:
    """Counts tokens with tiktoken, or estimates them (characters / 4) if unavailable."""
    enc = _get_encoder()
    if enc is None:
        return len(text) // 4
    return len(enc.encode(text))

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
            # Stored page metadata is 0-based; show 1-based numbers as printed in the PDF
            try:
                page = int(doc.metadata.get("page", 0)) + 1
            except (TypeError, ValueError):
                page = doc.metadata.get("page", "?")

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
