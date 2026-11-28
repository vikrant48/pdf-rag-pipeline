import os
import logging
from typing import List, Tuple
from dotenv import load_dotenv
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

DISABLE_RERANKER = os.getenv("DISABLE_RERANKER", str(os.getenv("RENDER") == "true")).lower() == "true"

if not DISABLE_RERANKER:
    from sentence_transformers import CrossEncoder
else:
    logger.info("Reranker is disabled via DISABLE_RERANKER env var. Skipped CrosEncoder model imports.")
    CrossEncoder = None

_model_cache = {}

def get_reranker_model(model_name: str) -> CrossEncoder:
    """Retrieves or initializes the CrossEncoder model with global caching to bypass redundant checks."""
    if DISABLE_RERANKER:
        raise ValueError("Reranker model load attempted but DISABLE_RERANKER is active.")
        
    if model_name not in _model_cache:
        logger.info(f"Initializing CrossEncoder '{model_name}' on CPU (one-time load)...")
        try:
            # Attempt normal online initialization/check
            _model_cache[model_name] = CrossEncoder(model_name, device="cpu")
        except Exception as e:
            logger.warning(
                f"Network or host lookup failed for CrossEncoder model check: {e}. "
                "Attempting to load model from local cache only (local_files_only=True)..."
            )
            try:
                _model_cache[model_name] = CrossEncoder(model_name, device="cpu", local_files_only=True)
            except Exception as local_err:
                logger.error(f"Failed to load CrossEncoder model locally: {local_err}")
                raise local_err
    return _model_cache[model_name]

def rerank_results(
    query: str, 
    docs: List[Document],
    top_n: int = None,
    stats: dict = None
) -> List[Tuple[float, Document]]:
    """
    Reranks retrieving candidate Document list using a cached CrossEncoder model.
    Returns the top_n results as a list of (score, doc) tuples sorted descending by score.

    If a `stats` dict is passed, it is filled with: input, kept, mode
    ("cross-encoder", "disabled" or "unavailable"), model and top_score.
    """
    if stats is None:
        stats = {}
    stats.update({"input": len(docs), "kept": 0, "model": None, "top_score": None,
                  "mode": "disabled" if DISABLE_RERANKER else "cross-encoder"})

    if not docs:
        logger.warning("Empty document list provided for reranking.")
        return []

    if top_n is None:
        top_n = int(os.getenv("RERANK_TOP_N", "5"))

    # Get reranker model from env, or default to ms-marco-MiniLM-L-6-v2
    model_name = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    logger.info(f"Reranking {len(docs)} documents using CrossEncoder '{model_name}'...")

    try:
        model = get_reranker_model(model_name)
    except Exception as e:
        logger.warning(f"Could not load CrossEncoder model: {e}. Skipping rerank phase.")
        # Fallback gracefully by assigning 0.0 scores to all docs (keeping them in original retrieval order)
        fallback = [(0.0, doc) for doc in docs][:top_n]
        stats.update({"kept": len(fallback), "mode": "disabled" if DISABLE_RERANKER else "unavailable"})
        return fallback
    
    # Format input pairs
    pairs = [[query, doc.page_content] for doc in docs]
    
    # Predict relevance scores
    scores = model.predict(pairs)
    
    # Pair scores with docs and convert numpy floats to native Python floats
    scored_docs = [
        (float(score), doc) 
        for score, doc in zip(scores, docs)
    ]
    
    # Sort by score in descending order
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    kept = scored_docs[:top_n]
    stats.update({"kept": len(kept), "model": model_name,
                  "top_score": round(kept[0][0], 4) if kept else None})
    logger.info(f"Reranking complete. Returning top {len(kept)} documents.")
    return kept

