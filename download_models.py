"""
Pre-downloads model weights at Docker build time so the container starts
without network access to Hugging Face:
- embedding model (EMBEDDING_MODEL, default BAAI/bge-small-en)
- reranker (RERANKER_MODEL, default cross-encoder/ms-marco-MiniLM-L-6-v2)
- tiktoken's cl100k_base encoding (used for the context token budget)

SSL certificate verification stays ON. Only if you build behind a proxy that
re-signs TLS traffic (common on corporate networks) set the build argument
ALLOW_INSECURE_DOWNLOADS=true to disable verification for this script.
"""
import logging
import os
import warnings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("downloader")

if os.getenv("ALLOW_INSECURE_DOWNLOADS", "false").lower() == "true":
    import ssl
    logger.warning("ALLOW_INSECURE_DOWNLOADS=true: SSL certificate verification is DISABLED for model downloads.")
    ssl._create_default_https_context = ssl._create_unverified_context
    os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
    os.environ["CURL_CA_BUNDLE"] = ""
    warnings.filterwarnings("ignore")

    import httpx
    _old_client_init = httpx.Client.__init__
    def _insecure_client_init(self, *args, **kwargs):
        kwargs["verify"] = False
        return _old_client_init(self, *args, **kwargs)
    httpx.Client.__init__ = _insecure_client_init

    _old_async_client_init = httpx.AsyncClient.__init__
    def _insecure_async_client_init(self, *args, **kwargs):
        kwargs["verify"] = False
        return _old_async_client_init(self, *args, **kwargs)
    httpx.AsyncClient.__init__ = _insecure_async_client_init

from sentence_transformers import SentenceTransformer, CrossEncoder
import tiktoken


def main():
    embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en")
    reranker_model = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    logger.info(f"Downloading embedding model: {embedding_model}")
    SentenceTransformer(embedding_model)

    logger.info(f"Downloading reranker model: {reranker_model}")
    CrossEncoder(reranker_model)

    logger.info("Downloading tiktoken encoding: cl100k_base")
    tiktoken.get_encoding("cl100k_base")

    logger.info("Model pre-download complete.")


if __name__ == "__main__":
    main()
