import logging
import os
import ssl
import warnings

# Disable SSL verification during build-time model downloads
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
os.environ["PYTHONHTTPSVERIFY"] = "0"
os.environ["CURL_CA_BUNDLE"] = ""
warnings.filterwarnings("ignore")

import httpx

# Patch httpx Client and AsyncClient to disable SSL verification
_old_client_init = httpx.Client.__init__
def _new_client_init(self, *args, **kwargs):
    kwargs['verify'] = False
    return _old_client_init(self, *args, **kwargs)
httpx.Client.__init__ = _new_client_init

_old_async_client_init = httpx.AsyncClient.__init__
def _new_async_client_init(self, *args, **kwargs):
    kwargs['verify'] = False
    return _old_async_client_init(self, *args, **kwargs)
httpx.AsyncClient.__init__ = _new_async_client_init

from sentence_transformers import SentenceTransformer, CrossEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("downloader")

def main():
    logger.info("Downloading embedding model: BAAI/bge-small-en")
    SentenceTransformer('BAAI/bge-small-en')
    
    logger.info("Downloading reranker model: cross-encoder/ms-marco-MiniLM-L-6-v2")
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    logger.info("Model pre-download complete.")

if __name__ == "__main__":
    main()
