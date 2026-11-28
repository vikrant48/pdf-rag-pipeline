import os
import logging
from dataclasses import dataclass
from typing import List, TYPE_CHECKING
from dotenv import load_dotenv
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

if TYPE_CHECKING:
    from langchain_community.vectorstores import Chroma

# Load environment variables from .env
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# One shared collection holds the chunks of every ingested document.
# Queries are scoped to specific documents through the doc_id metadata filter.
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "rag_documents")
ADD_BATCH_SIZE = 1000

_embeddings = None


@dataclass
class IndexBundle:
    bm25: BM25Okapi
    vectorstore: "Chroma"
    chunks: List[Document]


def _persist_directory() -> str:
    return os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")


def get_embeddings():
    """Loads the embedding model once per process and reuses it."""
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en")
        logger.info(f"Initializing dense HuggingFaceEmbeddings with model: {embedding_model}")
        _embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings


def _open_vectorstore() -> "Chroma":
    from langchain_community.vectorstores import Chroma
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=_persist_directory()
    )


def build_indexes(chunks: List[Document], progress=None) -> IndexBundle:
    """
    Adds the given chunks to the shared Chroma collection (skipping documents
    whose doc_id is already stored), then builds the hybrid indexes over ALL
    chunks in the collection:
    1. Dense index: the shared Chroma collection (BAAI/bge-small-en embeddings).
    2. Sparse index: BM25Okapi over lowercased whitespace-tokenized chunk text.

    `progress(stage, status, **info)` is called for the embed, store and index
    stages so callers can show live pipeline progress.
    """
    import time
    import uuid

    emit = progress or (lambda *args, **kwargs: None)

    def elapsed_ms(start):
        return round((time.perf_counter() - start) * 1000)

    if not chunks:
        raise ValueError("Cannot build indexes from an empty list of chunks.")

    vectorstore = _open_vectorstore()
    collection = vectorstore._collection

    # 1. Add only chunks belonging to documents not yet in the collection
    incoming_doc_ids = sorted({str(c.metadata.get("doc_id", "unknown")) for c in chunks})
    already_stored = set()
    for doc_id in incoming_doc_ids:
        existing = collection.get(where={"doc_id": doc_id}, limit=1)
        if existing and existing.get("ids"):
            already_stored.add(doc_id)

    if already_stored:
        logger.info(f"Skipping re-embedding for {len(already_stored)} document(s) already in '{COLLECTION_NAME}'.")

    to_add = [c for c in chunks if str(c.metadata.get("doc_id", "unknown")) not in already_stored]
    embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en")
    if to_add:
        # Embed explicitly (rather than via add_documents) so embedding and
        # storage can be timed and reported as separate pipeline stages.
        texts = [c.page_content for c in to_add]
        metadatas = [c.metadata for c in to_add]

        emit("embed", "running", chunks=len(to_add), model=embedding_model)
        t = time.perf_counter()
        logger.info(f"Embedding {len(to_add)} new chunks with '{embedding_model}'...")
        vectors = get_embeddings().embed_documents(texts)
        emit("embed", "done", vectors=len(vectors), dim=len(vectors[0]) if vectors else 0,
             model=embedding_model, ms=elapsed_ms(t))

        emit("store", "running", chunks=len(to_add))
        t = time.perf_counter()
        logger.info(f"Adding {len(to_add)} chunks to Chroma collection '{COLLECTION_NAME}'...")
        for start in range(0, len(to_add), ADD_BATCH_SIZE):
            end = start + ADD_BATCH_SIZE
            collection.add(
                ids=[str(uuid.uuid4()) for _ in texts[start:end]],
                embeddings=vectors[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end]
            )
        emit("store", "done", added=len(to_add), total=collection.count(), ms=elapsed_ms(t))
    else:
        emit("embed", "skipped", reason="Already embedded, vectors reused", model=embedding_model)
        emit("store", "skipped", reason="Already stored", total=collection.count())

    # 2. Build the hybrid bundle over every chunk in the collection
    emit("index", "running")
    t = time.perf_counter()
    bundle = _bundle_from_collection(vectorstore)
    if bundle is None:
        raise ValueError(f"Chroma collection '{COLLECTION_NAME}' is empty after ingestion.")
    doc_count = len({str(c.metadata.get("doc_id")) for c in bundle.chunks})
    emit("index", "done", chunks=len(bundle.chunks), docs=doc_count, ms=elapsed_ms(t))
    return bundle


def load_indexes():
    """
    Builds the hybrid bundle from whatever is already stored in the shared
    Chroma collection (no PDF parsing or embedding). Returns None if empty.
    """
    vectorstore = _open_vectorstore()
    if vectorstore._collection.count() == 0:
        logger.info(f"Chroma collection '{COLLECTION_NAME}' is empty; nothing to load.")
        return None
    return _bundle_from_collection(vectorstore)


def _bundle_from_collection(vectorstore) -> "IndexBundle | None":
    """Loads all chunks from the collection and builds BM25 over them."""
    data = vectorstore._collection.get(include=["documents", "metadatas"])
    texts = data.get("documents") or []
    metas = data.get("metadatas") or [{}] * len(texts)
    all_chunks = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metas)
    ]
    if not all_chunks:
        return None

    # Build BM25 Okapi index over all chunks
    logger.info(f"Building BM25 Okapi index over {len(all_chunks)} chunks...")
    tokenized_corpus = [chunk.page_content.lower().split() for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    import gc
    gc.collect()

    logger.info("Hybrid indexing completed successfully.")
    return IndexBundle(
        bm25=bm25,
        vectorstore=vectorstore,
        chunks=all_chunks
    )


def delete_documents(doc_ids: List[str]) -> None:
    """Removes every chunk belonging to the given doc_ids from the shared collection."""
    if not doc_ids:
        return
    vectorstore = _open_vectorstore()
    vectorstore._collection.delete(where={"doc_id": {"$in": list(doc_ids)}})
    logger.info(f"Deleted vectors for {len(doc_ids)} document(s) from '{COLLECTION_NAME}'.")


def reset_vector_store():
    """Deletes every collection in the Chroma store (used by /clear_data)."""
    import chromadb
    client = chromadb.PersistentClient(path=_persist_directory())
    for col in client.list_collections():
        # chromadb 0.6 returns names; other versions return Collection objects
        name = col if isinstance(col, str) else col.name
        client.delete_collection(name)
        logger.info(f"Deleted Chroma collection '{name}'.")
