import os
import io
import json
import time
import shutil
import hashlib
import logging
import asyncio
from typing import List, Union, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from pydantic import BaseModel
from starlette.concurrency import iterate_in_threadpool

from pipeline import RAGPipeline, RAGConfig, local_upload_path
from db import (
    initialize_database, db_get_doc_by_id, db_get_chat_history, db_clear_session,
    db_doc_ids_in_use, db_count_session_docs, db_clear_all
)
from s3 import upload_pdf_to_s3, delete_from_s3
from ingest import calculate_sha256
from security import (
    SHARED_SESSION, require_session, safe_pdf_filename, enforce_rate_limit
)

# Configure logging at level INFO
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("rag_api")

app = FastAPI(
    title="PDF RAG Service API",
    description="FastAPI service wrapper around the hybrid multi-PDF RAG pipeline",
    version="1.0.0"
)

# Initialize pipeline
config = RAGConfig()
pipeline = RAGPipeline(config)

# ---------------------------------------------------------------------------
# Limits for public, unauthenticated use (all overridable via environment)
# ---------------------------------------------------------------------------
def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))

MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 25)
MAX_PDF_PAGES = _env_int("MAX_PDF_PAGES", 300)
MAX_DOCS_PER_SESSION = _env_int("MAX_DOCS_PER_SESSION", 20)
MAX_QUESTION_CHARS = _env_int("MAX_QUESTION_CHARS", 2000)
ALLOW_GLOBAL_CLEAR = os.getenv("ALLOW_GLOBAL_CLEAR", "false").lower() == "true"


class QueryPayload(BaseModel):
    question: str
    session_id: str
    metadata_filter: Optional[dict] = None
    selection: Optional[Union[str, int, List[int]]] = None

class SelectionPayload(BaseModel):
    selection: Union[str, int, List[int]]
    session_id: str

class ClearPayload(BaseModel):
    session_id: Optional[str] = None
    all: bool = False

class UploadRejected(ValueError):
    """An upload that breaks a limit; reported to the client as HTTP 4xx."""
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


# Keep references to background tasks so they are not garbage-collected mid-run
_background_tasks = set()


@app.get("/", response_class=HTMLResponse)
async def read_dashboard():
    """Serves the single-page dashboard interface."""
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except Exception as e:
        logger.error(f"Failed to read index.html: {e}")
        return HTMLResponse(content="<h1>Dashboard UI file index.html is missing.</h1>", status_code=500)

@app.get("/health")
async def health():
    """Liveness check for Docker/Render (no database access)."""
    return {"status": "ok", "index_ready": pipeline.chain is not None}

@app.on_event("startup")
async def startup_event():
    """Initializes schema and runs auto-ingestion for new data folder PDFs."""
    key = os.getenv("GROQ_API_KEY", "")
    logger.info(
        f"PDF RAG Service starting... GROQ_API_KEY: {'SET' if key else 'NOT SET'} | "
        f"LLM_MODEL: {config.llm_model} | DISABLE_RERANKER: {os.getenv('DISABLE_RERANKER')}"
    )

    # 1. Initialize schema
    try:
        initialize_database()
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")

    # 2. Restore the index in the background so the server binds its port immediately
    task = asyncio.create_task(asyncio.to_thread(_restore_index))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

def _restore_index():
    """
    Startup index restoration:
    1. Load chunks already stored in Chroma (no parsing/embedding).
    2. Ingest PDFs placed directly in data/ that are not indexed yet. These are
       registered to the shared session and visible to every visitor.
    3. Re-ingest registered documents missing from Chroma (local copy or S3).
    Steps 2-3 are skipped when DISABLE_STARTUP_INGESTION=true.
    """
    try:
        if not pipeline.load_existing():
            logger.info("No existing vector index found at startup.")
    except Exception as e:
        logger.error(f"Failed to load existing index at startup: {e}")

    if os.getenv("DISABLE_STARTUP_INGESTION", "false").lower() == "true":
        logger.info("DISABLE_STARTUP_INGESTION is set; skipping startup PDF ingestion and recovery.")
        return

    pdf_dir = "data"
    os.makedirs(pdf_dir, exist_ok=True)
    indexed = pipeline.indexed_doc_ids()
    pdfs = [
        p for p in (os.path.join(pdf_dir, f) for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf"))
        if calculate_sha256(p) not in indexed
    ]
    if pdfs:
        try:
            logger.info(f"Auto-ingesting new PDF files found in data directory: {pdfs}")
            pipeline.ingest(pdfs, session_id=SHARED_SESSION)
        except Exception as e:
            logger.error(f"Failed to auto-ingest PDFs during startup: {e}")

    try:
        pipeline.recover_missing_documents()
    except Exception as e:
        logger.error(f"Failed to recover missing documents during startup: {e}")

# ---------------------------------------------------------------------------
# Document visibility: a visitor sees their own uploads plus shared documents
# ---------------------------------------------------------------------------
def _visible_documents(session_id: str) -> List[dict]:
    own = pipeline.list_documents(session_id)
    own_ids = {d["doc_id"] for d in own}
    for d in own:
        d["shared"] = False
    shared = [
        {**d, "shared": True}
        for d in pipeline.list_documents(SHARED_SESSION)
        if d["doc_id"] not in own_ids
    ]
    return sorted(own + shared, key=lambda d: d["filename"].lower())

def _resolve_scope(session_id: str, metadata_filter: Optional[dict]) -> List[str]:
    """
    Doc ids a query may search: the requested ones that the visitor can see, or
    all visible documents when none are requested. Other filter keys are ignored
    so a visitor can never reach another session's documents.
    """
    visible = {d["doc_id"] for d in _visible_documents(session_id)}
    requested = (metadata_filter or {}).get("doc_id")
    if requested is None:
        return sorted(visible)
    if isinstance(requested, str):
        requested = [requested]
    if not isinstance(requested, list):
        return []
    return sorted({d for d in requested if isinstance(d, str) and d in visible})

@app.get("/documents")
def get_documents(session_id: str):
    """Documents this visitor can query: their uploads plus shared documents."""
    require_session(session_id)
    try:
        return {"documents": _visible_documents(session_id)}
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail="Could not load documents.")

@app.post("/select")
def select_documents(payload: SelectionPayload):
    """Set the document subset scope (1-based indexes into this session's uploads)."""
    require_session(payload.session_id)
    try:
        pipeline.select_documents(payload.selection, payload.session_id)
        # selected_doc_ids is keyed by session; None means "all documents"
        selected_ids = pipeline.selected_doc_ids.get(payload.session_id) or []
        selected_docs = []
        if selected_ids:
            all_docs = pipeline.list_documents(payload.session_id)
            selected_docs = [d for d in all_docs if d["doc_id"] in selected_ids]
        return {
            "status": "success",
            "selected_doc_ids": selected_ids,
            "selected_documents": selected_docs
        }
    except Exception as e:
        logger.error(f"Error setting doc selections: {e}")
        raise HTTPException(status_code=500, detail="Could not update the selection.")

# ---------------------------------------------------------------------------
# Upload & ingestion
# ---------------------------------------------------------------------------
async def _read_upload(request: Request, file: UploadFile, session_id: str):
    """Shared validation for uploads. Returns (contents, safe_filename)."""
    enforce_rate_limit(request, "upload", "UPLOAD_RATE_LIMIT", 10, 3600)
    require_session(session_id)
    filename = safe_pdf_filename(file.filename)
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    contents = await file.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File is larger than the {MAX_UPLOAD_MB} MB limit.")
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    return contents, filename

def _ingest_upload(contents: bytes, filename: str, session_id: str, emit=None) -> Optional[dict]:
    """
    Saves an uploaded PDF (locally and to S3), runs the ingestion pipeline and
    returns the registered document. `emit(stage, status, **info)` reports progress.
    Runs synchronously; call it from a worker thread.
    """
    emit = emit or (lambda *args, **kwargs: None)
    t = time.perf_counter()
    emit("upload", "running", filename=filename, bytes=len(contents))

    # Derive the content-hash doc_id
    doc_id = hashlib.sha256(contents).hexdigest()

    # Per-session document limit (re-uploading a document you already have is fine)
    own_ids = {d["doc_id"] for d in pipeline.list_documents(session_id)}
    if doc_id not in own_ids and db_count_session_docs(session_id) >= MAX_DOCS_PER_SESSION:
        raise UploadRejected(f"Limit reached: a session can hold at most {MAX_DOCS_PER_SESSION} documents.")

    # Page limit (unreadable PDFs are left for the parser to report)
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(contents))
        if not reader.is_encrypted and len(reader.pages) > MAX_PDF_PAGES:
            raise UploadRejected(f"PDF has {len(reader.pages)} pages; the limit is {MAX_PDF_PAGES}.", 413)
    except UploadRejected:
        raise
    except Exception:
        pass

    # Save locally under a per-document folder so same-named files never collide
    local_path = local_upload_path(session_id, doc_id, filename)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    with open(local_path, "wb") as f:
        f.write(contents)

    # Reuse the stored S3 object if this exact file was uploaded before (any session)
    existing = db_get_doc_by_id(doc_id)
    if existing and existing.get("s3_key"):
        logger.info(f"Document {filename} already stored in S3 as '{existing['s3_key']}'; skipping upload.")
        s3_key, public_url = existing["s3_key"], existing.get("public_url")
    else:
        s3_key, public_url = upload_pdf_to_s3(contents, filename, doc_id=doc_id)
    emit("upload", "done", bytes=len(contents), storage="s3" if s3_key else "local",
         ms=round((time.perf_counter() - t) * 1000))

    # Run ingestion: parse -> clean -> chunk -> embed -> store -> index
    s3_meta = {local_path: (s3_key, public_url)}
    pipeline.ingest([local_path], s3_metadata=s3_meta, session_id=session_id, progress=emit)

    return db_get_doc_by_id(doc_id)

@app.post("/ingest")
async def ingest_document(request: Request, file: UploadFile = File(...), session_id: str = Form(...)):
    """
    Uploads a PDF to storage, registers it to the session and runs the full
    ingestion pipeline. Returns when indexing has finished.
    """
    contents, filename = await _read_upload(request, file, session_id)
    try:
        # Run in a worker thread: ingestion is slow and may wait on the index lock
        registered_doc = await asyncio.to_thread(_ingest_upload, contents, filename, session_id)
        return {
            "status": "success",
            "message": f"Successfully ingested {filename}.",
            "document": registered_doc
        }
    except UploadRejected as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))
    except Exception as e:
        logger.error(f"Error during ingestion route: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest_stream")
async def ingest_document_stream(request: Request, file: UploadFile = File(...), session_id: str = Form(...)):
    """
    Same as /ingest, but streams newline-delimited JSON progress events while the
    PDF moves through the pipeline:
      {"stage": "parse", "status": "running"}
      {"stage": "parse", "status": "done", "pages": 12, "chars": 34120, "ms": 840}
      ...
      {"stage": "complete", "status": "done", "document": {...}}
    or, on failure, {"stage": "error", "status": "error", "message": "..."}.
    """
    contents, filename = await _read_upload(request, file, session_id)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def emit(stage, status, **info):
        loop.call_soon_threadsafe(queue.put_nowait, {"stage": stage, "status": status, **info})

    def work():
        try:
            doc = _ingest_upload(contents, filename, session_id, emit)
            emit("complete", "done", document=doc)
        except Exception as e:
            logger.error(f"Error during streamed ingestion: {e}")
            emit("error", "error", message=str(e))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    task = asyncio.create_task(asyncio.to_thread(work))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)

    async def event_stream():
        while True:
            event = await queue.get()
            if event is None:
                break
            yield json.dumps(event, default=str) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

# ---------------------------------------------------------------------------
# Info & history
# ---------------------------------------------------------------------------
@app.get("/pipeline_info")
async def pipeline_info():
    """Pipeline settings and public limits, used by the UI to label each stage."""
    from rerank import DISABLE_RERANKER
    key = os.getenv("GROQ_API_KEY", "")
    fallbacks = [m.strip() for m in os.getenv(
        "FALLBACK_LLM_MODELS", "llama-3.1-8b-instant,groq/compound,openai/gpt-oss-20b"
    ).split(",") if m.strip() and m.strip() != config.llm_model]
    return {
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en"),
        "vector_store": "Chroma",
        "retrieval_k": config.k,
        "rrf_k": config.rrf_k,
        "rerank_top_n": config.rerank_top_n,
        "reranker_model": None if DISABLE_RERANKER else os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        "max_context_tokens": int(os.getenv("MAX_TOKENS", "2000")),
        "llm_model": config.llm_model,
        "fallback_models": fallbacks,
        "llm_configured": bool(key) and "your_groq_api_key" not in key,
        "limits": {
            "max_upload_mb": MAX_UPLOAD_MB,
            "max_pdf_pages": MAX_PDF_PAGES,
            "max_docs_per_session": MAX_DOCS_PER_SESSION,
            "max_question_chars": MAX_QUESTION_CHARS
        }
    }

@app.get("/history")
def get_history(session_id: str):
    """Returns the chat history (oldest first) for a session."""
    require_session(session_id)
    try:
        history = db_get_chat_history(session_id, 50)
        return {"history": [{"question": q, "answer": a} for q, a in history]}
    except Exception as e:
        logger.error(f"Error loading chat history: {e}")
        raise HTTPException(status_code=500, detail="Could not load chat history.")

# ---------------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------------
async def _prepare_query(request: Request, payload: QueryPayload) -> List[str]:
    """Shared checks for /query and /query_stream. Returns the doc_id scope."""
    enforce_rate_limit(request, "query", "QUERY_RATE_LIMIT", 20, 60)
    require_session(payload.session_id)
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(status_code=400, detail=f"Question is longer than {MAX_QUESTION_CHARS} characters.")

    if pipeline.chain is None:
        # Try the index already stored in Chroma
        await asyncio.to_thread(pipeline.load_existing)
    if pipeline.chain is None:
        raise HTTPException(status_code=400, detail="No documents are indexed yet. Upload a PDF first.")

    scope = await asyncio.to_thread(_resolve_scope, payload.session_id, payload.metadata_filter)
    if not scope:
        raise HTTPException(status_code=400, detail="No documents to search. Upload a PDF first.")

    if payload.selection is not None:
        await asyncio.to_thread(pipeline.select_documents, payload.selection, payload.session_id)
    return scope

@app.post("/query")
async def query_pipeline(request: Request, payload: QueryPayload):
    """Answers a question from the visitor's documents, with a pipeline trace and sources."""
    scope = await _prepare_query(request, payload)
    query_timeout = float(os.getenv("QUERY_TIMEOUT_SECONDS", "90"))
    try:
        # Bound the whole request. Note: the worker thread cannot be killed; on
        # timeout it finishes in the background (per-call LLM timeouts limit this).
        result = await asyncio.wait_for(
            asyncio.to_thread(
                pipeline.query_with_trace,
                question=payload.question.strip(),
                metadata_filter={"doc_id": scope},
                session_id=payload.session_id
            ),
            timeout=query_timeout
        )
        return {
            "question": payload.question,
            "session_id": payload.session_id,
            "answer": result["answer"],
            "trace": result["trace"],
            "sources": result["sources"]
        }
    except asyncio.TimeoutError:
        logger.error(f"Query execution timed out after {query_timeout:.0f} seconds.")
        message = f"Request timed out after {query_timeout:.0f} seconds waiting for the LLM provider. Please try again."
        return {
            "question": payload.question,
            "session_id": payload.session_id,
            "answer": message,
            "error": message
        }
    except Exception as e:
        logger.error(f"Error during query execution: {e}")
        return {
            "question": payload.question,
            "session_id": payload.session_id,
            "answer": f"Error generating response: {str(e)}",
            "error": str(e)
        }

@app.post("/query_stream")
async def query_pipeline_stream(request: Request, payload: QueryPayload):
    """Query the RAG pipeline yielding response tokens in real time (Server-Sent Events)."""
    scope = await _prepare_query(request, payload)

    async def sse_generator():
        try:
            # The pipeline generator is synchronous; iterate it in a worker thread
            # so the event loop stays free for other requests.
            chunks = pipeline.query_stream(
                question=payload.question.strip(),
                metadata_filter={"doc_id": scope},
                session_id=payload.session_id
            )
            async for chunk in iterate_in_threadpool(chunks):
                yield f"data: {chunk}\n\n"
        except Exception as err:
            logger.error(f"Stream error: {err}")
            yield f"data: [ERROR] {err}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")

# ---------------------------------------------------------------------------
# Clearing data
# ---------------------------------------------------------------------------
def _clear_session(session_id: str) -> dict:
    """Removes one session's documents, files and chat history."""
    removed = db_clear_session(session_id)
    shutil.rmtree(os.path.join("data", "uploads", session_id), ignore_errors=True)
    pipeline.selected_doc_ids.pop(session_id, None)

    # Delete vectors/S3 objects only for documents no other session still uses
    in_use = db_doc_ids_in_use([doc_id for doc_id, _ in removed])
    orphaned = [(doc_id, key) for doc_id, key in removed if doc_id not in in_use]
    if orphaned:
        pipeline.remove_documents([doc_id for doc_id, _ in orphaned])
        for doc_id, key in orphaned:
            # Only content-addressed keys ("<doc_id>/<file>") belong to exactly one document
            if key and key.startswith(f"{doc_id}/"):
                delete_from_s3(key)
    return {"removed_documents": len(removed), "deleted_from_index": len(orphaned)}

def _clear_everything():
    """Wipes all sessions' data. Only reachable when ALLOW_GLOBAL_CLEAR=true."""
    db_clear_all()
    uploads_dir = os.path.join("data", "uploads")
    if os.path.exists(uploads_dir):
        shutil.rmtree(uploads_dir, ignore_errors=True)
        os.makedirs(uploads_dir, exist_ok=True)
    from index import reset_vector_store
    from retrieve import clear_retrieval_cache
    reset_vector_store()
    pipeline.chain = None
    pipeline.selected_doc_ids = {}
    clear_retrieval_cache()

@app.post("/clear_data")
def clear_data(payload: ClearPayload):
    """
    Deletes the caller's own uploads and chat history. Documents shared by other
    sessions stay indexed. Wiping every session requires {"all": true} and the
    server setting ALLOW_GLOBAL_CLEAR=true.
    """
    if payload.all:
        if not ALLOW_GLOBAL_CLEAR:
            raise HTTPException(status_code=403, detail="Clearing all sessions is disabled on this server.")
        try:
            _clear_everything()
            logger.info("Cleared all data on server.")
            return {"status": "success", "message": "All sessions' data has been cleared."}
        except Exception as e:
            logger.error(f"Failed to clear all data: {e}")
            raise HTTPException(status_code=500, detail="Failed to clear data.")

    session_id = require_session(payload.session_id)
    try:
        result = _clear_session(session_id)
        logger.info(f"Cleared session '{session_id}': {result}")
        return {
            "status": "success",
            "message": f"Removed {result['removed_documents']} document(s) and your chat history.",
            **result
        }
    except Exception as e:
        logger.error(f"Failed to clear session data: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear data.")

if __name__ == "__main__":
    import uvicorn
    if os.getenv("SPACE_ID"):
        # Hugging Face Spaces (Gradio SDK) run `python app.py` and route traffic to port 7860
        host, port = "0.0.0.0", 7860
    else:
        host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
