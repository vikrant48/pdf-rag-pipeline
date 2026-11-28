---
title: PDF RAG Pipeline
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: space_app.py
pinned: false
license: mit
short_description: Ask questions about your PDFs and watch the RAG pipeline run
---

# PDF RAG Pipeline

Upload PDFs, watch each step of a retrieval-augmented generation (RAG) pipeline run on them, and ask questions answered from their content, with the exact passages each answer used.

It's designed to run as a **public demo with no login**. Each visitor's documents stay private to their browser tab, and per-IP limits stop a single visitor from exhausting your LLM quota.

## Features

- **A pipeline you can see.** The web UI streams each ingestion step live: upload, extract text, clean, chunk, embed, store vectors and build the keyword index. For every question it shows search, fusion, rerank, context building and generation, with real counts and timings.
- **Hybrid retrieval.** BM25 keyword search and dense vector search (`BAAI/bge-small-en` in Chroma) are merged with Reciprocal Rank Fusion, then rescored by a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
- **Answers with sources.** Every answer lists the passages it used, with file, page and relevance score.
- **Table-aware parsing.** `pdfplumber` turns tables into Markdown, and repeated headers, footers and page numbers are removed.
- **LLM fallback chain.** If the primary Groq model is rate-limited or fails, the next one answers immediately.
- **Token budgets.** Both the document context and the chat history are capped, so long conversations don't overflow the model.
- **Survives restarts.** Vectors persist in Chroma. Documents missing after a restart are re-indexed from a local copy or from S3.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        U[Upload PDF] --> P[Extract text<br/>pdfplumber]
        P --> C[Clean<br/>headers, footers, page numbers]
        C --> K[Chunk<br/>400 chars, 100 overlap]
        K --> E[Embed<br/>bge-small-en]
        E --> V[(Chroma<br/>vector store)]
        V --> B[BM25 keyword index]
    end

    subgraph Question answering
        Q[Question] --> H[Hybrid search<br/>BM25 + vectors]
        H --> F[RRF fusion<br/>top 15]
        F --> R[Cross-encoder rerank<br/>top 5]
        R --> X[Context within<br/>2000-token budget]
        X --> L[Groq LLM<br/>with fallbacks]
        L --> A[Answer + sources]
    end

    V -.-> H
    B -.-> H
```

| File | Role |
|---|---|
| `app.py` | FastAPI app: endpoints, startup recovery, public-access checks |
| `security.py` | Session-ID and filename validation, per-IP rate limiting |
| `pipeline.py` | Orchestrates ingestion and querying |
| `ingest.py`, `clean.py`, `chunk.py` | PDF parsing, cleaning, chunking |
| `index.py` | Shared Chroma collection and BM25 index |
| `retrieve.py`, `rerank.py`, `context.py` | Hybrid search, reranking, token-budgeted context |
| `chain.py` | Prompt, LLM fallback chain, traced queries |
| `db.py`, `s3.py` | Metadata and chat history (Postgres or SQLite), PDF storage (S3 or local) |
| `index.html` | Single-page UI |
| `run_pipeline.py` | Command-line version |
| `evaluate.py` | RAGAS evaluation helper |

## Run locally

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
# CPU-only PyTorch is much smaller than the default CUDA build
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv -r requirements.txt

cp .env.example .env        # then set GROQ_API_KEY

# Windows:      .venv\Scripts\python -m uvicorn app:app --port 8000
# macOS/Linux:  .venv/bin/python -m uvicorn app:app --port 8000
```

Open http://localhost:8000. The first upload downloads the embedding and reranker models (about 220 MB).

> Start it with `.venv/.../python -m uvicorn` as shown, not `uv run`. `pyproject.toml` doesn't list the dependencies, so `uv run` would remove them from the environment.

Without a `SUPABASE_*` configuration, everything is stored locally: SQLite in `data/db.sqlite`, uploads in `data/uploads/`, vectors in `chroma_db/`.

## Deploy for free on Hugging Face Spaces

The app peaks at about 900 MB of RAM (models plus indexing a 40-page PDF), more than the 512 MB of most free hosts.

On a free Hugging Face account, Gradio Spaces run on **ZeroGPU** hardware, which only starts apps launched through Gradio that declare a `@spaces.GPU` function. `space_app.py` (set as `app_file` in the block at the top of this README) handles this: it declares one empty `@spaces.GPU` function, which is never called (everything runs on CPU), launches a minimal Gradio app, serves this app at `/rag/`, and redirects the Space's front page there. Run `python space_app.py` to try the same setup locally at http://127.0.0.1:7860 (needs `pip install gradio`).

1. On huggingface.co, create a Space with **SDK: Gradio** and the **Blank** template. **ZeroGPU** is the free hardware option.
2. In the Space's **Settings → Variables and secrets**, add `GROQ_API_KEY` as a secret.
3. Create an access token with **Write** permission at huggingface.co/settings/tokens. Git asks for it as the password when you push.
4. Push a snapshot of the current files. Hugging Face rejects binary files anywhere in git history, so this sends one commit without the history:
   ```bash
   git remote add space https://huggingface.co/spaces/<hf-username>/<space-name>
   snap=$(git commit-tree "HEAD^{tree}" -m "Deploy")          # PowerShell: $snap = git commit-tree "HEAD^{tree}" -m "Deploy"
   git push --force space "$snap:refs/heads/main"             # PowerShell: git push --force space "${snap}:refs/heads/main"
   ```
   The Space builds in about 10 minutes (see its **Logs** tab) and is served at `https://<hf-username>-<space-name>.hf.space`. Run the last two commands again to redeploy after new commits.
5. The Space's disk is wiped whenever it restarts or wakes from sleep (after about 48 hours without visitors). To keep uploaded documents, create a free [Supabase](https://supabase.com) project and add `SUPABASE_DB_URL` and the `SUPABASE_S3_*` values as secrets. Documents are then re-indexed from Supabase Storage after each restart.

## Running it publicly (no authentication)

There are no accounts. This is how visitors are kept apart and the server is protected:

- **Sessions.** Each browser tab generates a random 128-bit session ID. Uploads, chat history and searches are restricted to that session on the server: a visitor can't list, query or delete another session's documents, even by calling the API directly. Closing the tab ends the session; the data stays on the server until it is cleared.
- **Shared documents.** PDFs you put directly in `data/` are indexed at startup and visible to every visitor, marked "shared with everyone". Use this for demo content.
- **Clear my data.** Deletes only the caller's uploads and chat history. Vectors are deleted only when no other session still uses the same file. Wiping every session requires `ALLOW_GLOBAL_CLEAR=true` on the server, which you should keep off in public deployments.
- **Limits.** Per IP: 20 questions per minute and 10 uploads per hour. Per upload: 25 MB and 300 pages. Per session: 20 documents. Questions: 2000 characters. All of these can be changed (see `.env.example`); the server returns `429` with a `Retry-After` header when a rate limit is hit.
- **Client IP.** Behind a proxy (Hugging Face Spaces, nginx and so on), the IP is read from `X-Forwarded-For`. If the app is exposed directly, set `TRUST_PROXY_HEADERS=false`.

Limitations to know about:

- **Rate limits are kept in memory per process.** With several instances, use a shared store or limit at your proxy.
- **All visitors share one vector index,** filtered per session, so memory grows with everything uploaded. On small instances (512 MB), lower `MAX_DOCS_PER_SESSION` or clear old data regularly.
- **Session IDs are not authentication.** Anyone who has a session ID can read that session's documents.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Liveness check |
| `GET` | `/pipeline_info` | Pipeline settings and limits |
| `GET` | `/documents?session_id=` | Documents the session can query (own and shared) |
| `POST` | `/ingest_stream` | Upload a PDF (`file`, `session_id` form fields); streams NDJSON progress events |
| `POST` | `/ingest` | Same, returning one JSON response when finished |
| `POST` | `/query` | `{question, session_id, metadata_filter?: {doc_id: [...]}}` → answer, trace, sources |
| `POST` | `/query_stream` | Same request; streams the answer as Server-Sent Events |
| `GET` | `/history?session_id=` | Chat history for the session |
| `POST` | `/clear_data` | `{session_id}`: delete that session's data |

Session IDs must be 8–64 characters from `A–Z a–z 0–9 _ -`.

## Configuration

Everything is configured with environment variables; see [`.env.example`](.env.example) for the full list and defaults. `GROQ_API_KEY` is the only one you need.

## Evaluation

`evaluate.py` scores the pipeline with RAGAS (faithfulness, answer relevancy, context precision and recall) using your own question/answer pairs. It runs each question in a fresh session, and uses `EVAL_LLM_MODEL` as the judge. Install its extra dependencies first:

```bash
uv pip install --python .venv -r requirements-eval.txt
```

## License

[MIT](LICENSE). You're free to use, modify and distribute this project, including commercially, as long as you keep the copyright notice.
