---
title: PDF RAG Pipeline
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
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

## Run with Docker

```bash
docker compose up --build
```

The image pre-downloads the models and runs as a non-root user. Data, including the Chroma vectors, lives in the `rag_data` volume. If you're behind a corporate proxy that intercepts TLS, build with `--build-arg ALLOW_INSECURE_DOWNLOADS=true` (or set `ALLOW_INSECURE_DOWNLOADS=true` for compose). It's off by default.

## Deploy to a server

**Memory:** the app peaks at about 900 MB (models plus indexing a 40-page PDF), so a 512 MB instance will run out of memory. Use a Linux server with at least **2 GB RAM**.

`docker-compose.prod.yml` runs the app behind [Caddy](https://caddyserver.com/), which gets an HTTPS certificate automatically.

1. On a fresh Linux server (Ubuntu or Debian), install Docker:
   ```bash
   curl -fsSL https://get.docker.com | sh
   ```
2. Open ports 80 and 443 in the server's firewall. To use a domain, point its DNS `A` record at the server's IP.
3. Get the code and configure it:
   ```bash
   git clone <your-repo-url> pdf-rag-pipeline && cd pdf-rag-pipeline
   cp .env.example .env
   nano .env        # set GROQ_API_KEY, and DOMAIN=rag.example.com (or keep :80 to use the IP)
   ```
4. Build and start. The first build takes about 10 minutes, because it downloads PyTorch and the models:
   ```bash
   docker compose -f docker-compose.prod.yml up -d --build
   docker compose -f docker-compose.prod.yml logs -f app     # Ctrl+C to stop following
   ```
5. Open `https://rag.example.com`, or `http://<server-ip>` if you kept `DOMAIN=:80`.

**Update to a new version:**
```bash
git pull && docker compose -f docker-compose.prod.yml up -d --build
```

Uploads, the database and vectors are kept in the `rag_data` Docker volume, so they survive restarts and updates. To add shared demo PDFs, copy them into the volume's `/app/data` folder, for example with `docker compose -f docker-compose.prod.yml cp guide.pdf app:/app/data/`, then restart the app.

**Pre-built image instead:** run `deploy.sh` (or `deploy.ps1`) to push the image to Docker Hub, then set `APP_IMAGE=<user>/pdf-rag-service-backend:<tag>` in the server's `.env` and run `docker compose -f docker-compose.prod.yml pull app && docker compose -f docker-compose.prod.yml up -d --no-build`.

**Free hosting on Hugging Face Spaces:** the free CPU tier has 16 GB RAM, which is enough for this app. The block at the top of this README configures the Space. It uses the free **Gradio** SDK only as a Python runtime: the Space installs `pre-requirements.txt` (CPU-only PyTorch) and `requirements.txt`, then runs `python app.py`, which serves this app on port 7860.
1. On huggingface.co, create a Space with **SDK: Gradio**, the **Blank** template and **CPU basic (free)** hardware.
2. In the Space's **Settings → Variables and secrets**, add `GROQ_API_KEY` as a secret.
3. Push this repository to the Space, using a Hugging Face access token with *write* permission as the password:
   ```bash
   git remote add space https://huggingface.co/spaces/<hf-username>/<space-name>
   git push space main
   ```
   Hugging Face builds the Docker image and serves it at `https://<hf-username>-<space-name>.hf.space`.
4. The Space's disk is wiped whenever it restarts or wakes from sleep (after about 48 hours without visitors). To keep uploaded documents, create a free [Supabase](https://supabase.com) project and add `SUPABASE_DB_URL` and the `SUPABASE_S3_*` values as secrets. Documents are then re-indexed from Supabase Storage after each restart.

**Other hosting platforms (Render, Railway, Fly.io and similar):** deploy the `Dockerfile` with at least 2 GB RAM and set the variables from `.env.example`. The platform sets `PORT` and terminates HTTPS. Attach a persistent disk at `/app/data`. Without one, set `SUPABASE_DB_URL` and the `SUPABASE_S3_*` variables so documents can be re-indexed from S3 after each restart.

## Running it publicly (no authentication)

There are no accounts. This is how visitors are kept apart and the server is protected:

- **Sessions.** Each browser tab generates a random 128-bit session ID. Uploads, chat history and searches are restricted to that session on the server: a visitor can't list, query or delete another session's documents, even by calling the API directly. Closing the tab ends the session; the data stays on the server until it is cleared.
- **Shared documents.** PDFs you put directly in `data/` are indexed at startup and visible to every visitor, marked "shared with everyone". Use this for demo content.
- **Clear my data.** Deletes only the caller's uploads and chat history. Vectors are deleted only when no other session still uses the same file. Wiping every session requires `ALLOW_GLOBAL_CLEAR=true` on the server, which you should keep off in public deployments.
- **Limits.** Per IP: 20 questions per minute and 10 uploads per hour. Per upload: 25 MB and 300 pages. Per session: 20 documents. Questions: 2000 characters. All of these can be changed (see `.env.example`); the server returns `429` with a `Retry-After` header when a rate limit is hit.
- **Client IP.** Behind a proxy such as Render or nginx, the IP is read from `X-Forwarded-For`. If the app is exposed directly, set `TRUST_PROXY_HEADERS=false`.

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

`evaluate.py` scores the pipeline with RAGAS (faithfulness, answer relevancy, context precision and recall) using your own question/answer pairs. It runs each question in a fresh session, and uses `EVAL_LLM_MODEL` as the judge.

## License

[MIT](LICENSE). You're free to use, modify and distribute this project, including commercially, as long as you keep the copyright notice.
