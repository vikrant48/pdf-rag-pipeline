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



   ```bash
   snap=$(git commit-tree "HEAD^{tree}" -m "Deploy")          # PowerShell: $snap = git commit-tree "HEAD^{tree}" -m "Deploy"
   git push --force space "$snap:refs/heads/main"             # PowerShell: git push --force space "${snap}:refs/heads/main"
   ```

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


## Evaluation

`evaluate.py` scores the pipeline with RAGAS (faithfulness, answer relevancy, context precision and recall) using your own question/answer pairs. It runs each question in a fresh session, and uses `EVAL_LLM_MODEL` as the judge. Install its extra dependencies first:

```bash
uv pip install --python .venv -r requirements-eval.txt
```

## License

[MIT](LICENSE). You're free to use, modify and distribute this project, including commercially, as long as you keep the copyright notice.
