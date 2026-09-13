# Multi-PDF Retrieval-Augmented Generation (RAG) Pipeline

A production-ready Multi-PDF Retrieval-Augmented Generation service featuring hybrid retrieval, CrossEncoder reranking, token-budget context guards, automatic model fallbacks, database persistence, and an interactive single-page wizard dashboard.

## 🏗️ Architecture Overview

```mermaid
flowchart TD
    subgraph UI ["1. Web UI (index.html)"]
        A["User Uploads PDF"] --> B["PDF Management & Selection"]
        B --> C["User Submits Natural Language Query"]
        CLEAR["'Clear All Data' Action"] --> DB_CLEAR["/clear_data Endpoint"]
    end

    subgraph INGESTION ["2. Ingestion & Indexing Pipeline"]
        A -->|POST /ingest| PARSE["PyMuPDF Reader (ingest.py)"]
        PARSE --> CLEAN["Text Normalization & Deduplication (clean.py)"]
        CLEAN --> CHUNK["Recursive Character Text Splitter (chunk.py)<br/>size=400, overlap=100"]
        
        CHUNK --> DENSE_EMB["Dense Vector Embeddings<br/>BAAI/bge-small-en (index.py)"]
        CHUNK --> SPARSE_TOK["BM25 Tokenization<br/>BM25Okapi (index.py)"]
        
        DENSE_EMB --> CHROMA[("ChromaDB Vector Store<br/>./chroma_db")]
        SPARSE_TOK --> BM25_STORE[("BM25 In-Memory Index")]
    end

    subgraph RETRIEVAL ["3. Hybrid Retrieval & Reranking"]
        C -->|POST /query| HYBRID["Hybrid Search Engine (retrieve.py)"]
        CHROMA -->|Dense Similarity Search| HYBRID
        BM25_STORE -->|Sparse Keyword Search| HYBRID
        
        HYBRID --> RRF["Reciprocal Rank Fusion (RRF)<br/>k=15, rrf_k=60"]
        RRF --> RERANK["CrossEncoder Reranker (rerank.py)<br/>cross-encoder/ms-marco-MiniLM-L-6-v2"]
        RERANK --> CONTEXT["Fail-Safe Token Budget Guard (context.py)<br/>Max Tokens = 2000"]
    end

    subgraph GENERATION ["4. LLM Answer Generation"]
        CONTEXT --> PROMPT["RAG Prompt Template (chain.py)"]
        PROMPT --> PRIMARY["Primary LLM: llama-3.3-70b-versatile"]
        
        PRIMARY -->|On Rate Limit / 429| FALLBACK1["Fallback 1: llama-3.1-8b-instant"]
        FALLBACK1 -->|On Error| FALLBACK2["Fallback 2: groq/compound"]
        FALLBACK2 -->|On Error| FALLBACK3["Fallback 3: openai/gpt-oss-20b"]
        
        PRIMARY --> RESPONSE["Grounded JSON Answer & Sources"]
        FALLBACK1 --> RESPONSE
        FALLBACK2 --> RESPONSE
        FALLBACK3 --> RESPONSE
    end

    subgraph PERSISTENCE ["5. Storage & Database (db.py)"]
        PARSE -->|Metadata Log| SUPABASE[("Supabase PostgreSQL / S3")]
        RESPONSE -->|Chat History Log| SUPABASE
    end

    RESPONSE -->|Display Answer & Sources| C
```

## ✨ Key Features

1. **Hybrid Retrieval (Dense + Sparse)**: Combines vector similarity (`BAAI/bge-small-en`) via ChromaDB with keyword matching (`BM25Okapi`) merged using Reciprocal Rank Fusion (RRF).
2. **Cross-Encoder Reranking**: Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` to score retrieved chunks for high precision context assembly.
3. **LLM Fallback Chain**: Primary LLM (`llama-3.3-70b-versatile`) automatically fails over to `llama-3.1-8b-instant`, `groq/compound`, and `openai/gpt-oss-20b` on rate limits or API errors.
4. **Token Budget Guard**: Dynamically trims lowest-ranked chunks so the assembled prompt never exceeds the model context window budget.
5. **Full State Reset**: `/clear_data` endpoint resets uploaded PDFs, database logs, Chroma collections, and in-memory caches.

## 🚀 Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Set Environment Variables
export GROQ_API_KEY="your_groq_api_key"

# Run FastAPI Application
uvicorn app:app --host 0.0.0.0 --port 8000
```
