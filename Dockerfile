# Python 3.12 matches .python-version and pyproject.toml
FROM python:3.12-slim

# Set to true ONLY when building behind a proxy that re-signs TLS traffic
# (e.g. a corporate network). It disables certificate checks for pip and the
# model downloads during the build. Usage:
#   docker build --build-arg ALLOW_INSECURE_DOWNLOADS=true .
ARG ALLOW_INSECURE_DOWNLOADS=false

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken \
    CHROMA_PERSIST_DIR=/app/data/chroma_db \
    DISABLE_RERANKER=false \
    LLM_MODEL=llama-3.3-70b-versatile \
    FALLBACK_LLM_MODELS=llama-3.1-8b-instant,groq/compound,openai/gpt-oss-20b \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    TORCH_NUM_THREADS=1

# Install curl for health checks & system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create app user and group (non-root). UID 1000 is required by Hugging Face
# Spaces, which run containers as user 1000; it works the same everywhere else.
RUN groupadd -g 1000 appgroup && \
    useradd -u 1000 -g appgroup -m -s /bin/bash appuser

# Set working directory
WORKDIR /app

# Copy requirements file first to utilize Docker layer caching
COPY requirements.txt .

# pip trusts these hosts without certificate checks only when ALLOW_INSECURE_DOWNLOADS=true
RUN if [ "$ALLOW_INSECURE_DOWNLOADS" = "true" ]; then \
        echo "WARNING: TLS verification disabled for pip"; \
        pip config set global.trusted-host "pypi.org files.pythonhosted.org download.pytorch.org"; \
    fi && \
    pip install --no-cache-dir --upgrade pip setuptools wheel

# Install CPU-only PyTorch first to optimize size and memory footprint
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download model weights and the tokenizer into the image
COPY download_models.py .
RUN ALLOW_INSECURE_DOWNLOADS=$ALLOW_INSECURE_DOWNLOADS python download_models.py

# Copy the rest of the application files
COPY . .

# Create the data directory (for SQLite DB, uploads and Chroma) and set ownership
RUN mkdir -p /app/data && \
    chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Health check (lightweight endpoint, no database access)
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Start command using sh to dynamically bind to Render-scaled PORT env key
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
