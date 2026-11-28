"""
Protections for running the service publicly without authentication.

There are no user accounts: each browser tab gets a random session ID, and that
ID is the only thing separating one visitor's documents from another's. These
helpers validate session IDs and filenames, and rate-limit requests per client IP
so a single visitor cannot exhaust the LLM quota or the server's resources.
"""
import os
import re
import time
import threading
import unicodedata
from collections import defaultdict, deque
from typing import Optional, Tuple

from fastapi import HTTPException, Request

# Session id that owns documents placed in data/ by the operator; visible to everyone
SHARED_SESSION = "system"
# Ids used internally (startup ingestion, CLI, evaluation) that visitors may not claim
RESERVED_SESSIONS = {"system", "default", "eval"}

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def require_session(session_id: Optional[str]) -> str:
    """Validates a visitor-supplied session id; raises HTTP 400 if invalid."""
    if not session_id or not _SESSION_RE.match(session_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid session_id: use 8-64 letters, digits, '_' or '-'."
        )
    if session_id.lower() in RESERVED_SESSIONS:
        raise HTTPException(status_code=400, detail="This session_id is reserved.")
    return session_id


def safe_pdf_filename(filename: Optional[str]) -> str:
    """
    Reduces an uploaded filename to a safe basename: no directories, no control
    characters, limited character set and length, always ending in .pdf.
    Raises HTTP 400 if nothing usable is left or it is not a PDF.
    """
    name = (filename or "").replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFKC", name)
    name = "".join(ch for ch in name if ch.isprintable())
    name = re.sub(r"[^\w.\- ()\[\]]", "_", name).strip(" .")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF file uploads are supported.")
    stem = name[:-4].strip(" ._") or "document"
    return stem[:150] + ".pdf"


def client_ip(request: Request) -> str:
    """
    Best-effort client IP. Behind a reverse proxy (Render, nginx, ...) the
    socket address is the proxy, so the right-most X-Forwarded-For entry (the one
    appended by the nearest proxy) is used when TRUST_PROXY_HEADERS is true.
    """
    if os.getenv("TRUST_PROXY_HEADERS", "true").lower() == "true":
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            last = forwarded.split(",")[-1].strip()
            if last:
                return last
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """In-memory sliding-window limiter (per process; fine for a single instance)."""

    def __init__(self):
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: float) -> Tuple[bool, int]:
        """Records a hit. Returns (allowed, retry_after_seconds)."""
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= window_seconds:
                hits.popleft()
            if len(hits) >= limit:
                return False, max(1, int(window_seconds - (now - hits[0])) + 1)
            hits.append(now)
            # Opportunistic cleanup so idle keys do not accumulate forever
            if len(self._hits) > 10000:
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return True, 0


_limiter = RateLimiter()


def enforce_rate_limit(request: Request, bucket: str, limit_env: str, default_limit: int, window_seconds: float):
    """Raises HTTP 429 when the client exceeds `limit_env` requests per window."""
    limit = int(os.getenv(limit_env, str(default_limit)))
    allowed, retry_after = _limiter.check(f"{bucket}:{client_ip(request)}", limit, window_seconds)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests. Please wait {retry_after} seconds and try again.",
            headers={"Retry-After": str(retry_after)}
        )
