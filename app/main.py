"""The web API.

Endpoints:
- GET /health: is the API up, and can it reach the database.
- POST /ask: ask one question about the docs and get a checked answer with sources.

/ask is public, so it has three guards, in this order: a body size limit (413), a small
per-IP rate limit (429), and strict input validation (422). Errors never include stack
traces, submitted values, keys or connection strings.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import db
from app.agent import run_agent_with_trace
from app.config import get_settings
from app.providers import get_provider
from app.run_log import write_run_log
from app.schemas import AgentResult, AskRequest

logger = logging.getLogger(__name__)

# Any request body bigger than this is refused before we even read it.
MAX_BODY_BYTES = 16 * 1024

RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60
# Never remember more than this many different clients, so a flood of fake addresses
# cannot use up all the memory.
RATE_LIMIT_MAX_KEYS = 10_000
# Above this many keys we first sweep out clients whose requests have all expired.
RATE_LIMIT_SWEEP_THRESHOLD = 1_000


class RateLimiter:
    """Sliding window limiter: at most `limit` requests per `window_seconds` per key.

    Honest limits of this class (it is a small demo guard, NOT for production):
    - It lives in the memory of ONE process. It resets when the server restarts, and with
      several worker processes each worker has its own count, so the real limit is higher.
    - Memory is bounded. Idle keys are removed as they expire. If more than `max_keys`
      distinct keys are active at once, the least recently used keys are dropped first.
      That means a flood of fake addresses can make a real user's count be forgotten
      (they get a fresh window), which is the price of never running out of memory.
    """

    def __init__(
        self,
        limit: int = RATE_LIMIT_REQUESTS,
        window_seconds: float = RATE_LIMIT_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = RATE_LIMIT_MAX_KEYS,
        sweep_threshold: int = RATE_LIMIT_SWEEP_THRESHOLD,
    ) -> None:
        self.limit = limit
        self.window = window_seconds
        self.clock = clock
        self.max_keys = max_keys
        self.sweep_threshold = sweep_threshold
        self._lock = threading.Lock()
        # Least recently used key first: a key moves to the end every time it is used.
        self._hits: dict[str, deque[float]] = {}

    def __len__(self) -> int:
        return len(self._hits)

    def check(self, key: str) -> tuple[bool, int]:
        """Count one request. Returns (allowed, seconds_to_wait). Wait is 0 when allowed."""
        with self._lock:
            now = self.clock()
            cutoff = now - self.window
            hits = self._hits.pop(key, None)
            if hits is None:
                hits = deque()
            while hits and hits[0] <= cutoff:
                hits.popleft()

            if len(hits) >= self.limit:
                wait = int(hits[0] + self.window - now) + 1
                self._hits[key] = hits  # back in, as most recently used
                return False, max(wait, 1)

            hits.append(now)
            self._hits[key] = hits
            self._make_room(cutoff)
            return True, 0

    def _make_room(self, cutoff: float) -> None:
        """Keep the dict small. Called with the lock held."""
        if len(self._hits) > self.sweep_threshold:
            expired = [k for k, d in self._hits.items() if not d or d[-1] <= cutoff]
            for k in expired:
                del self._hits[k]
        # Hard cap: drop the least recently used keys. The key just used is last, so safe.
        while len(self._hits) > self.max_keys:
            del self._hits[next(iter(self._hits))]


# One shared limiter for the process. Tests replace it to reset it or to inject a fake clock.
RATE_LIMITER = RateLimiter()

app = FastAPI(title="Docs Agent with Evals", version="0.1.0")


# Middleware added LATER runs FIRST (outermost). So the rate limiter is added first (inner)
# and the body size limit second (outermost): oversized bodies are refused before anything.
# The limit lives in middleware, not in a route dependency, because FastAPI parses the body
# BEFORE it runs dependencies. A malformed body would then skip the limit and flood for free.
@app.middleware("http")
async def rate_limit_ask(request: Request, call_next):
    if request.url.path == "/ask":
        # Only the address of the direct connection. X-Forwarded-For and similar headers are
        # NOT used: anyone can fake them, which would let a caller dodge the limit. The cost:
        # behind a reverse proxy every user shares the proxy IP and so shares one limit.
        client_ip = request.client.host if request.client else "unknown"
        allowed, wait = RATE_LIMITER.check(client_ip)
        if not allowed:
            return JSONResponse(
                {"detail": "Too many requests. Try again in a minute."},
                status_code=429,
                headers={"Retry-After": str(wait)},
            )
    return await call_next(request)


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isdigit():
            return JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
        if int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "Request body too large."}, status_code=413)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Only where the problem is and a short message. The default handler also echoes the
    # submitted value ("input"), which could be large or hostile text, so we drop it.
    errors = [
        {
            # Field names can come from the caller (an unknown extra field), so cap them.
            "loc": [p if isinstance(p, int) else str(p)[:50] for p in e.get("loc", ())],
            "msg": str(e.get("msg", ""))[:200],
        }
        for e in exc.errors()[:10]
    ]
    return JSONResponse({"detail": errors}, status_code=422)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    # Class name only: the message or stack trace could hold a path, a key or user text.
    logger.error("Unhandled error in request: %s", type(exc).__name__)
    return JSONResponse({"detail": "Internal error."}, status_code=500)


@app.get("/health")
def health() -> JSONResponse:
    """Tells you if the API is up and can reach the database."""
    settings = get_settings()
    db_ok = db.ping(str(settings.reader_database_url))
    body = {
        "status": "ok" if db_ok else "degraded",
        "database": "ok" if db_ok else "unreachable",
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
    }
    return JSONResponse(body, status_code=200 if db_ok else 503)


@app.post("/ask", response_model=AgentResult)
def ask(body: AskRequest) -> AgentResult:
    """Answer one question. Plain `def` so the slow database and model calls run in the
    thread pool instead of blocking the whole server.

    A failed run (provider error, bad output, step limit) still returns HTTP 200: the
    AgentResult object is the report, and its `status` says what happened.
    """
    settings = get_settings()
    chunk_set = body.chunk_set or settings.chunk_set
    provider = get_provider(settings)
    result, trace = run_agent_with_trace(
        body.question, settings, provider=provider, chunk_set=chunk_set
    )
    # Never raises: a logging problem must not fail the request.
    write_run_log(result, body.question, trace.retrieved_text)
    return result
