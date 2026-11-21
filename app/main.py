"""The web API.

Milestone 0 only has a health check. The /ask endpoint arrives in Milestone 2.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import db
from app.config import get_settings

# Any request body bigger than this is refused before we even read it.
MAX_BODY_BYTES = 16 * 1024

app = FastAPI(title="Docs Agent with Evals", version="0.1.0")


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isdigit():
            return JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
        if int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "Request body too large."}, status_code=413)
    return await call_next(request)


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
