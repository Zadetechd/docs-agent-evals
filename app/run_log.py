"""Append one line per agent run to a local file, for debugging and later analysis.

Rules this file keeps:
- The record is built from a fixed list of fields (see write_run_log). Settings, environment
  variables, headers and connection strings are never read here, so a key cannot leak.
- The user's question is stored exactly as typed. That is on purpose: it is the main thing
  we need when we look back at a bad answer. Do not type secrets into questions.
- logs/ is in .gitignore, so these lines never reach git.
- Logging must never break a request. Any write problem is swallowed and only the error
  class name is logged (never the record).
"""

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

from app.schemas import AgentResult

logger = logging.getLogger(__name__)

# <project root>/logs/runs.jsonl  (this file is <project root>/app/run_log.py)
LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "runs.jsonl"

PREVIEW_CHARS = 200

# FastAPI runs normal (non-async) endpoints in a thread pool, so two runs can finish at
# the same moment. The lock keeps their lines from mixing. It only works inside ONE
# process: with several worker processes we would need a different approach.
_write_lock = threading.Lock()


def _preview(text: str) -> str:
    """First 200 characters, with all newlines and runs of spaces collapsed to one space."""
    return " ".join(text.split())[:PREVIEW_CHARS]


def write_run_log(
    result: AgentResult,
    question: str,
    retrieved_text: dict[int, str],
    path: Path | None = None,
) -> None:
    """Append exactly one JSON line. Never raises for file or serialisation problems."""
    target = path if path is not None else LOG_PATH
    try:
        # Explicit allowlist: only these four keys are ever written.
        record = {
            "logged_at": datetime.now(UTC).isoformat(),
            "question": question,
            "result": result.model_dump(mode="json"),
            "chunk_previews": {
                str(ref.chunk_id): _preview(retrieved_text[ref.chunk_id])
                for ref in result.retrieved
                if ref.chunk_id in retrieved_text
            },
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _write_lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            # One write call for the whole line.
            with open(target, "a", encoding="utf-8") as handle:
                handle.write(line)
    except (OSError, TypeError, ValueError) as exc:
        # Class name only: the message could contain a path or part of the record.
        # UnicodeEncodeError is a ValueError, so a bad character is also caught here.
        logger.warning("Could not write the run log: %s", type(exc).__name__)
