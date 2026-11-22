"""Command line search, to check retrieval by hand.

Run:  python -m app.search "how do I declare a query parameter?" --chunk-set w600
"""

import argparse
import re
import sys
import unicodedata

import psycopg
from pydantic import ValidationError

from app.config import get_settings
from app.embeddings import EmbeddingError
from app.retrieval import ChunkSetNotReadyError, RetrievedChunk, search

PREVIEW_CHARS = 150
_WHITESPACE = re.compile(r"\s+")


def make_preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    """One safe line of text.

    Retrieved text is untrusted, so we drop control characters (including the
    escape character used by terminal tricks) before printing it.
    """
    kept = (ch for ch in text if ch.isspace() or unicodedata.category(ch)[0] != "C")
    cleaned = _WHITESPACE.sub(" ", "".join(kept)).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def format_result(rank: int, chunk: RetrievedChunk) -> str:
    heading = make_preview(chunk.heading, 100) if chunk.heading else "(no heading)"
    return (
        f"{rank}. {chunk.doc_slug} | {heading} | score {chunk.score:.3f}\n"
        f"   {make_preview(chunk.content)}"
    )


def format_error(exc: Exception) -> str:
    """Short one line: error class plus the first line of the message only.

    Database errors print only the class name, because libpq messages can
    include the host and user name. Validation errors do the same, because
    their messages can repeat the bad input value (for example a URL).
    """
    if isinstance(exc, psycopg.Error | ValidationError):
        return f"Error: {type(exc).__name__}"
    lines = str(exc).strip().splitlines()
    if isinstance(exc, ChunkSetNotReadyError | EmbeddingError) and lines:
        # Safe and actionable: messages we wrote ourselves (a chunk set name, embedder ids,
        # an HTTP code), never a key or URL.
        return f"Error: {make_preview(lines[0], 300)}"
    first = make_preview(lines[0], 200) if lines else ""
    return f"Error: {type(exc).__name__}: {first}" if first else f"Error: {type(exc).__name__}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.search")
    parser.add_argument("query", help="the question to search for")
    parser.add_argument("--chunk-set", default="w600", help="which chunking to search")
    parser.add_argument("--top-k", type=int, default=None, help="how many results")
    args = parser.parse_args(argv)

    try:
        top_k = args.top_k if args.top_k is not None else get_settings().top_k
        results = search(args.query, args.chunk_set, top_k)
    except Exception as exc:
        print(format_error(exc), file=sys.stderr)
        return 1

    if not results:
        print("No results.")
        return 0
    for rank, chunk in enumerate(results, start=1):
        print(format_result(rank, chunk))
    return 0


if __name__ == "__main__":
    sys.exit(main())
