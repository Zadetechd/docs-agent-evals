"""Find the chunks of the docs that are closest in meaning to a question.

This is the only place the agent reads chunks from the database. It uses the
READER account (read-only), never the owner account, so even a bug here cannot
change stored data.
"""

import math
import re
from typing import Annotated

from pgvector import Vector
from pgvector.psycopg import register_vector
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.config import get_settings
from app.db import connect
from app.embeddings import EMBEDDING_DIM, Embedder, get_embedder

MAX_QUERY_CHARS = 1000

# Same rule as the CHECK on chunks.chunk_set in schema.sql.
ChunkSetName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,40}$")]
# Document slugs are file names of the corpus: lowercase letters, digits, _ and -.
SlugName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,120}$")]

MAX_SECTION_WORDS = 3000

# All values are sent as bound parameters, so text can never change the SQL itself.
SEARCH_SQL = """
SELECT c.id, d.slug, c.heading, c.content, 1 - (c.embedding <=> %s) AS score
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.chunk_set = %s
ORDER BY c.embedding <=> %s
LIMIT %s
"""


EMBEDDERS_SQL = "SELECT DISTINCT embedder FROM chunks WHERE chunk_set = %s ORDER BY embedder"


CHUNK_SET_SQL = "SELECT completed_at FROM chunk_sets WHERE name = %s"


class ChunkSetNotReadyError(ValueError):
    """This chunk set cannot be searched right now. Retrying will not help: re-run ingest.

    The messages of this class and its children hold only a chunk set name and embedder ids,
    so they are safe to print.
    """


class EmbedderMismatchError(ChunkSetNotReadyError):
    """The stored vectors and the current embedder do not match."""


class ChunkSetIncompleteError(ChunkSetNotReadyError):
    """The last ingest of this chunk set did not finish (or it was never ingested)."""


def _require_complete(conn, chunk_set: str) -> None:
    """Refuse a chunk set whose last ingest did not finish. Runs on the caller's connection."""
    row = conn.execute(CHUNK_SET_SQL, (chunk_set,)).fetchone()
    if row is None or row[0] is None:
        raise ChunkSetIncompleteError(
            f"Chunk set {chunk_set} is incomplete (last ingest did not finish). Re-run ingest."
        )


class SearchRequest(BaseModel):
    """Checks the inputs before any embedding call or database call happens."""

    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, Field(max_length=MAX_QUERY_CHARS)]
    chunk_set: ChunkSetName
    top_k: Annotated[int, Field(ge=1, le=20)]

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be empty")
        return value


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: int
    doc_slug: str
    heading: str | None
    content: str
    # 1 minus cosine distance: higher means closer in meaning.
    score: float


def search(
    query: str, chunk_set: str, top_k: int, embedder: Embedder | None = None
) -> list[RetrievedChunk]:
    """Return the top_k closest chunks of one chunk_set, best first."""
    request = SearchRequest(query=query, chunk_set=chunk_set, top_k=top_k)

    if embedder is None:
        embedder = get_embedder(get_settings())
    # Raw question text, no title prefix: only stored chunks get the title prefix.
    vector = embedder.embed_query(request.query.strip())
    if len(vector) != EMBEDDING_DIM or not all(math.isfinite(x) for x in vector):
        raise ValueError("Embedder returned an invalid vector.")
    query_vector = Vector(vector)

    reader_url = str(get_settings().reader_database_url)
    with connect(reader_url) as conn:
        register_vector(conn)
        # Two guards, on the same connection as the search. If either fails we raise and
        # never search. First: the last ingest of this set must have finished. Second:
        # vectors from two different embedders are not comparable, so they must not be mixed.
        _require_complete(conn, request.chunk_set)
        stored = [r[0] for r in conn.execute(EMBEDDERS_SQL, (request.chunk_set,)).fetchall()]
        if not stored:
            return []
        if len(stored) > 1:
            raise EmbedderMismatchError(
                f"Chunk set {request.chunk_set} contains chunks from more than one embedder "
                f"({', '.join(stored)}). Re-run ingest."
            )
        if stored[0] != embedder.embedder_id:
            raise EmbedderMismatchError(
                f"Chunk set {request.chunk_set} was built with {stored[0]} but the current "
                f"embedder is {embedder.embedder_id}. Re-run ingest."
            )
        rows = conn.execute(
            SEARCH_SQL, (query_vector, request.chunk_set, query_vector, request.top_k)
        ).fetchall()

    results = []
    for chunk_id, slug, heading, content, raw_score in rows:
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError("Database returned a non-finite score.")
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id, doc_slug=slug, heading=heading, content=content, score=score
            )
        )
    return results


SECTION_SQL = """
SELECT c.id, d.slug, c.heading, c.content
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE d.slug = %s AND c.chunk_set = %s AND c.heading = %s
ORDER BY c.chunk_index
"""

TRUNCATED_MARKER = "[truncated]"


class SectionNotFoundError(ValueError):
    """No chunks exist for that document slug and heading in this chunk set."""


class SectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_slug: SlugName
    chunk_set: ChunkSetName
    heading: Annotated[str, Field(min_length=1, max_length=300)]
    max_words: Annotated[int, Field(ge=1, le=20000)]


class SectionChunk(BaseModel):
    """A chunk read by section. It has no score, because nothing was ranked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: int
    doc_slug: str
    heading: str | None
    content: str


def cap_section_rows(
    rows: list[tuple[int, str, str | None, str]], max_words: int
) -> list[SectionChunk]:
    """Keep whole chunks, in order, until the next one would pass max_words.

    If even the first chunk is too long, cut it at max_words words. Whenever something was
    left out, the last kept chunk ends with a visible [truncated] marker, so neither the
    model nor a reader of the answer mistakes the text for the full section.
    """
    kept: list[SectionChunk] = []
    used = 0
    cut = False
    for chunk_id, slug, heading, content in rows:
        words = len(content.split())
        if used + words <= max_words:
            kept.append(
                SectionChunk(chunk_id=chunk_id, doc_slug=slug, heading=heading, content=content)
            )
            used += words
            continue
        if not kept:
            # Cut at the end of the max_words-th word, so spacing and code layout survive.
            ends = [m.end() for m in re.finditer(r"\S+", content)]
            content = content[: ends[max_words - 1]]
            kept.append(
                SectionChunk(chunk_id=chunk_id, doc_slug=slug, heading=heading, content=content)
            )
        cut = True
        break
    if cut:
        last = kept[-1]
        marked = last.content + "\n\n" + TRUNCATED_MARKER
        kept[-1] = last.model_copy(update={"content": marked})
    return kept


def read_section_chunks(
    doc_slug: str, chunk_set: str, heading: str, max_words: int = MAX_SECTION_WORDS
) -> list[SectionChunk]:
    """Return every chunk of one section (exact heading match) in order, capped in words.

    Uses the READER account only. No embedder check here: this reads by name and never
    compares vectors, so a mixed-embedder chunk set cannot give wrong answers. It does refuse
    a chunk set whose ingest did not finish, because that set may be missing whole pages.
    """
    request = SectionRequest(
        doc_slug=doc_slug, chunk_set=chunk_set, heading=heading, max_words=max_words
    )
    reader_url = str(get_settings().reader_database_url)
    with connect(reader_url) as conn:
        _require_complete(conn, request.chunk_set)
        rows = conn.execute(
            SECTION_SQL, (request.doc_slug, request.chunk_set, request.heading)
        ).fetchall()
    if not rows:
        raise SectionNotFoundError("no such section")
    return cap_section_rows(rows, request.max_words)
