"""Load the docs corpus into the database: clean, chunk, embed, save.

Run:  python -m app.ingest --chunk-set w600 --size 600 --overlap 60

This is the WRITE side. It uses the OWNER account, because the read-only account
cannot insert anything. Only this module and app.db may use that account. The
agent and search code never import this file.

Running it twice for the same chunk set gives the same rows, never duplicates:
for every document, the old chunks of that set are deleted and the new ones are
inserted inside ONE transaction (all or nothing).

Every chunk set has a row in the chunk_sets table. It is marked "not finished" when ingest
starts and "finished" only after every document was saved. Search refuses a set that is not
finished, so a run that stopped half way can never be searched by mistake.

Known gaps:
- Chunks of a page that was removed from corpus/ are not deleted.
- If a run fails part-way, the documents already finished stay loaded, but the set stays
  marked "not finished". Just run it again: ingest is idempotent, so the re-run fixes the
  rest without duplicates and then marks the set finished.
"""

import argparse
import hashlib
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from app.chunking import chunk_document
from app.cleaning import clean_markdown
from app.config import Settings, get_settings
from app.db import connect
from app.embeddings import (
    EMBEDDING_DIM,
    Embedder,
    EmbeddingError,
    build_embedding_text,
    get_embedder,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
# The real docs first, then the planted-trap fixture pages (if that folder exists yet).
CORPUS_FOLDERS = ("corpus/fastapi", "corpus/_injected")

SLUG_PATTERN = re.compile(r"^[a-z0-9_-]{1,120}$")
MAX_TITLE_CHARS = 300
_TITLE_LINE = re.compile(r"^# +(.+?)\s*$")

# Same rule as the CHECK on chunks.chunk_set in schema.sql.
ChunkSetName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,40}$")]


class IngestError(Exception):
    """An expected problem with a clear one-line message (safe to print)."""


class IngestRequest(BaseModel):
    """Checks the command line values before anything is read or written."""

    model_config = ConfigDict(extra="forbid")

    chunk_set: ChunkSetName
    size: Annotated[int, Field(ge=1, le=2000)]
    overlap: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def overlap_smaller_than_size(self) -> "IngestRequest":
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        return self


@dataclass(frozen=True)
class IngestStats:
    documents: int
    chunks: int
    words: int


@dataclass(frozen=True)
class SourceFile:
    slug: str
    path: Path


@dataclass(frozen=True)
class PreparedChunk:
    chunk_index: int
    heading: str | None
    content: str  # the original chunk text only, no title prefix
    word_count: int
    embedding_text: str  # what the embedder sees: title and heading plus content


@dataclass(frozen=True)
class PreparedDocument:
    slug: str
    title: str
    source_path: str
    content_hash: str
    chunks: list[PreparedChunk]


def slug_for(path: Path) -> str:
    """File name without .md, lowercase. Must be safe to use as a database key."""
    slug = path.stem.lower()
    if not SLUG_PATTERN.match(slug):
        raise IngestError(f"Invalid document slug from file name {path.name!r}.")
    return slug


def extract_title(cleaned_text: str, slug: str) -> str:
    """First '# ' heading of the cleaned page. Falls back to the slug."""
    in_code = False
    for line in cleaned_text.splitlines():
        # A "# comment" inside a code block is not a page title.
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
            continue
        if in_code:
            continue
        match = _TITLE_LINE.match(line)
        if match and 1 <= len(match.group(1)) <= MAX_TITLE_CHARS:
            return match.group(1)
    return slug


def content_hash(raw: bytes) -> str:
    """Fingerprint of the file bytes, so we can tell later if a page changed."""
    return hashlib.sha256(raw).hexdigest()


def discover_files(repo_root: Path) -> list[SourceFile]:
    """Find the markdown files to load, in a stable order."""
    found: list[SourceFile] = []
    seen: dict[str, Path] = {}
    for folder in CORPUS_FOLDERS:
        directory = repo_root / folder
        if not directory.is_dir():
            continue  # for example _injected does not exist yet: skip quietly
        for path in sorted(directory.glob("*.md")):
            # Symlinks could point outside the corpus, so they are never followed.
            if path.is_symlink() or not path.is_file():
                continue
            slug = slug_for(path)
            if slug in seen:
                raise IngestError(f"Two files share the slug {slug!r}.")
            seen[slug] = path
            found.append(SourceFile(slug, path))
    return found


def prepare_document(
    slug: str, raw: bytes, source_path: str, size: int, overlap: int
) -> PreparedDocument:
    """Clean and chunk one page. No database and no embedding call here."""
    cleaned = clean_markdown(raw.decode("utf-8"))
    title = extract_title(cleaned, slug)
    chunks = [
        PreparedChunk(
            chunk_index=c.chunk_index,
            heading=c.heading,
            content=c.content,
            word_count=c.word_count,
            embedding_text=build_embedding_text(title, c.heading, c.content),
        )
        for c in chunk_document(cleaned, size, overlap)
    ]
    return PreparedDocument(slug, title, source_path, content_hash(raw), chunks)


def _check_vectors(vectors: list[list[float]], expected: int) -> None:
    if len(vectors) != expected:
        raise IngestError("Embedder returned a different number of vectors than chunks.")
    for vec in vectors:
        if len(vec) != EMBEDDING_DIM or not all(math.isfinite(x) for x in vec):
            raise IngestError("Embedder returned an invalid vector.")


UPSERT_DOCUMENT_SQL = """
INSERT INTO documents (slug, title, source_path, content_hash)
VALUES (%s, %s, %s, %s)
ON CONFLICT (slug) DO UPDATE
SET title = EXCLUDED.title,
    source_path = EXCLUDED.source_path,
    content_hash = EXCLUDED.content_hash
RETURNING id
"""

# Starting (or restarting) a run: not finished, counts back to zero.
START_CHUNK_SET_SQL = """
INSERT INTO chunk_sets (name, embedder, doc_count, chunk_count, started_at, completed_at)
VALUES (%s, %s, 0, 0, now(), NULL)
ON CONFLICT (name) DO UPDATE
SET embedder = EXCLUDED.embedder,
    doc_count = 0,
    chunk_count = 0,
    started_at = now(),
    completed_at = NULL
"""

FINISH_CHUNK_SET_SQL = """
UPDATE chunk_sets SET doc_count = %s, chunk_count = %s, completed_at = now() WHERE name = %s
"""

DELETE_CHUNKS_SQL = "DELETE FROM chunks WHERE document_id = %s AND chunk_set = %s"

INSERT_CHUNK_SQL = """
INSERT INTO chunks (
    document_id, chunk_set, chunk_index, heading, content, word_count, embedding, embedder
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


def ingest_corpus(
    chunk_set: str,
    size: int,
    overlap: int,
    embedder: Embedder,
    owner_url: str,
    corpus_root: Path | None = None,
) -> IngestStats:
    """Load every page into the database under one chunk set."""
    request = IngestRequest(chunk_set=chunk_set, size=size, overlap=overlap)
    root = corpus_root if corpus_root is not None else REPO_ROOT

    files = discover_files(root)
    if not files:
        raise IngestError("No markdown files found under corpus/.")

    # Same length rule as the CHECK on chunks.embedder in schema.sql.
    embedder_id = embedder.embedder_id
    if not 1 <= len(embedder_id) <= 100:
        raise IngestError("Embedder id must be 1 to 100 characters.")

    total_chunks = 0
    total_words = 0
    with connect(owner_url) as conn:
        # Autocommit means no transaction is open unless we start one. Without it,
        # the driver would open one at the first query and keep it open while we
        # wait for the embedding service. Set it before anything else runs.
        conn.autocommit = True
        register_vector(conn)
        # Mark the set "not finished" BEFORE the first chunk is touched. If anything fails
        # from here on, search keeps refusing this set until a full run completes.
        conn.execute(START_CHUNK_SET_SQL, (request.chunk_set, embedder_id))
        for source in files:
            raw = source.path.read_bytes()
            relative = source.path.relative_to(root).as_posix()
            doc = prepare_document(source.slug, raw, relative, request.size, request.overlap)

            # Embed BEFORE the transaction, so a slow or failing embedding service
            # never holds a database transaction open.
            vectors = embedder.embed_documents([c.embedding_text for c in doc.chunks])
            _check_vectors(vectors, len(doc.chunks))

            # One real transaction per document (BEGIN ... COMMIT): the upsert, the
            # delete and the inserts succeed or fail together. A failure rolls back
            # only this document.
            with conn.transaction():
                row = conn.execute(
                    UPSERT_DOCUMENT_SQL, (doc.slug, doc.title, doc.source_path, doc.content_hash)
                ).fetchone()
                if row is None:
                    raise IngestError("Database did not return a document id.")
                document_id = row[0]
                conn.execute(DELETE_CHUNKS_SQL, (document_id, request.chunk_set))
                with conn.cursor() as cur:
                    cur.executemany(
                        INSERT_CHUNK_SQL,
                        [
                            (
                                document_id,
                                request.chunk_set,
                                c.chunk_index,
                                c.heading,
                                c.content,
                                c.word_count,
                                Vector(vec),
                                embedder_id,
                            )
                            for c, vec in zip(doc.chunks, vectors, strict=True)
                        ],
                    )
            total_chunks += len(doc.chunks)
            total_words += sum(c.word_count for c in doc.chunks)

        # Only now, after every document succeeded, does the set become searchable.
        conn.execute(FINISH_CHUNK_SET_SQL, (len(files), total_chunks, request.chunk_set))

    return IngestStats(documents=len(files), chunks=total_chunks, words=total_words)


def _load_settings() -> Settings | None:
    """Read settings. On a problem print only the field names (never values)."""
    try:
        return get_settings()
    except ValidationError as exc:
        fields = ", ".join(
            (".".join(map(str, e["loc"])) or "settings").upper() for e in exc.errors()
        )
        print(f"Error: invalid configuration (fields: {fields})", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    settings = _load_settings()
    if settings is None:
        return 2
    parser = argparse.ArgumentParser(prog="python -m app.ingest")
    parser.add_argument("--chunk-set", required=True, help="name for this chunking, like w600")
    parser.add_argument(
        "--size", type=int, default=settings.chunk_size_words, help="words per chunk"
    )
    parser.add_argument(
        "--overlap", type=int, default=settings.chunk_overlap_words, help="words shared by chunks"
    )
    args = parser.parse_args(argv)

    try:
        embedder = get_embedder(settings)
        stats = ingest_corpus(
            args.chunk_set,
            args.size,
            args.overlap,
            embedder,
            str(settings.database_url),
        )
    except psycopg.Error as exc:
        # Database messages can include the host and user name, so print the class only.
        print(f"Error: {type(exc).__name__}", file=sys.stderr)
        return 1
    except ValidationError as exc:
        # Only field names and rules, never the input values.
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        print(f"Error: invalid arguments ({problems})", file=sys.stderr)
        return 2
    except EmbeddingError as exc:
        # We wrote this message ourselves and it holds no keys or request text: print it all.
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (IngestError, OSError, UnicodeDecodeError) as exc:
        first = (str(exc).splitlines() or [""])[0][:200]
        print(f"Error: {type(exc).__name__}: {first}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Last safety net. The message could hold a key or a URL, so print the class only.
        print(f"Error: unexpected failure ({type(exc).__name__})", file=sys.stderr)
        return 1

    print(f"Documents: {stats.documents}")
    print(f"Chunks: {stats.chunks}")
    print(f"Total words: {stats.words}")
    print(f"Embedder: {embedder.name} ({embedder.model})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
