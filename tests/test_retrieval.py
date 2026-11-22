"""Integration tests for search: need the local Postgres from docker compose and your .env.

They load the real corpus into a throwaway chunk set called test_<8 hex>, using the
offline hash embedder (no keys, no internet). Only that chunk set is deleted at the
end. The shared documents rows are left alone, because real chunk sets use them too.
Skipped automatically when the database is not reachable.
"""

import math
import secrets

import psycopg
import pytest
from pydantic import ValidationError

from app import db
from app.config import get_settings
from app.embeddings import HashEmbedder
from app.ingest import ingest_corpus
from app.retrieval import (
    ChunkSetIncompleteError,
    ChunkSetNotReadyError,
    EmbedderMismatchError,
    search,
)

pytestmark = pytest.mark.db

CORS_QUESTION = "How do I enable CORS?"


@pytest.fixture(scope="module")
def owner_url():
    try:
        s = get_settings()
    except ValidationError:
        pytest.skip("No valid .env settings for the database.")
    url = str(s.database_url)
    if not db.ping(url):
        pytest.skip("Database not reachable. Start it with: docker compose up -d")
    db.init_db()
    return url


@pytest.fixture(scope="module")
def chunk_set(owner_url):
    name = f"test_{secrets.token_hex(4)}"
    try:
        ingest_corpus(name, 600, 60, HashEmbedder(), owner_url)
        yield name
    finally:
        # Runs even when a test or the ingest failed. Only our own test set is removed.
        with db.connect(owner_url) as conn:
            conn.execute("DELETE FROM chunks WHERE chunk_set = %s", (name,))
            conn.execute("DELETE FROM chunk_sets WHERE name = %s", (name,))
            conn.commit()


def _count(owner_url, name):
    with db.connect(owner_url) as conn:
        row = conn.execute("SELECT count(*) FROM chunks WHERE chunk_set = %s", (name,)).fetchone()
    return row[0]


def test_cors_question_returns_tutorial_cors_in_top_3(chunk_set):
    results = search(CORS_QUESTION, chunk_set, 5, HashEmbedder())
    assert "tutorial_cors" in [r.doc_slug for r in results[:3]]


def test_ingest_twice_same_chunk_count(chunk_set, owner_url):
    before = _count(owner_url, chunk_set)
    assert before > 0
    ingest_corpus(chunk_set, 600, 60, HashEmbedder(), owner_url)
    assert _count(owner_url, chunk_set) == before
    with db.connect(owner_url) as conn:
        dupes = conn.execute(
            "SELECT count(*) FROM (SELECT document_id, chunk_index FROM chunks "
            "WHERE chunk_set = %s GROUP BY document_id, chunk_index HAVING count(*) > 1) t",
            (chunk_set,),
        ).fetchone()
    assert dupes[0] == 0


def test_results_ordered_by_score_desc(chunk_set):
    results = search("path parameters and query parameters", chunk_set, 10, HashEmbedder())
    scores = [r.score for r in results]
    assert len(scores) == 10
    assert scores == sorted(scores, reverse=True)


def test_top_k_limits_results(chunk_set):
    for k in (1, 3, 7):
        assert len(search(CORS_QUESTION, chunk_set, k, HashEmbedder())) == k


def test_scores_in_valid_range(chunk_set):
    for r in search(CORS_QUESTION, chunk_set, 10, HashEmbedder()):
        assert math.isfinite(r.score)
        # Small allowance for floating point rounding above 1.
        assert r.score <= 1.0 + 1e-6


@pytest.mark.parametrize("bad", ["Bad Set; DROP TABLE chunks", "a" * 41, "", "UPPER"])
def test_invalid_chunk_set_rejected(bad):
    with pytest.raises(ValidationError):
        search("cors", bad, 3, HashEmbedder())


@pytest.mark.parametrize("bad", [0, 21, -1])
def test_top_k_out_of_range_rejected(bad):
    with pytest.raises(ValidationError):
        search("cors", "w600", bad, HashEmbedder())


class _OtherEmbedder(HashEmbedder):
    """Gives valid 768 unit vectors but claims to be a different embedder."""

    @property
    def embedder_id(self) -> str:
        return "gemini-embedding-001-768"


def test_every_chunk_records_the_embedder(chunk_set, owner_url):
    with db.connect(owner_url) as conn:
        ids = conn.execute(
            "SELECT DISTINCT embedder FROM chunks WHERE chunk_set = %s", (chunk_set,)
        ).fetchall()
    assert ids == [("hash-768",)]


def test_search_with_a_different_embedder_is_refused(chunk_set):
    with pytest.raises(EmbedderMismatchError) as info:
        search(CORS_QUESTION, chunk_set, 3, _OtherEmbedder())
    message = str(info.value)
    assert chunk_set in message
    assert "hash-768" in message
    assert "gemini-embedding-001-768" in message
    assert "Re-run ingest" in message


def test_search_refuses_a_chunk_set_with_mixed_embedders(owner_url):
    name = f"test_{secrets.token_hex(4)}"
    try:
        ingest_corpus(name, 600, 60, HashEmbedder(), owner_url)
        with db.connect(owner_url) as conn:
            conn.execute(
                "UPDATE chunks SET embedder = 'other-768' WHERE id = "
                "(SELECT min(id) FROM chunks WHERE chunk_set = %s)",
                (name,),
            )
            conn.commit()
        with pytest.raises(EmbedderMismatchError) as info:
            search(CORS_QUESTION, name, 3, HashEmbedder())
        message = str(info.value)
        assert "more than one embedder" in message
        assert "hash-768" in message
        assert "other-768" in message
    finally:
        with db.connect(owner_url) as conn:
            conn.execute("DELETE FROM chunks WHERE chunk_set = %s", (name,))
            conn.execute("DELETE FROM chunk_sets WHERE name = %s", (name,))
            conn.commit()


def test_unknown_chunk_set_is_refused_as_incomplete(owner_url):
    unused = f"test_unused_{secrets.token_hex(4)}"
    with pytest.raises(ChunkSetIncompleteError) as info:
        search("cors", unused, 5, HashEmbedder())
    assert str(info.value) == (
        f"Chunk set {unused} is incomplete (last ingest did not finish). Re-run ingest."
    )


def test_completed_chunk_set_has_a_finished_row_with_counts(chunk_set, owner_url):
    with db.connect(owner_url) as conn:
        row = conn.execute(
            "SELECT embedder, doc_count, chunk_count, started_at, completed_at "
            "FROM chunk_sets WHERE name = %s",
            (chunk_set,),
        ).fetchone()
    embedder, doc_count, chunk_count, started_at, completed_at = row
    assert embedder == "hash-768"
    assert doc_count > 0
    assert chunk_count == _count(owner_url, chunk_set)
    assert completed_at is not None
    assert completed_at >= started_at


def test_incomplete_error_is_a_not_ready_error():
    # The agent tools and the search command catch the shared base class.
    assert issubclass(ChunkSetIncompleteError, ChunkSetNotReadyError)
    assert issubclass(EmbedderMismatchError, ChunkSetNotReadyError)


def test_search_query_is_parameterised(chunk_set, owner_url):
    results = search("'; DROP TABLE chunks; --", chunk_set, 3, HashEmbedder())
    assert isinstance(results, list)
    assert _count(owner_url, chunk_set) > 0


def test_stored_content_has_no_title_prefix(chunk_set, owner_url):
    with db.connect(owner_url) as conn:
        rows = conn.execute(
            "SELECT d.title, c.content FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE c.chunk_set = %s",
            (chunk_set,),
        ).fetchall()
    assert rows
    for title, content in rows:
        assert not content.startswith(f"{title} > ")


def test_search_uses_reader_account(chunk_set):
    assert search(CORS_QUESTION, chunk_set, 1, HashEmbedder())
    reader_url = str(get_settings().reader_database_url)
    with db.connect(reader_url) as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "INSERT INTO chunks (document_id, chunk_set, chunk_index, content, word_count) "
                "VALUES (1, %s, 0, 'x', 1)",
                (chunk_set,),
            )
        conn.rollback()
