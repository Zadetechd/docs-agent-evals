"""Integration test: needs the real database from docker compose and your .env.

Skipped automatically when the database is not reachable, so unit tests
still run anywhere.
"""

import psycopg
import pytest
from pydantic import ValidationError

from app import db
from app.config import get_settings

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def real_settings():
    try:
        s = get_settings()
    except ValidationError:
        pytest.skip("No valid .env settings for the database.")
    if not db.ping(str(s.database_url)):
        pytest.skip("Database not reachable. Start it with: docker compose up -d")
    db.init_db()
    return s


def test_init_is_safe_to_run_twice(real_settings):
    db.init_db()
    with db.connect(str(real_settings.database_url)) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        }
    assert {"documents", "chunks", "chunk_sets"} <= tables


def test_init_twice_keeps_chunk_set_rows(real_settings):
    name = "test_initkeep"
    owner = str(real_settings.database_url)
    with db.connect(owner) as conn:
        conn.execute("DELETE FROM chunk_sets WHERE name = %s", (name,))
        conn.execute(
            "INSERT INTO chunk_sets (name, embedder, doc_count, chunk_count, completed_at) "
            "VALUES (%s, 'hash-768', 3, 9, now())",
            (name,),
        )
        conn.commit()
    try:
        db.init_db()
        db.init_db()
        with db.connect(owner) as conn:
            row = conn.execute(
                "SELECT doc_count, chunk_count, completed_at IS NOT NULL "
                "FROM chunk_sets WHERE name = %s",
                (name,),
            ).fetchone()
        assert row == (3, 9, True)
    finally:
        with db.connect(owner) as conn:
            conn.execute("DELETE FROM chunk_sets WHERE name = %s", (name,))
            conn.commit()


def test_reader_can_read(real_settings):
    with db.connect(str(real_settings.reader_database_url)) as conn:
        conn.execute("SELECT count(*) FROM chunks").fetchone()


def test_reader_cannot_write(real_settings):
    with (
        db.connect(str(real_settings.reader_database_url)) as conn,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
    ):
        conn.execute(
            "INSERT INTO documents (slug, title, source_path, content_hash) "
            "VALUES ('x', 'x', 'x', repeat('a', 64))"
        )


def test_reader_can_read_chunk_sets_but_not_change_them(real_settings):
    reader = str(real_settings.reader_database_url)
    with db.connect(reader) as conn:
        conn.execute("SELECT name, completed_at FROM chunk_sets").fetchall()
    statements = (
        "INSERT INTO chunk_sets (name, embedder) VALUES ('test_reader_write', 'x')",
        "UPDATE chunk_sets SET completed_at = now()",
        "DELETE FROM chunk_sets",
    )
    for statement in statements:
        with db.connect(reader) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(statement)


def test_reader_cannot_create_tables(real_settings):
    with (
        db.connect(str(real_settings.reader_database_url)) as conn,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
    ):
        conn.execute("CREATE TABLE sneaky (id int)")
