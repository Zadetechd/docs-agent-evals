import secrets

import pytest
from pydantic import ValidationError

from app import db
from app.config import Settings, get_settings
from app.embeddings import HashEmbedder
from app.ingest import ingest_corpus

BASE_ENV = {
    "database_url": "postgresql://docs_owner:owner_password_123@localhost:5432/docs_agent",
    "reader_database_url": "postgresql://docs_reader:reader_password_123@localhost:5432/docs_agent",
}


def make_settings(**overrides) -> Settings:
    """Build settings for tests only. Ignores your real .env file on purpose."""
    return Settings(_env_file=None, **{**BASE_ENV, **overrides})


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture(scope="session")
def owner_url():
    """Owner database URL for tests that must write. Skips when there is no usable database."""
    try:
        s = get_settings()
    except ValidationError:
        pytest.skip("No valid .env settings for the database.")
    url = str(s.database_url)
    if not db.ping(url):
        pytest.skip("Database not reachable. Start it with: docker compose up -d")
    db.init_db()
    return url


@pytest.fixture(scope="session")
def test_chunk_set(owner_url):
    """The real corpus, embedded offline, in a throwaway test_<8 hex> chunk set.

    Only this set's chunks are deleted at the end. The documents rows are shared with real
    chunk sets, so they are never touched.
    """
    name = f"test_{secrets.token_hex(4)}"
    try:
        ingest_corpus(name, 600, 60, HashEmbedder(), owner_url)
        yield name
    finally:
        with db.connect(owner_url) as conn:
            conn.execute("DELETE FROM chunks WHERE chunk_set = %s", (name,))
            conn.execute("DELETE FROM chunk_sets WHERE name = %s", (name,))
            conn.commit()
