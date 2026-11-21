import pytest

from app.config import Settings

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
