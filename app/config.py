"""All settings come from environment variables (or a local .env file).

Nothing secret is written in code. If a setting is missing or wrong, the app
stops at startup with a clear message instead of failing later in a confusing way.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The database column for embeddings is created with this exact size.
# Changing it means changing app/schema.sql and re-ingesting everything.
SCHEMA_EMBEDDING_DIM = 768


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database
    database_url: PostgresDsn
    reader_database_url: PostgresDsn

    # Model provider
    llm_provider: Literal["mock", "gemini", "claude"] = "mock"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    anthropic_api_key: SecretStr | None = None
    claude_model: str = "claude-haiku-5-5"
    # How random the model's word choice is. Lower is more repeatable, not perfectly so.
    # Some models ignore or reject this: see temperature_report in app/providers.
    gemini_temperature: float = Field(default=0.0, ge=0, le=2)
    claude_temperature: float = Field(default=0.0, ge=0, le=2)

    # Embeddings
    embedding_provider: Literal["hash", "gemini"] = "hash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = SCHEMA_EMBEDDING_DIM
    # Ingest sends chunks to Gemini in batches of this size, and pauses between batches.
    # The free tier limits how much you may send per minute, so small and slow is safer.
    embed_batch_size: int = Field(default=20, ge=1, le=100)
    embed_delay_seconds: float = Field(default=1.0, ge=0, le=60)

    # Retrieval and agent limits
    chunk_size_words: int = Field(default=600, ge=50, le=2000)
    chunk_overlap_words: int = Field(default=60, ge=0, le=500)
    top_k: int = Field(default=5, ge=1, le=20)
    max_agent_steps: int = Field(default=5, ge=1, le=10)
    max_question_chars: int = Field(default=500, ge=10, le=4000)
    # Which system prompt the agent uses (see SYSTEM_PROMPTS in app/agent.py).
    prompt_version: Literal["v1.1", "v2.1"] = "v1.1"
    # When true, the agent's last allowed step offers no tools and asks for the answer, so
    # a run ends with an answer or a refusal instead of hitting the step limit.
    force_final_step: bool = False
    # Which set of chunks the agent reads. Same allowed characters as everywhere else.
    chunk_set: str = Field(default="w600", pattern=r"^[a-z0-9_-]{1,40}$")

    @model_validator(mode="after")
    def check_consistency(self) -> "Settings":
        # Stop early if a real provider is chosen without its key.
        needs_gemini = self.llm_provider == "gemini" or self.embedding_provider == "gemini"
        if needs_gemini and not _has_value(self.gemini_api_key):
            raise ValueError("GEMINI_API_KEY is required when using the gemini provider.")
        if self.llm_provider == "claude" and not _has_value(self.anthropic_api_key):
            raise ValueError("ANTHROPIC_API_KEY is required when LLM_PROVIDER=claude.")

        if self.embedding_dim != SCHEMA_EMBEDDING_DIM:
            raise ValueError(
                f"EMBEDDING_DIM must be {SCHEMA_EMBEDDING_DIM} to match the database column."
            )
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("CHUNK_OVERLAP_WORDS must be smaller than CHUNK_SIZE_WORDS.")
        return self


def _has_value(secret: SecretStr | None) -> bool:
    return secret is not None and secret.get_secret_value().strip() != ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
