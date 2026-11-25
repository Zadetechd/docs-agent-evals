"""Data shapes for questions, answers and agent run results.

Every model forbids extra fields, so a typo or a smuggled field is an error
instead of being silently ignored.
"""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import get_settings
from app.retrieval import ChunkSetName

# Hard upper limit baked into the schema. The real limit comes from settings
# (which can be lower) and is checked at validation time.
MAX_QUESTION_CHARS_CEILING = 4000
# Longest error reason stored in a result. Gemini's own message is cut to 300 before this.
MAX_ERROR_CHARS = 500


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS_CEILING)
    chunk_set: ChunkSetName | None = None

    @field_validator("question", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        # Strip first so a whitespace-only question counts as empty.
        return value.strip() if isinstance(value, str) else value

    @field_validator("question")
    @classmethod
    def _check_length(cls, value: str) -> str:
        # Settings are read here, not at import, so the limit can change at runtime.
        limit = get_settings().max_question_chars
        if len(value) > limit:
            raise ValueError(f"question is longer than {limit} characters")
        return value


class ModelCitation(BaseModel):
    """A citation as the model writes it: only the chunk id."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: int = Field(ge=1)

    @model_validator(mode="before")
    @classmethod
    def _ignore_doc_slug(cls, data: object) -> object:
        # We know which page each chunk came from, so a slug from the model is dropped
        # unread. A wrong one must not fail an answer that cites a real chunk.
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k != "doc_slug"}
        return data


class Citation(BaseModel):
    """A citation in a result. The agent fills in doc_slug from what was retrieved."""

    model_config = ConfigDict(extra="forbid")

    doc_slug: str = Field(pattern=r"^[a-z0-9_-]{1,120}$")
    chunk_id: int = Field(ge=1)


class ModelAnswer(BaseModel):
    """The final reply as the model writes it, before its citations are checked."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, max_length=2000)
    citations: list[ModelCitation] = Field(max_length=5)
    refused: bool
    confidence: Literal["low", "medium", "high"]

    @model_validator(mode="after")
    def _answers_need_sources(self) -> "ModelAnswer":
        # A real answer must point at its sources. A refusal may have none.
        if not self.refused and len(self.citations) < 1:
            raise ValueError("an answer that is not a refusal needs at least 1 citation")
        return self


class FinalAnswer(ModelAnswer):
    """A checked answer: the same rules, and every citation also names its page."""

    citations: list[Citation] = Field(max_length=5)


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    args: dict
    ok: bool
    error: str | None = None
    duration_ms: float = Field(ge=0)


class RetrievedRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: int
    doc_slug: str
    heading: str | None = None
    # None for chunks that came from read_section (no similarity score there).
    score: float | None = None


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    # failed_provider_error: the model provider failed (HTTP error, timeout, connection).
    # failed_internal_error: our own agent loop, tools or retrieval failed.
    status: Literal[
        "answered",
        "refused",
        "failed_invalid_output",
        "failed_step_limit",
        "failed_provider_error",
        "failed_internal_error",
    ]
    final: FinalAnswer | None = None
    # Why a failed_* run failed, in one short safe sentence (none for answered or refused).
    # We write it ourselves: it never holds a key, a header or the raw request.
    error: str | None = Field(default=None, max_length=MAX_ERROR_CHARS)
    steps: int = Field(ge=0)
    tool_calls: list[ToolCallRecord]
    retrieved: list[RetrievedRef]
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    # Tokens spent on thinking, summed over all steps (Gemini only, 0 otherwise). They are
    # not part of output_tokens, but est_cost_usd bills them at the output price.
    thinking_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(ge=0)
    est_cost_usd: float | None = None
    provider: str
    model: str
    chunk_set: str
    prompt_version: str
    # Whether FORCE_FINAL_STEP was on. False for results saved before the setting existed.
    force_final_step: bool = False
