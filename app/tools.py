"""The tools the model may call, and the single safe door to run them.

Rules this file enforces:
- Every tool has a Pydantic args model with extra="forbid", so the model can never add
  fields. In particular it can never pick the chunk set or top_k: those come from the
  ToolContext that the agent builds for each run.
- Unknown tool names and bad arguments never raise. They come back as a failed outcome
  with a short message, and that message never repeats the model's values.
- Text from documents is untrusted data. It is wrapped in <document> tags so the model
  can tell data from instructions.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app import retrieval
from app.calculator import CalculatorError, format_result, safe_eval
from app.embeddings import Embedder, EmbeddingProviderError
from app.providers.base import ProviderError, ToolSpec

logger = logging.getLogger(__name__)

MAX_ERROR_CHARS = 300


class FatalToolError(Exception):
    """The run cannot continue because something on our side broke (for example an
    incomplete chunk set, or a database that cannot be reached).

    Private to the agent: the loop catches it and ends the run as failed_internal_error.
    """


@dataclass
class ToolContext:
    """Per-run settings and state. The agent makes a new one for every run."""

    chunk_set: str
    top_k: int
    embedder: Embedder | None = None
    # chunk_id -> doc_slug for every chunk the model has been shown, so citations can be checked.
    seen_chunks: dict[int, str] = field(default_factory=dict)


@dataclass
class ToolOutcome:
    ok: bool
    text: str
    chunks: list[Any] = field(default_factory=list)
    error: str | None = None


class SearchDocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class ReadSectionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_slug: retrieval.SlugName
    heading: Annotated[str, Field(min_length=1, max_length=300)]


class CalculateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: Annotated[str, Field(min_length=1, max_length=100)]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[Any, ToolContext], ToolOutcome]


_DOC_TAG_RE = re.compile(r"(?i)<(/?document)")


def _escape_doc_tags(value: str) -> str:
    """Neutralise only the sequences that could open or close our wrapper tag.

    Other angle brackets (code like a < b, List[int], <div>) stay as they are, so
    code snippets from the docs are not damaged.
    """
    return _DOC_TAG_RE.sub(r"&lt;\1", value)


def wrap_document(chunk_id: int, slug: str, text: str) -> str:
    """Wrap one chunk as <document id="N" slug="S">...</document>.

    The text is untrusted, so it cannot contain a real opening or closing document tag.
    The agent loop and the mock provider both rely on this exact form.
    """
    open_tag = f'<document id="{int(chunk_id)}" slug="{_escape_doc_tags(slug)}">'
    return open_tag + "\n" + _escape_doc_tags(text) + "\n</document>"


def _format_chunk(chunk_id: int, slug: str, heading: str | None, content: str) -> str:
    # The heading goes into the body as a first line, not into an attribute.
    body = "Heading: " + heading + "\n" + content if heading else content
    return wrap_document(chunk_id, slug, body)


def _chunk_dict(chunk: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_slug": chunk.doc_slug,
        "heading": chunk.heading,
        "content": chunk.content,
        "score": getattr(chunk, "score", None),
    }


def _outcome_from_chunks(chunks: list[Any], ctx: ToolContext) -> ToolOutcome:
    for chunk in chunks:
        ctx.seen_chunks[chunk.chunk_id] = chunk.doc_slug
    text = "\n\n".join(_format_chunk(c.chunk_id, c.doc_slug, c.heading, c.content) for c in chunks)
    return ToolOutcome(ok=True, text=text, chunks=[_chunk_dict(c) for c in chunks])


def _run_search_docs(args: SearchDocsArgs, ctx: ToolContext) -> ToolOutcome:
    # chunk_set and top_k come from ctx, never from the model.
    results = retrieval.search(args.query, ctx.chunk_set, ctx.top_k, ctx.embedder)
    if not results:
        return ToolOutcome(ok=True, text="No results found.")
    return _outcome_from_chunks(results, ctx)


def _run_read_section(args: ReadSectionArgs, ctx: ToolContext) -> ToolOutcome:
    try:
        chunks = retrieval.read_section_chunks(args.doc_slug, ctx.chunk_set, args.heading)
    except retrieval.SectionNotFoundError:
        return _fail("No such section. Check the doc_slug and the exact heading from a search.")
    return _outcome_from_chunks(chunks, ctx)


def _run_calculate(args: CalculateArgs, ctx: ToolContext) -> ToolOutcome:
    try:
        return ToolOutcome(ok=True, text=format_result(safe_eval(args.expression)))
    except CalculatorError as exc:
        return _fail(str(exc))


def _fail(message: str) -> ToolOutcome:
    return ToolOutcome(ok=False, text=message, error=message)


TOOLS: dict[str, Tool] = {
    "search_docs": Tool(
        name="search_docs",
        description=(
            "Search the FastAPI docs by meaning. Returns the closest passages, each with "
            "an id and a document name."
        ),
        args_model=SearchDocsArgs,
        run=_run_search_docs,
    ),
    "read_section": Tool(
        name="read_section",
        description=(
            "Read every passage of one section of a document, in order. Use the doc_slug "
            "and the exact heading shown by search_docs."
        ),
        args_model=ReadSectionArgs,
        run=_run_read_section,
    ),
    "calculate": Tool(
        name="calculate",
        description=(
            "Do plain arithmetic with numbers and + - * / // % ** and parentheses. "
            "Max 100 characters."
        ),
        args_model=CalculateArgs,
        run=_run_calculate,
    ),
}


def tool_specs() -> list[ToolSpec]:
    return [
        ToolSpec(
            name=t.name, description=t.description, json_schema=t.args_model.model_json_schema()
        )
        for t in TOOLS.values()
    ]


def _clean(value: object, limit: int) -> str:
    """Shorten and escape text so it cannot add log lines or flood a message."""
    return repr(str(value)[:limit])[1:-1]


def _validation_message(exc: ValidationError) -> str:
    # Only where the problem is and what is wrong. Never the input value itself.
    parts = []
    for err in exc.errors(include_input=False, include_url=False, include_context=False):
        where = ".".join(_clean(p, 40) for p in err["loc"]) or "arguments"
        parts.append(f"{where}: {_clean(err['msg'], 100)}")
    return _clean("; ".join(parts), MAX_ERROR_CHARS)[:MAX_ERROR_CHARS]


def run_tool(name: str, raw_args: Any, ctx: ToolContext) -> ToolOutcome:
    """Run one tool call from the model. Bad input gives a failed outcome, never an exception.

    Two errors tell the agent loop to stop the run: ProviderError (the embedding API
    failed) and FatalToolError (anything unexpected on our side). Carrying on after either
    could end in a refusal that looks correct only because the search was broken.
    """
    tool = TOOLS.get(name) if isinstance(name, str) else None
    if tool is None:
        # Repr-escape and shorten the name: the model chose it, so it could contain newlines.
        logger.warning("Rejected unknown tool name: %s", _clean(name, 50))
        return _fail("unknown tool")

    try:
        args = tool.args_model.model_validate(raw_args)
    except ValidationError as exc:
        return _fail(f"invalid arguments: {_validation_message(exc)}"[:MAX_ERROR_CHARS])

    try:
        return tool.run(args, ctx)
    except retrieval.ChunkSetNotReadyError as exc:
        raise FatalToolError(str(exc)) from exc
    except EmbeddingProviderError as exc:
        # Its message is written by us and is safe to show.
        raise ProviderError(str(exc)) from None
    except Exception as exc:
        # Class only: the message of a database error can hold connection details.
        logger.error("Tool %s failed with %s", tool.name, type(exc).__name__)
        raise FatalToolError(f"Tool {tool.name} failed ({type(exc).__name__}).") from None
