"""Turn text into vectors (lists of numbers) so we can search by meaning.

Two providers:
- hash: no network, no key. Good for tests and offline runs. It only matches shared words.
- gemini: real semantic embeddings from Google.

Every vector has exactly 768 numbers and length 1, because the database column is
created with that size and cosine search works best on unit-length vectors.
"""

import contextlib
import hashlib
import math
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

from pydantic import SecretStr

from app.network import is_network_error

EMBEDDING_DIM = 768
# Gemini accepts at most 100 texts per call. The real default is lower (see Settings),
# because the free tier limits how many texts per minute you may send.
MAX_BATCH_SIZE = 100
DEFAULT_BATCH_SIZE = 20
DEFAULT_DELAY_SECONDS = 1.0
MAX_DELAY_SECONDS = 60.0
# Seconds to wait before retry 1, 2 and 3 when Google says "too many requests" and does not
# say how long to wait. The free tier limit is per minute, so the waits grow quickly.
RETRY_WAITS = (5, 15, 45)
# If Google asks for a wait, we respect it, but never longer than this. A huge or hostile
# value must not freeze the program.
MAX_RETRY_AFTER_SECONDS = 120.0

_WORD_RE = re.compile(r"[a-z0-9]+")
_SECONDS_RE = re.compile(r"^(\d+(?:\.\d+)?)s?$")
# Gemini's status word, like RESOURCE_EXHAUSTED. We only print it if it looks like this.
_STATUS_WORD_RE = re.compile(r"^[A-Z_]{1,40}$")


class EmbeddingError(Exception):
    """The embedding step failed. The message is written by us and is safe to print.

    It never holds request text, response text, a key or a connection string. Only these
    are ever included: an HTTP code, Gemini's status word, retry counts and sizes. The
    ingest and search commands print this message in full. Any other error type prints
    only its class name.
    """


class EmbeddingProviderError(EmbeddingError):
    """The embedding API failed: an HTTP error, or a network timeout or connection error."""


class Embedder(Protocol):
    name: str
    model: str

    @property
    def embedder_id(self) -> str:
        """Stored with every chunk, so search can refuse vectors from another embedder."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def build_embedding_text(title: str, heading: str | None, content: str) -> str:
    """Text that gets embedded for one chunk.

    We add the page title and section heading in front of the content, because a
    chunk like "Use it with a list" means little alone but a lot with its heading.
    Ingestion calls this for every embedder. Only the raw content is stored in
    chunks.content, so answers and citations show the original text.
    """
    head = f"{title} > {heading}" if heading else title
    return f"{head}\n\n{content}"


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        raise ValueError("Cannot normalise a zero vector.")
    return [x / norm for x in vec]


class HashEmbedder:
    """Counts words into 768 buckets. Deterministic and offline.

    We use hashlib, never Python's built-in hash(), because the built-in one gives
    different numbers on every program start and would break stored vectors.
    """

    name = "hash"

    def __init__(self, model: str = "hash-768") -> None:
        self.model = model

    @property
    def embedder_id(self) -> str:
        return f"hash-{EMBEDDING_DIM}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * EMBEDDING_DIM
        for word in _WORD_RE.findall(text.lower()):
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest, "big") % EMBEDDING_DIM] += 1.0
        if not any(vec):
            # No words: use a fixed unit vector so we never divide by zero.
            vec[0] = 1.0
            return vec
        return _normalise(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _http_code(exc: Exception) -> int | None:
    """The HTTP code of a Gemini API error, or None if this is not one."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599:
        return code
    return None


def _describe_api_error(exc: Exception, code: int) -> str:
    """Safe one-line text for a Gemini API error: only the HTTP code and the status word."""
    status = getattr(exc, "status", None)
    if isinstance(status, str) and _STATUS_WORD_RE.match(status):
        return f"Gemini API error (HTTP {code} {status})."
    return f"Gemini API error (HTTP {code})."


def _is_rate_limit(exc: Exception) -> bool:
    # The google-genai SDK errors carry the HTTP status in a `code` attribute.
    # Other HTTP libraries use `status_code`. Checking the attribute (not the
    # exception class) keeps this working with a simple fake error in tests,
    # and means we never need to import the SDK here.
    return getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429


def _parse_seconds(value: Any) -> float | None:
    """Read a wait like 34, 34.5, "34" or "34.5s". Anything else gives None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        seconds = float(value)
    elif isinstance(value, str):
        match = _SECONDS_RE.match(value.strip())
        if match is None:
            return None
        seconds = float(match.group(1))
    else:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _retry_after_seconds(exc: Exception) -> float | None:
    """How long Gemini asked us to wait, if it said so. Capped at MAX_RETRY_AFTER_SECONDS.

    Two places may hold it: a Retry-After header, or a RetryInfo entry in the error details
    (for example "retryDelay": "34s"). Returns None when neither is there or readable.
    """
    candidates: list[Any] = []
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        with contextlib.suppress(Exception):
            candidates.append(headers.get("retry-after"))
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        inner = details.get("error")
        if isinstance(inner, dict):
            details = inner
        details = details.get("details")
    if isinstance(details, list):
        for item in details:
            if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
                candidates.append(item.get("retryDelay"))
    for candidate in candidates:
        seconds = _parse_seconds(candidate)
        if seconds is not None:
            return min(seconds, MAX_RETRY_AFTER_SECONDS)
    return None


class GeminiEmbedder:
    name = "gemini"

    def __init__(
        self,
        api_key: SecretStr | str,
        model: str,
        sleep: Callable[[float], None] = time.sleep,
        client: Any = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        delay_seconds: float = DEFAULT_DELAY_SECONDS,
    ) -> None:
        if not 1 <= batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be 1 to {MAX_BATCH_SIZE}.")
        if not 0 <= delay_seconds <= MAX_DELAY_SECONDS:
            raise ValueError(f"delay_seconds must be 0 to {MAX_DELAY_SECONDS:g}.")
        self.model = model
        self._sleep = sleep
        self._batch_size = batch_size
        self._delay_seconds = delay_seconds
        self._batches_sent = 0
        if client is None:
            # Imported here so tests and hash-only runs do not need the SDK.
            from google import genai

            key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
            client = genai.Client(api_key=key)
        self._client = client

    @property
    def embedder_id(self) -> str:
        return f"{self.model}-{EMBEDDING_DIM}"

    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        config = {"task_type": task_type, "output_dimensionality": EMBEDDING_DIM}
        response = self._call_with_retry(batch, config)
        embeddings = response.embeddings
        if embeddings is None or len(embeddings) != len(batch):
            raise EmbeddingError("Gemini returned a different number of vectors than texts.")
        out: list[list[float]] = []
        for emb in embeddings:
            values = list(emb.values or [])
            if len(values) != EMBEDDING_DIM:
                raise EmbeddingError(
                    f"Gemini returned a vector of size {len(values)}, expected {EMBEDDING_DIM}."
                )
            try:
                out.append(_normalise([float(v) for v in values]))
            except (ValueError, TypeError):
                raise EmbeddingError("Gemini returned an empty or unusable vector.") from None
        return out

    def _call_with_retry(self, batch: list[str], config: dict[str, Any]) -> Any:
        retries = 0
        while True:
            try:
                return self._client.models.embed_content(
                    model=self.model, contents=batch, config=config
                )
            except Exception as exc:
                if _is_rate_limit(exc):
                    if retries >= len(RETRY_WAITS):
                        # `from None`: our own message only, so nothing from the request
                        # or the response can leak through the chained error.
                        raise EmbeddingProviderError(
                            f"Gemini rate limit (HTTP 429): gave up after {retries} retries. "
                            "Try again later or lower EMBED_BATCH_SIZE."
                        ) from None
                    asked = _retry_after_seconds(exc)
                    self._sleep(asked if asked is not None else RETRY_WAITS[retries])
                    retries += 1
                    continue
                code = _http_code(exc)
                if code is not None:
                    raise EmbeddingProviderError(_describe_api_error(exc, code)) from None
                if is_network_error(exc):
                    raise EmbeddingProviderError(
                        f"Gemini network error ({type(exc).__name__})."
                    ) from None
                raise  # our own problem: let the caller decide (class name only)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            # Pause between batches, also across calls (ingest sends one call per page),
            # so we stay under the free tier limit. Never before the very first batch.
            if self._batches_sent > 0 and self._delay_seconds > 0:
                self._sleep(self._delay_seconds)
            out.extend(self._embed_batch(texts[i : i + self._batch_size], "RETRIEVAL_DOCUMENT"))
            self._batches_sent += 1
        return out

    def embed_query(self, text: str) -> list[float]:
        # One text, one call: no batching and no pause needed.
        return self._embed_batch([text], "RETRIEVAL_QUERY")[0]


def get_embedder(settings: Any) -> Embedder:
    provider = settings.embedding_provider
    if provider == "hash":
        return HashEmbedder()
    if provider == "gemini":
        return GeminiEmbedder(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.embedding_model,
            batch_size=settings.embed_batch_size,
            delay_seconds=settings.embed_delay_seconds,
        )
    raise ValueError(f"Unknown embedding provider: {provider!r}")
