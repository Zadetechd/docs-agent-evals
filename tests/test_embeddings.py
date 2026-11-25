import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.embeddings import (
    EmbeddingError,
    EmbeddingProviderError,
    GeminiEmbedder,
    HashEmbedder,
    build_embedding_text,
    get_embedder,
)
from tests.conftest import make_settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def test_hash_dim_768():
    assert len(HashEmbedder().embed_query("hello world")) == 768


def test_hash_is_normalised():
    assert norm(HashEmbedder().embed_query("path parameters in fastapi")) == pytest.approx(1.0)


def test_hash_deterministic_across_calls():
    e = HashEmbedder()
    assert e.embed_query("query parameters") == e.embed_query("query parameters")


def test_hash_deterministic_across_processes():
    # Python's built-in hash() changes per process; hashlib must not.
    code = (
        "from app.embeddings import HashEmbedder;"
        "v=HashEmbedder().embed_query('query parameters');"
        "print([i for i,x in enumerate(v) if x])"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
            cwd=ROOT,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outs) == 1


def test_hash_same_for_doc_and_query():
    e = HashEmbedder()
    assert e.embed_documents(["some text here"])[0] == e.embed_query("some text here")


def test_hash_shared_words_closer_than_unrelated():
    e = HashEmbedder()
    q = e.embed_query("how to declare path parameters")
    related = e.embed_query("path parameters are declared with curly braces")
    unrelated = e.embed_query("database migrations and deployment of containers")
    assert dot(q, related) > dot(q, unrelated)


def test_hash_empty_text_ok():
    v = HashEmbedder().embed_query("")
    assert len(v) == 768
    assert norm(v) == pytest.approx(1.0)
    assert HashEmbedder().embed_query("!!! ???") == v


def test_get_embedder_returns_hash_by_default():
    e = get_embedder(make_settings())
    assert isinstance(e, HashEmbedder)
    assert e.name == "hash"


def test_get_embedder_unknown_provider_raises():
    with pytest.raises(ValueError):
        get_embedder(SimpleNamespace(embedding_provider="nope"))


def test_hash_embedder_id():
    assert HashEmbedder().embedder_id == "hash-768"


def test_gemini_embedder_id_uses_model_and_dimension():
    assert make_gemini(FakeClient()).embedder_id == "gemini-embedding-001-768"


def test_embedder_ids_differ_between_providers():
    assert HashEmbedder().embedder_id != make_gemini(FakeClient()).embedder_id


def test_embed_documents_empty_list():
    assert HashEmbedder().embed_documents([]) == []


def test_build_embedding_text_with_and_without_heading():
    assert build_embedding_text("Title", "Head", "Body") == "Title > Head\n\nBody"
    assert build_embedding_text("Title", None, "Body") == "Title\n\nBody"
    assert build_embedding_text("Title", "", "Body") == "Title\n\nBody"


# ---- Gemini, with a fake client (no SDK, no network, no key) ----


def rate_limit_error():
    # A real google-genai 429 error, built the way the SDK builds it.
    return genai_errors.ClientError(
        429, {"error": {"code": 429, "message": "slow down", "status": "RESOURCE_EXHAUSTED"}}
    )


class FakeClient:
    """Mimics client.models.embed_content. `script` items are exceptions or None (success)."""

    def __init__(self, script=None, dim=768, value=3.0):
        self.script = list(script or [])
        self.dim = dim
        self.value = value
        self.calls = []
        self.models = self

    def embed_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self.script:
            item = self.script.pop(0)
            if item is not None:
                raise item
        emb = [SimpleNamespace(values=[self.value] * self.dim) for _ in contents]
        return SimpleNamespace(embeddings=emb)


def make_gemini(client, sleeps=None, key="SECRET-KEY-123", batch_size=100, delay_seconds=0.0):
    """Defaults: biggest batches and no pause, so tests that are not about pacing stay simple."""
    sleeps = sleeps if sleeps is not None else []
    return GeminiEmbedder(
        key,
        "gemini-embedding-001",
        sleep=sleeps.append,
        client=client,
        batch_size=batch_size,
        delay_seconds=delay_seconds,
    )


def test_gemini_retries_429_with_waits():
    sleeps = []
    client = FakeClient([rate_limit_error(), rate_limit_error(), None])
    vec = make_gemini(client, sleeps).embed_query("hi")
    assert sleeps == [5, 15]
    assert len(client.calls) == 3
    assert len(vec) == 768


def test_gemini_gives_up_after_three_retries():
    sleeps = []
    client = FakeClient([rate_limit_error()] * 4)
    with pytest.raises(EmbeddingError) as info:
        make_gemini(client, sleeps).embed_query("hi")
    assert sleeps == [5, 15, 45]
    assert len(client.calls) == 4
    assert str(info.value) == (
        "Gemini rate limit (HTTP 429): gave up after 3 retries. "
        "Try again later or lower EMBED_BATCH_SIZE."
    )


def test_gemini_non_429_not_retried():
    sleeps = []
    err = genai_errors.ServerError(
        500, {"error": {"code": 500, "message": "server broke", "status": "INTERNAL"}}
    )
    client = FakeClient([err])
    with pytest.raises(EmbeddingError) as info:
        make_gemini(client, sleeps).embed_query("hi")
    assert sleeps == []
    assert len(client.calls) == 1
    # Only the HTTP code and Gemini's status word. Not the "server broke" message text.
    assert str(info.value) == "Gemini API error (HTTP 500 INTERNAL)."


def test_gemini_client_error_400_not_retried():
    err = genai_errors.ClientError(
        400, {"error": {"code": 400, "message": "bad request", "status": "INVALID_ARGUMENT"}}
    )
    sleeps = []
    client = FakeClient([err])
    with pytest.raises(EmbeddingError) as info:
        make_gemini(client, sleeps).embed_query("hi")
    assert sleeps == []
    assert len(client.calls) == 1
    assert str(info.value) == "Gemini API error (HTTP 400 INVALID_ARGUMENT)."
    assert "bad request" not in str(info.value)


def test_gemini_batches_of_100():
    client = FakeClient()
    out = make_gemini(client).embed_documents([f"t{i}" for i in range(250)])
    assert [len(c["contents"]) for c in client.calls] == [100, 100, 50]
    assert len(out) == 250


def test_gemini_output_is_renormalised():
    out = make_gemini(FakeClient(value=3.0)).embed_documents(["a"])[0]
    assert norm(out) == pytest.approx(1.0)


def test_gemini_wrong_size_vector_raises():
    with pytest.raises(EmbeddingError, match="size 3072, expected 768"):
        make_gemini(FakeClient(dim=3072)).embed_documents(["a"])


def test_gemini_zero_vector_raises_embedding_error():
    with pytest.raises(EmbeddingError):
        make_gemini(FakeClient(value=0.0)).embed_documents(["a"])


@pytest.mark.parametrize("cls", [ConnectionError, TimeoutError])
def test_gemini_network_error_is_a_provider_error_with_the_class_only(cls):
    client = FakeClient([cls("secret host name")])
    with pytest.raises(EmbeddingProviderError) as info:
        make_gemini(client).embed_query("hi")
    assert str(info.value) == f"Gemini network error ({cls.__name__})."


def test_gemini_our_own_error_is_not_wrapped():
    client = FakeClient([KeyError("x")])
    with pytest.raises(KeyError):
        make_gemini(client).embed_query("hi")


def test_gemini_api_error_with_odd_status_word_leaves_it_out():
    err = genai_errors.ServerError(
        503, {"error": {"code": 503, "message": "m", "status": "bad status; SECRET-KEY-123"}}
    )
    with pytest.raises(EmbeddingError) as info:
        make_gemini(FakeClient([err])).embed_query("hi")
    assert str(info.value) == "Gemini API error (HTTP 503)."
    assert isinstance(info.value, EmbeddingProviderError)


def test_gemini_wrong_count_raises():
    client = FakeClient()
    client.embed_content = lambda model, contents, config: SimpleNamespace(embeddings=[])
    with pytest.raises(EmbeddingError):
        make_gemini(client).embed_documents(["a"])


def test_gemini_task_types_and_dimension():
    client = FakeClient()
    g = make_gemini(client)
    g.embed_documents(["a"])
    g.embed_query("b")
    assert client.calls[0]["config"]["task_type"] == "RETRIEVAL_DOCUMENT"
    assert client.calls[1]["config"]["task_type"] == "RETRIEVAL_QUERY"
    assert all(c["config"]["output_dimensionality"] == 768 for c in client.calls)
    assert client.calls[0]["model"] == "gemini-embedding-001"


def test_gemini_key_not_in_error_message():
    key = "SECRET-KEY-123"
    for script, exc_type in (([rate_limit_error()] * 4, EmbeddingError),):
        with pytest.raises(exc_type) as info:
            make_gemini(FakeClient(script), key=key).embed_query("hi")
        assert key not in str(info.value)
    with pytest.raises(EmbeddingError) as info:
        make_gemini(FakeClient(dim=5), key=key).embed_query("hi")
    assert key not in str(info.value)


def rate_limit_error_with_delay(delay):
    return genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "slow down",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.Help", "links": []},
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
                ],
            }
        },
    )


def test_429_respects_retry_delay_from_gemini():
    sleeps = []
    client = FakeClient([rate_limit_error_with_delay("34s"), rate_limit_error_with_delay("2.5s")])
    make_gemini(client, sleeps).embed_query("hi")
    assert sleeps == [34.0, 2.5]


def test_429_retry_delay_is_capped():
    sleeps = []
    client = FakeClient([rate_limit_error_with_delay("99999s")])
    make_gemini(client, sleeps).embed_query("hi")
    assert sleeps == [120.0]


@pytest.mark.parametrize("bad", ["soon", "-5s", "nans", "", None, 12.5e400, [1], {"a": 1}])
def test_429_unreadable_retry_delay_falls_back_to_default_waits(bad):
    sleeps = []
    client = FakeClient([rate_limit_error_with_delay(bad)])
    make_gemini(client, sleeps).embed_query("hi")
    assert sleeps == [5]


def test_429_retry_after_header_is_respected():
    err = rate_limit_error()
    err.response = SimpleNamespace(headers={"retry-after": "7"})
    sleeps = []
    make_gemini(FakeClient([err]), sleeps).embed_query("hi")
    assert sleeps == [7.0]


def test_batch_size_is_used_and_pause_goes_between_batches_only():
    sleeps = []
    client = FakeClient()
    out = make_gemini(client, sleeps, batch_size=20, delay_seconds=1.5).embed_documents(
        [f"t{i}" for i in range(45)]
    )
    assert [len(c["contents"]) for c in client.calls] == [20, 20, 5]
    assert len(out) == 45
    # Two pauses for three batches: none before the first.
    assert sleeps == [1.5, 1.5]


def test_pause_also_applies_between_separate_calls():
    # Ingest sends one call per page, so the pause must carry over from call to call.
    sleeps = []
    g = make_gemini(FakeClient(), sleeps, batch_size=20, delay_seconds=1.0)
    g.embed_documents(["a"])
    assert sleeps == []
    g.embed_documents(["b"])
    assert sleeps == [1.0]


def test_zero_delay_never_sleeps_and_queries_are_never_paused():
    sleeps = []
    g = make_gemini(FakeClient(), sleeps, batch_size=1, delay_seconds=0)
    g.embed_documents(["a", "b", "c"])
    assert sleeps == []
    g2 = make_gemini(FakeClient(), sleeps, delay_seconds=5.0)
    g2.embed_documents(["a"])
    g2.embed_query("q")
    assert sleeps == []


@pytest.mark.parametrize(("batch", "delay"), [(0, 1.0), (101, 1.0), (20, -1.0), (20, 61.0)])
def test_gemini_rejects_out_of_range_pacing(batch, delay):
    with pytest.raises(ValueError):
        make_gemini(FakeClient(), batch_size=batch, delay_seconds=delay)


def test_get_embedder_passes_pacing_settings_to_gemini():
    e = get_embedder(
        make_settings(
            embedding_provider="gemini",
            gemini_api_key="k",
            embed_batch_size=7,
            embed_delay_seconds=2.5,
        )
    )
    assert e._batch_size == 7
    assert e._delay_seconds == 2.5
