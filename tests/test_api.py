import json

import pytest
from fastapi.testclient import TestClient

from app import main, retrieval, run_log, schemas
from app.agent import AgentTrace
from app.config import get_settings
from app.schemas import AgentResult
from tests.conftest import make_settings


def _client(monkeypatch, db_ok: bool) -> TestClient:
    monkeypatch.setattr(main, "get_settings", lambda: make_settings())
    monkeypatch.setattr(main.db, "ping", lambda url: db_ok)
    return TestClient(main.app)


def test_health_ok_when_database_up(monkeypatch):
    res = _client(monkeypatch, db_ok=True).get("/health")
    assert res.status_code == 200
    assert res.json()["database"] == "ok"


def test_health_503_when_database_down(monkeypatch):
    res = _client(monkeypatch, db_ok=False).get("/health")
    assert res.status_code == 503
    assert res.json()["status"] == "degraded"


def test_health_never_leaks_secrets(monkeypatch):
    res = _client(monkeypatch, db_ok=True).get("/health")
    text = res.text
    assert "password" not in text
    assert "postgresql://" not in text


def test_oversized_body_is_refused(monkeypatch):
    client = _client(monkeypatch, db_ok=True)
    res = client.post("/health", content=b"x" * (main.MAX_BODY_BYTES + 1))
    assert res.status_code == 413


# ---------------------------------------------------------------------------
# POST /ask
# ---------------------------------------------------------------------------


class FakeClock:
    """A clock the test moves by hand, so rate limit tests never sleep."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _fresh_limiter_and_log(monkeypatch, tmp_path):
    """Every test starts with an empty rate limiter and writes its run log under tmp_path."""
    monkeypatch.setattr(main, "RATE_LIMITER", main.RateLimiter())
    monkeypatch.setattr(run_log, "LOG_PATH", tmp_path / "logs" / "runs.jsonl")


def _log_lines(tmp_path) -> list[dict]:
    path = tmp_path / "logs" / "runs.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def _ask_client(monkeypatch, client=None, **overrides) -> TestClient:
    settings = make_settings(llm_provider="mock", embedding_provider="hash", **overrides)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(schemas, "get_settings", lambda: settings)
    # raise_server_exceptions=False so we see the 500 response a real caller would get.
    kwargs = {"client": client} if client else {}
    return TestClient(main.app, raise_server_exceptions=False, **kwargs)


def _stub_agent(monkeypatch, status="failed_provider_error", seen=None, error=None):
    """Replace the agent with a stub that returns an empty result with the given status."""

    def fake(question, settings, provider=None, chunk_set=None, embedder=None):
        if seen is not None:
            seen.update(question=question, chunk_set=chunk_set)
        result = AgentResult(
            status=status,
            final=None,
            error=error,
            steps=1,
            tool_calls=[],
            retrieved=[],
            input_tokens=0,
            output_tokens=0,
            latency_ms=1.0,
            provider="mock",
            model="mock",
            chunk_set=chunk_set,
            prompt_version="test",
        )
        return result, AgentTrace()

    monkeypatch.setattr(main, "run_agent_with_trace", fake)


@pytest.mark.db
def test_ask_end_to_end_mock_hash(monkeypatch, tmp_path, test_chunk_set):
    # Real reader URL from the environment, but forced to the offline providers.
    real = get_settings().model_copy(update={"llm_provider": "mock", "embedding_provider": "hash"})
    monkeypatch.setattr(main, "get_settings", lambda: real)
    monkeypatch.setattr(schemas, "get_settings", lambda: real)
    monkeypatch.setattr(retrieval, "get_settings", lambda: real)
    client = TestClient(main.app, raise_server_exceptions=False)

    question = "How do I declare a path parameter?"
    res = client.post("/ask", json={"question": question, "chunk_set": test_chunk_set})

    assert res.status_code == 200, res.text
    result = AgentResult.model_validate(res.json())
    assert result.status == "answered"
    assert result.final is not None and result.final.citations
    assert result.retrieved
    assert result.chunk_set == test_chunk_set
    lines = _log_lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["question"] == question
    assert lines[0]["result"]["run_id"] == result.run_id


def test_ask_default_chunk_set_comes_from_settings(monkeypatch):
    client = _ask_client(monkeypatch, chunk_set="from-settings")
    seen: dict = {}
    _stub_agent(monkeypatch, status="refused", seen=seen)
    res = client.post("/ask", json={"question": "What is FastAPI?"})
    assert res.status_code == 200
    assert seen["chunk_set"] == "from-settings"
    assert res.json()["chunk_set"] == "from-settings"
    # An explicit chunk_set wins over the setting.
    client.post("/ask", json={"question": "What is FastAPI?", "chunk_set": "other"})
    assert seen["chunk_set"] == "other"


def test_ask_rejects_bad_input(monkeypatch):
    client = _ask_client(monkeypatch, max_question_chars=50)
    _stub_agent(monkeypatch, status="refused")
    junk = "J" * 1000
    good = "What is FastAPI?"
    cases = [
        {"json": {"question": ""}},
        {"json": {"question": "   \n\t "}},
        {"json": {"question": "q" * 51}},
        {"json": {"question": junk}},
        {"json": {}},
        {"json": {"question": good, "extra": junk}},
        {"json": {"question": good, "chunk_set": "Bad;Set"}},
        {"json": {"question": good, "chunk_set": junk}},
        {"json": {"question": good, junk: 1}},
        {"content": b"this is not json", "headers": {"content-type": "application/json"}},
    ]
    # 10 cases fit inside the rate limit of 10.
    assert len(cases) <= main.RATE_LIMIT_REQUESTS
    for case in cases:
        res = client.post("/ask", **case)
        assert res.status_code == 422, case
        assert junk not in res.text, case
        for err in res.json()["detail"]:
            assert set(err) == {"loc", "msg"}


def test_ask_11th_request_gets_429(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(main, "RATE_LIMITER", main.RateLimiter(clock=clock))
    client = _ask_client(monkeypatch)
    _stub_agent(monkeypatch, status="refused")
    body = {"question": "What is FastAPI?"}

    for _ in range(10):
        assert client.post("/ask", json=body).status_code == 200
    res = client.post("/ask", json=body)
    assert res.status_code == 429
    assert res.json() == {"detail": "Too many requests. Try again in a minute."}
    assert int(res.headers["Retry-After"]) >= 1

    # A different peer address has its own window.
    other = _ask_client(monkeypatch, client=("1.2.3.4", 5000))
    assert other.post("/ask", json=body).status_code == 200

    # Time passes: the old requests fall out of the window.
    clock.now += 61
    assert client.post("/ask", json=body).status_code == 200


def test_rate_limit_ignores_forwarded_headers(monkeypatch):
    client = _ask_client(monkeypatch)
    _stub_agent(monkeypatch, status="refused")
    body = {"question": "What is FastAPI?"}
    codes = [
        client.post(
            "/ask",
            json=body,
            headers={"X-Forwarded-For": f"10.0.0.{i}", "X-Real-IP": f"10.1.0.{i}"},
        ).status_code
        for i in range(11)
    ]
    assert codes[:10] == [200] * 10
    assert codes[10] == 429


def test_malformed_bodies_also_use_rate_limit_slots(monkeypatch):
    client = _ask_client(monkeypatch)
    _stub_agent(monkeypatch, status="refused")
    for _ in range(10):
        res = client.post("/ask", content=b"not json", headers={"content-type": "application/json"})
        assert res.status_code == 422
    # The 11th is refused by the limiter, even with a perfectly good body.
    assert client.post("/ask", json={"question": "What is FastAPI?"}).status_code == 429


def test_rate_limiter_memory_bounded():
    clock = FakeClock()
    limiter = main.RateLimiter(clock=clock)
    for i in range(20_000):
        allowed, _ = limiter.check(f"ip-{i}")
        assert allowed
        assert len(limiter) <= main.RATE_LIMIT_MAX_KEYS
        clock.now += 0.001  # all keys stay recent: only the hard cap can bound memory
    assert len(limiter) == main.RATE_LIMIT_MAX_KEYS

    # Expired keys are swept out once the dict is over the sweep threshold.
    small = main.RateLimiter(clock=clock, sweep_threshold=5)
    for i in range(50):
        small.check(f"old-{i}")
    clock.now += 61
    for i in range(10):
        small.check(f"new-{i}")
    assert len(small) <= 10
    assert not any(k.startswith("old-") for k in small._hits)


def test_ask_never_returns_stack_trace(monkeypatch):
    client = _ask_client(monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("secret internal")

    monkeypatch.setattr(main, "run_agent_with_trace", boom)
    res = client.post("/ask", json={"question": "What is FastAPI?"})
    assert res.status_code == 500
    assert res.json() == {"detail": "Internal error."}
    assert "Traceback" not in res.text
    assert "secret internal" not in res.text


def test_ask_response_and_log_have_no_keys_or_connection_strings(monkeypatch, tmp_path):
    fake_keys = {
        "gemini_api_key": "FAKE-GEMINI-KEY-abc123",
        "anthropic_api_key": "FAKE-ANTHROPIC-KEY-xyz789",
    }
    client = _ask_client(monkeypatch, **fake_keys)
    _stub_agent(monkeypatch, status="refused")
    res = client.post("/ask", json={"question": "What is FastAPI?"})
    assert res.status_code == 200

    log_text = (tmp_path / "logs" / "runs.jsonl").read_text(encoding="utf-8")
    assert log_text.strip()
    for text in (res.text, log_text):
        assert "postgresql://" not in text
        assert "owner_password_123" not in text
        assert "reader_password_123" not in text
        for value in fake_keys.values():
            assert value not in text


def test_oversized_body_to_ask_is_413(monkeypatch):
    client = _ask_client(monkeypatch)
    res = client.post("/ask", content=b"x" * (main.MAX_BODY_BYTES + 1))
    assert res.status_code == 413


def test_ask_failed_status_is_http_200(monkeypatch, tmp_path):
    client = _ask_client(monkeypatch)
    _stub_agent(monkeypatch, status="failed_provider_error")
    res = client.post("/ask", json={"question": "What is FastAPI?"})
    assert res.status_code == 200
    assert res.json()["status"] == "failed_provider_error"
    assert len(_log_lines(tmp_path)) == 1


def test_ask_returns_the_error_reason(monkeypatch, tmp_path):
    client = _ask_client(monkeypatch)
    reason = "Gemini API error (HTTP 400 INVALID_ARGUMENT): bad."
    _stub_agent(monkeypatch, status="failed_provider_error", error=reason)
    res = client.post("/ask", json={"question": "What is FastAPI?"})
    assert res.status_code == 200
    assert res.json()["error"] == reason
    assert _log_lines(tmp_path)[0]["result"]["error"] == reason
