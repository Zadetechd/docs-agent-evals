from fastapi.testclient import TestClient

from app import main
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
