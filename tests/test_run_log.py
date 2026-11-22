"""Tests for the run log. They use a temp folder, no database and no keys."""

import json
import logging
import threading

from app.config import get_settings
from app.run_log import write_run_log
from app.schemas import AgentResult, RetrievedRef

ALLOWED_KEYS = {"logged_at", "question", "result", "chunk_previews"}


def make_result(chunk_ids=(1,)):
    return AgentResult(
        status="refused",
        steps=1,
        tool_calls=[],
        retrieved=[RetrievedRef(chunk_id=i, doc_slug="tutorial_cors") for i in chunk_ids],
        input_tokens=1,
        output_tokens=1,
        latency_ms=1.0,
        provider="mock",
        model="mock",
        chunk_set="test",
        prompt_version="v1",
    )


def read_lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_creates_parent_folder_and_file(tmp_path):
    path = tmp_path / "deep" / "logs" / "runs.jsonl"
    assert write_run_log(make_result(), "q", {1: "text"}, path) is None
    assert path.is_file()


def test_each_call_appends_one_line_with_exact_keys(tmp_path):
    path = tmp_path / "runs.jsonl"
    for n in range(3):
        write_run_log(make_result(), f"q{n}", {1: "text"}, path)
        lines = read_lines(path)
        assert len(lines) == n + 1
        assert set(json.loads(lines[-1])) == ALLOWED_KEYS
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_preview_is_short_and_one_line(tmp_path):
    path = tmp_path / "runs.jsonl"
    text = ("line one\n\nline two\r\n" + "y" * 100 + "\n") * 20
    assert len(text) > 1000
    write_run_log(make_result(), "q", {1: text}, path)
    preview = json.loads(read_lines(path)[0])["chunk_previews"]["1"]
    assert len(preview) <= 200
    assert "\n" not in preview and "\r" not in preview
    assert preview.startswith("line one line two")


def test_previews_only_for_retrieved_ids(tmp_path):
    path = tmp_path / "runs.jsonl"
    write_run_log(make_result((1, 2)), "q", {1: "a", 3: "not retrieved"}, path)
    previews = json.loads(read_lines(path)[0])["chunk_previews"]
    assert previews == {"1": "a"}


def test_secrets_in_environment_never_reach_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-fake-secret-123")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-456")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw-secret@host/db")
    monkeypatch.setenv("READER_DATABASE_URL", "postgresql://user:pw-secret@host/db")
    get_settings.cache_clear()
    try:
        get_settings()  # settings are loaded, as in a real server
        path = tmp_path / "runs.jsonl"
        write_run_log(make_result(), "How do I enable CORS?", {1: "text"}, path)
    finally:
        get_settings.cache_clear()
    content = path.read_text(encoding="utf-8")
    for secret in ("sk-fake-secret-123", "sk-ant-fake-456", "pw-secret", "postgresql://"):
        assert secret not in content


def test_unwritable_path_is_swallowed_and_warned_without_content(tmp_path, caplog):
    blocker = tmp_path / "a_file"
    blocker.write_text("x", encoding="utf-8")
    path = blocker / "runs.jsonl"  # parent is a file, so it cannot be created
    with caplog.at_level(logging.WARNING, logger="app.run_log"):
        assert write_run_log(make_result(), "secret question text", {1: "t"}, path) is None
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "secret question text" not in caplog.text
    assert "a_file" not in caplog.text


def test_unencodable_text_is_swallowed(tmp_path, caplog):
    path = tmp_path / "runs.jsonl"
    # A lone surrogate cannot be encoded as utf-8, so the write fails with a ValueError.
    with caplog.at_level(logging.WARNING, logger="app.run_log"):
        assert write_run_log(make_result(), "bad \ud800 text", {1: "t"}, path) is None
    assert "bad" not in caplog.text


def test_concurrent_writes_give_valid_lines(tmp_path):
    path = tmp_path / "runs.jsonl"
    threads = [
        threading.Thread(target=write_run_log, args=(make_result(), f"q{i}", {1: "x" * 500}, path))
        for i in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = read_lines(path)
    assert len(lines) == 20
    questions = {json.loads(line)["question"] for line in lines}
    assert questions == {f"q{i}" for i in range(20)}


def test_unicode_question_round_trips_and_result_validates(tmp_path):
    path = tmp_path / "runs.jsonl"
    question = "Wie funktioniert CORS? 你好 éè \U0001f600"
    result = make_result()
    write_run_log(result, question, {1: "text"}, path)
    record = json.loads(read_lines(path)[0])
    assert record["question"] == question
    assert question in path.read_text(encoding="utf-8")  # stored as text, not escaped
    assert AgentResult.model_validate(record["result"]) == result


def test_error_reason_is_stored_in_the_log(tmp_path):
    path = tmp_path / "runs.jsonl"
    result = make_result().model_copy(
        update={
            "status": "failed_provider_error",
            "error": "Gemini API error (HTTP 400 INVALID_ARGUMENT): bad.",
        }
    )
    write_run_log(result, "q", {}, path)
    stored = json.loads(read_lines(path)[0])["result"]
    assert stored["error"] == "Gemini API error (HTTP 400 INVALID_ARGUMENT): bad."


def test_error_is_null_when_there_was_none(tmp_path):
    path = tmp_path / "runs.jsonl"
    write_run_log(make_result(), "q", {}, path)
    assert json.loads(read_lines(path)[0])["result"]["error"] is None


def test_thinking_tokens_are_stored_in_the_log(tmp_path):
    path = tmp_path / "runs.jsonl"
    result = make_result().model_copy(update={"thinking_tokens": 800})
    write_run_log(result, "q", {}, path)
    assert json.loads(read_lines(path)[0])["result"]["thinking_tokens"] == 800


def test_thinking_tokens_default_to_zero_in_the_log(tmp_path):
    path = tmp_path / "runs.jsonl"
    write_run_log(make_result(), "q", {}, path)
    assert json.loads(read_lines(path)[0])["result"]["thinking_tokens"] == 0
