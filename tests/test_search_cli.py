"""Tests for search input checks and output formatting. No database needed."""

import psycopg
import pytest
from pydantic import ValidationError

from app import retrieval
from app import search as search_cli
from app.embeddings import EmbeddingError
from app.retrieval import RetrievedChunk, search


class _FailEmbedder:
    name = "fail"
    model = "fail"

    def embed_documents(self, texts):
        raise AssertionError("embedder must not be called")

    def embed_query(self, text):
        raise AssertionError("embedder must not be called")


@pytest.mark.parametrize(
    ("query", "chunk_set", "top_k"),
    [
        ("   ", "w600", 5),
        ("", "w600", 5),
        ("x" * 1001, "w600", 5),
        ("ok", "W600", 5),
        ("ok", "w600; DROP TABLE chunks", 5),
        ("ok", "", 5),
        ("ok", "a" * 41, 5),
        ("ok", "w600", 0),
        ("ok", "w600", 21),
    ],
)
def test_bad_input_rejected_before_any_embedding_or_db(monkeypatch, query, chunk_set, top_k):
    def no_connect(*args, **kwargs):
        raise AssertionError("database must not be opened")

    monkeypatch.setattr(retrieval, "connect", no_connect)
    with pytest.raises(ValidationError):
        search(query, chunk_set, top_k, embedder=_FailEmbedder())


def test_preview_strips_control_chars_and_collapses_space():
    out = search_cli.make_preview("Hello\x1b[31m  red\n\n\tworld\x00!")
    assert "\x1b" not in out
    assert "\x00" not in out
    assert "\n" not in out
    assert out == "Hello[31m red world!"


def test_preview_is_truncated():
    out = search_cli.make_preview("word " * 100)
    assert len(out) <= 150
    assert out.endswith("...")


def test_format_result_shows_rank_slug_heading_score():
    chunk = RetrievedChunk(
        chunk_id=1, doc_slug="tutorial-query", heading=None, content="a\nb", score=0.12345
    )
    out = search_cli.format_result(2, chunk)
    assert out.startswith("2. tutorial-query | (no heading) | score 0.123")
    assert out.endswith("a b")


def test_cli_error_is_one_line_without_traceback(monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise ValueError("first line\nsecond line secret")

    monkeypatch.setattr(search_cli, "search", boom)
    assert search_cli.main(["q"]) == 1
    err = capsys.readouterr().err
    assert err == "Error: ValueError: first line\n"


def test_format_error_validation_error_prints_class_name_only():
    with pytest.raises(ValidationError) as info:
        search("   ", "w600", 5, embedder=_FailEmbedder())
    out = search_cli.format_error(info.value)
    assert out == "Error: ValidationError"


def test_cli_embedder_mismatch_prints_full_message_on_one_line(monkeypatch, capsys):
    message = (
        "Chunk set w600 was built with hash-768 but the current embedder is "
        "gemini-embedding-001-768. Re-run ingest."
    )

    def boom(*args, **kwargs):
        raise retrieval.EmbedderMismatchError(message)

    monkeypatch.setattr(search_cli, "search", boom)
    assert search_cli.main(["q"]) == 1
    captured = capsys.readouterr()
    assert captured.err == f"Error: {message}\n"
    assert captured.out == ""


def test_cli_database_error_prints_class_name_only(monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise psycopg.OperationalError('connection to server at "10.1.2.3" failed, user "bob"')

    monkeypatch.setattr(search_cli, "search", boom)
    assert search_cli.main(["q"]) == 1
    err = capsys.readouterr().err
    assert err == "Error: OperationalError\n"


def test_cli_embedding_error_prints_full_message(monkeypatch, capsys):
    message = (
        "Gemini rate limit (HTTP 429): gave up after 3 retries. "
        "Try again later or lower EMBED_BATCH_SIZE."
    )

    def boom(*args, **kwargs):
        raise EmbeddingError(message)

    monkeypatch.setattr(search_cli, "search", boom)
    assert search_cli.main(["q"]) == 1
    captured = capsys.readouterr()
    assert captured.err == f"Error: {message}\n"
    assert captured.out == ""
