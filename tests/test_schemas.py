"""Tests for the data shapes. No database, no keys."""

from types import SimpleNamespace
from uuid import UUID

import pytest
from pydantic import ValidationError

from app import schemas
from app.schemas import (
    AgentResult,
    AskRequest,
    Citation,
    FinalAnswer,
    RetrievedRef,
    ToolCallRecord,
)


@pytest.fixture(autouse=True)
def _limit(monkeypatch):
    monkeypatch.setattr(schemas, "get_settings", lambda: SimpleNamespace(max_question_chars=50))


def cite(n=1):
    return {"doc_slug": "tutorial-first-steps", "chunk_id": n}


def final(**over):
    data = {
        "answer": "Use a path operation.",
        "citations": [cite()],
        "refused": False,
        "confidence": "high",
    }
    data.update(over)
    return data


def result(**over):
    data = {
        "status": "answered",
        "final": final(),
        "steps": 2,
        "tool_calls": [{"name": "search_docs", "args": {"q": "x"}, "ok": True, "duration_ms": 1.5}],
        "retrieved": [{"chunk_id": 1, "doc_slug": "a", "heading": None, "score": None}],
        "input_tokens": 10,
        "output_tokens": 5,
        "latency_ms": 12.0,
        "est_cost_usd": None,
        "provider": "mock",
        "model": "mock",
        "chunk_set": "default",
        "prompt_version": "v1",
    }
    data.update(over)
    return data


def test_question_is_stripped():
    assert AskRequest(question="  hello  ").question == "hello"


@pytest.mark.parametrize("q", ["", "   \n\t "])
def test_empty_question_rejected(q):
    with pytest.raises(ValidationError):
        AskRequest(question=q)


def test_question_longer_than_settings_rejected():
    assert AskRequest(question="a" * 50).question == "a" * 50
    with pytest.raises(ValidationError):
        AskRequest(question="a" * 51)


def test_question_above_ceiling_rejected(monkeypatch):
    monkeypatch.setattr(schemas, "get_settings", lambda: SimpleNamespace(max_question_chars=10**6))
    with pytest.raises(ValidationError):
        AskRequest(question="a" * (schemas.MAX_QUESTION_CHARS_CEILING + 1))


@pytest.mark.parametrize(
    "model,data",
    [
        (AskRequest, {"question": "hi"}),
        (Citation, cite()),
        (FinalAnswer, final()),
        (
            ToolCallRecord,
            {"name": "t", "args": {}, "ok": True, "duration_ms": 0},
        ),
        (RetrievedRef, {"chunk_id": 1, "doc_slug": "a"}),
        (AgentResult, result()),
    ],
)
def test_extra_field_rejected_on_every_model(model, data):
    model(**data)
    with pytest.raises(ValidationError):
        model(**data, surprise=1)


@pytest.mark.parametrize("name", ["Bad;Set", "a" * 41, ""])
def test_bad_chunk_set_rejected(name):
    with pytest.raises(ValidationError):
        AskRequest(question="hi", chunk_set=name)


def test_chunk_set_none_and_valid_accepted():
    assert AskRequest(question="hi").chunk_set is None
    assert AskRequest(question="hi", chunk_set="small-v1").chunk_set == "small-v1"


def test_answered_with_zero_citations_rejected():
    with pytest.raises(ValidationError):
        FinalAnswer(**final(citations=[]))


def test_refused_with_zero_citations_ok():
    assert FinalAnswer(**final(citations=[], refused=True)).refused is True


def test_refused_with_citations_ok():
    assert FinalAnswer(**final(refused=True)).refused is True


def test_six_citations_rejected():
    FinalAnswer(**final(citations=[cite(i) for i in range(1, 6)]))
    with pytest.raises(ValidationError):
        FinalAnswer(**final(citations=[cite(i) for i in range(1, 7)]))


def test_answer_length_limits():
    FinalAnswer(**final(answer="a" * 2000))
    with pytest.raises(ValidationError):
        FinalAnswer(**final(answer="a" * 2001))
    with pytest.raises(ValidationError):
        FinalAnswer(**final(answer=""))


def test_bad_confidence_rejected():
    with pytest.raises(ValidationError):
        FinalAnswer(**final(confidence="certain"))


@pytest.mark.parametrize(
    "data",
    [
        {"doc_slug": "ok", "chunk_id": 0},
        {"doc_slug": "Bad Slug", "chunk_id": 1},
        {"doc_slug": "", "chunk_id": 1},
        {"doc_slug": "a" * 121, "chunk_id": 1},
    ],
)
def test_bad_citation_rejected(data):
    with pytest.raises(ValidationError):
        Citation(**data)


def test_run_id_default_is_unique_uuid4():
    a = AgentResult(**result())
    b = AgentResult(**result())
    assert UUID(a.run_id).version == 4
    assert str(UUID(a.run_id)) == a.run_id
    assert a.run_id != b.run_id


def test_agent_result_round_trips():
    original = AgentResult(**result())
    again = AgentResult.model_validate_json(original.model_dump_json())
    assert again == original


def test_est_cost_none_allowed_and_number_allowed():
    assert AgentResult(**result(est_cost_usd=None)).est_cost_usd is None
    assert AgentResult(**result(est_cost_usd=0.01)).est_cost_usd == 0.01


def test_bad_status_rejected():
    with pytest.raises(ValidationError):
        AgentResult(**result(status="done"))
