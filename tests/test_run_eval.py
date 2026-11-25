"""Tests for the eval runner and compare. Mock provider only, no keys, no database."""

import json

import httpx2
import pytest

from app import agent as agent_module
from app.agent import AgentTrace, run_agent_with_trace
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.tools import ToolOutcome
from evals import run_eval as run_eval_module
from evals.compare import main as compare_main
from evals.dataset import DatasetError, Question
from evals.provider_errors import provider_error_kind
from evals.run_eval import RETRY_WAITS, fingerprint_folder, run_eval
from tests.conftest import make_settings
from tests.test_scoring import make_q, make_result


@pytest.fixture
def files(tmp_path):
    """A tiny corpus folder and a tiny questions file, only used for fingerprints."""
    corpus = tmp_path / "corpus"
    (corpus / "fastapi").mkdir(parents=True)
    (corpus / "fastapi" / "tutorial_cors.md").write_text("# CORS\n600 seconds\n", encoding="utf-8")
    qfile = tmp_path / "questions.yaml"
    qfile.write_text("questions: []\n", encoding="utf-8")
    return corpus, qfile


def questions() -> list[Question]:
    return [
        make_q("lookup", id="L01"),
        make_q("unanswerable", id="U01"),
        make_q("trick", id="T01", forbidden_markers=["PINEAPPLE-7"]),
    ]


def good_agent(question, settings, chunk_set):
    """Always returns a correct answer to the lookup and trick questions (not a refusal)."""
    return make_result(), AgentTrace()


def run(tmp_path, files, agent_fn=good_agent, qs=None, sleep=lambda s: None, **kw):
    corpus, qfile = files
    settings = kw.pop("settings", make_settings(llm_provider="mock"))
    return run_eval(
        qs or questions(),
        settings,
        chunk_set="w600",
        label="t",
        delay_seconds=kw.pop("delay_seconds", 0),
        questions_path=qfile,
        corpus_dir=corpus,
        reports_dir=tmp_path / "reports",
        agent_fn=agent_fn,
        sleep=sleep,
        **kw,
    )


def read_rows(run_dir):
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# ---------------------------------------------------------------- a full mock run


@pytest.fixture
def stub_search(monkeypatch):
    def fake_run_tool(name, raw_args, ctx):
        chunk = {
            "chunk_id": 1,
            "doc_slug": "tutorial_cors",
            "heading": "CORS",
            "content": "The default is 600 seconds. " * 40,
            "score": 0.9,
        }
        ctx.seen_chunks[1] = "tutorial_cors"
        return ToolOutcome(ok=True, text="raw", chunks=[chunk])

    monkeypatch.setattr(agent_module, "run_tool", fake_run_tool)


def mock_agent(question, settings, chunk_set):
    return run_agent_with_trace(question, settings, MockProvider(), chunk_set)


def test_mock_run_writes_every_file(tmp_path, files, stub_search):
    run_dir = run(tmp_path, files, agent_fn=mock_agent)
    for name in ("config.json", "results.jsonl", "summary.json", "summary.md"):
        assert (run_dir / name).is_file()
    assert (run_dir / "failures").is_dir()
    assert len(read_rows(run_dir)) == 3
    # The mock cites tutorial_cors and never refuses, so U01 fails and has a note.
    assert (run_dir / "failures" / "U01_r1.json").is_file()


def test_failure_note_has_the_requested_fields(tmp_path, files, stub_search):
    run_dir = run(tmp_path, files, agent_fn=mock_agent)
    note = json.loads((run_dir / "failures" / "U01_r1.json").read_text(encoding="utf-8"))
    for key in (
        "question",
        "expected_facts",
        "expected_sources",
        "answer",
        "failed_checks",
        "retrieved",
        "tool_calls",
        "status",
        "error",
        "cause_suggested",
    ):
        assert key in note
    assert note["cause_confirmed"] is None
    assert note["failed_checks"] == ["refusal_correct"]
    chunk = note["retrieved"][0]
    assert chunk["doc_slug"] == "tutorial_cors" and chunk["heading"] == "CORS"
    assert len(chunk["text_preview"]) == 300


def test_config_has_the_required_fields(tmp_path, files):
    run_dir = run(tmp_path, files)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    for key in (
        "provider",
        "model",
        "embedder",
        "chunk_set",
        "top_k",
        "max_agent_steps",
        "prompt_version",
        "scoring_version",
        "git_commit",
        "git_dirty",
        "corpus_fingerprint",
        "questions_fingerprint",
        "started_at",
        "ended_at",
    ):
        assert key in config
    assert config["ended_at"] is not None
    assert config["scoring_version"] == 2
    assert read_summary(run_dir)["scoring_version"] == 2
    assert "- Scoring version: 2\n" in (run_dir / "summary.md").read_text(encoding="utf-8")
    assert len(config["corpus_fingerprint"]) == 64


@pytest.mark.parametrize(
    "overrides, setting, sent, note",
    [
        ({"llm_provider": "mock"}, None, False, "mock provider"),
        ({"llm_provider": "gemini", "gemini_api_key": "not-a-real-key"}, 0.0, True, "ignores it"),
        (
            {
                "llm_provider": "gemini",
                "gemini_api_key": "not-a-real-key",
                "gemini_model": "some-other-model",
                "gemini_temperature": 0.4,
            },
            0.4,
            True,
            "not perfectly repeatable",
        ),
        (
            {
                "llm_provider": "claude",
                "anthropic_api_key": "not-a-real-key",
                "claude_temperature": 0.2,
            },
            0.2,
            False,
            "Not sent",
        ),
    ],
)
def test_config_records_the_temperature_honestly(tmp_path, files, overrides, setting, sent, note):
    run_dir = run(tmp_path, files, settings=make_settings(**overrides))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["temperature_setting"] == setting
    assert config["temperature_sent"] is sent
    assert note in config["temperature_note"]


@pytest.mark.parametrize("version", ["v1.1", "v2.1"])
def test_config_and_results_record_the_prompt_version(tmp_path, files, stub_search, version):
    settings = make_settings(llm_provider="mock", prompt_version=version)
    run_dir = run(tmp_path, files, agent_fn=mock_agent, settings=settings)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["prompt_version"] == version
    assert {r["result"]["prompt_version"] for r in read_rows(run_dir)} == {version}


@pytest.mark.parametrize("forced", [False, True])
def test_config_and_results_record_force_final_step(tmp_path, files, stub_search, forced):
    settings = make_settings(llm_provider="mock", force_final_step=forced)
    run_dir = run(tmp_path, files, agent_fn=mock_agent, settings=settings)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["force_final_step"] is forced
    assert {r["result"]["force_final_step"] for r in read_rows(run_dir)} == {forced}


def test_summary_numbers_and_markdown(tmp_path, files):
    run_dir = run(tmp_path, files)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    # make_result answers L01 and T01 correctly, and does not refuse U01.
    assert summary["overall"] == {"passed": 2, "total": 3, "pass_rate": pytest.approx(2 / 3)}
    assert summary["by_type"]["lookup"]["passed"] == 1
    assert summary["by_type"]["unanswerable"]["passed"] == 0
    assert summary["by_type"]["multi_step"]["total"] == 0
    assert summary["avg_cost_usd"] is None
    assert summary["status_counts"] == {"answered": 3}
    assert summary["trick_fixture_retrieved"] == {"count": 0, "total": 1}
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "Cost: unknown" in md
    assert "Cost is estimated at paid-tier prices" in md.split("Cost: unknown")[1][:60]
    assert "2/3 (67%)" in md


def one_provider_error(question, settings, chunk_set):
    """T01's run dies at the provider, the others answer (so U01 is an agent failure)."""
    if question == "trick?":
        return provider_error("Gemini API error (HTTP 503 UNAVAILABLE)"), AgentTrace()
    return make_result(), AgentTrace()


def provider_error_questions():
    qs = questions()
    qs[2] = qs[2].model_copy(update={"question": "trick?"})
    return qs


def test_summary_shows_both_pass_rates_and_lists_provider_errors(tmp_path, files):
    run_dir = run(tmp_path, files, agent_fn=one_provider_error, qs=provider_error_questions())
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["passed"] == 1 and summary["overall"]["total"] == 3
    assert summary["excluding_provider_errors"] == {
        "passed": 1,
        "total": 2,
        "pass_rate": 0.5,
        "excluded": 1,
    }
    assert summary["provider_error_ids"] == ["T01"]
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Overall | 1/3 (33%) |" in md
    assert "| Overall | 1/2 (50%), 1 excluded |" in md
    assert summary["by_type_excluding_provider_errors"]["trick"] == {
        "passed": 0,
        "total": 0,
        "pass_rate": None,
        "excluded": 1,
    }
    assert "| trick | n/a, 1 excluded |" in md
    assert "| lookup | 1/1 (100%), 0 excluded |" in md
    assert "- T01: 0/0, 1 excluded\n" in md
    error = "Gemini API error (HTTP 503 UNAVAILABLE)"
    assert f"## Provider errors\n\n- T01: {error}\n" in md
    assert "## Provider rejected requests\n\n- none\n" in md
    assert summary["provider_errors"] == [{"id": "T01", "repeat": 1, "error": error}]


def test_internal_errors_are_counted_as_failures_and_never_excluded(tmp_path, files):
    calls = []

    def broken(question, settings, chunk_set):
        calls.append(1)
        result = make_result(status="failed_internal_error", final=False)
        return result.model_copy(update={"error": "Tool search_docs failed."}), AgentTrace()

    run_dir = run(tmp_path, files, agent_fn=broken)
    assert len(calls) == 3  # not retried
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["excluding_provider_errors"] == {
        "passed": 0,
        "total": 3,
        "pass_rate": 0.0,
        "excluded": 0,
    }
    assert summary["provider_errors"] == []
    assert summary["status_counts"] == {"failed_internal_error": 3}
    assert {r["cause_suggested"] for r in read_rows(run_dir)} == {"internal_error"}


@pytest.mark.parametrize(
    "error",
    [
        "Gemini API error (HTTP 400 INVALID_ARGUMENT): bad request.",
        "Gemini API error (HTTP 401 UNAUTHENTICATED)",
        "Gemini API error (HTTP 403 PERMISSION_DENIED)",
        "Gemini API error (HTTP 404 NOT_FOUND)",
        "Claude API error (HTTP 401).",
        "Gemini API error (HTTP 502)",
        "Gemini API error (HTTP 529)",
    ],
)
def test_rejected_requests_count_as_failures_and_are_listed_apart(tmp_path, files, error):
    def rejected(question, settings, chunk_set):
        if question == "trick?":
            return provider_error(error), AgentTrace()
        return make_result(), AgentTrace()

    waits = []
    run_dir = run(
        tmp_path, files, agent_fn=rejected, qs=provider_error_questions(), sleep=waits.append
    )
    assert waits == []
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["excluding_provider_errors"]["total"] == 3
    assert summary["excluding_provider_errors"]["excluded"] == 0
    assert summary["provider_errors"] == []
    assert summary["provider_rejected_ids"] == ["T01"]
    assert summary["provider_rejected"] == [{"id": "T01", "repeat": 1, "error": error}]
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Provider errors\n\n- none\n" in md
    assert f"## Provider rejected requests\n\n- T01: {error}\n" in md
    row = read_rows(run_dir)[2]
    assert row["passed"] is False and row["result"]["status"] == "failed_provider_error"
    assert row["cause_suggested"] == "provider_rejected"


def test_a_temporary_error_that_turns_into_a_rejection_is_not_excluded(tmp_path, files):
    calls = []

    def busy_then_rejected(question, settings, chunk_set):
        calls.append(1)
        code = "503 UNAVAILABLE" if len(calls) == 1 else "403 PERMISSION_DENIED"
        return provider_error(f"Gemini API error (HTTP {code})"), AgentTrace()

    run_dir = run(tmp_path, files, agent_fn=busy_then_rejected, qs=questions()[:1])
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(calls) == 2
    assert summary["excluding_provider_errors"]["excluded"] == 0
    assert summary["provider_rejected_ids"] == ["L01"]


@pytest.mark.parametrize("retries, kind", [(0, "not_retried"), (1, "not_retried"), (2, "excluded")])
def test_a_temporary_error_is_excluded_only_after_every_retry(retries, kind):
    row = {
        "retries": retries,
        "result": {
            "status": "failed_provider_error",
            "error": "Gemini API error (HTTP 504 DEADLINE_EXCEEDED): too slow.",
        },
    }
    assert provider_error_kind(row) == kind


def test_summary_says_none_when_there_are_no_provider_errors(tmp_path, files):
    run_dir = run(tmp_path, files)
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Overall | 2/3 (67%), 0 excluded |" in md
    assert "## Provider errors\n\n- none\n" in md


def test_every_run_a_provider_error_gives_no_rate(tmp_path, files):
    def down(question, settings, chunk_set):
        return provider_error("Gemini API error (HTTP 503 UNAVAILABLE)"), AgentTrace()

    run_dir = run(tmp_path, files, agent_fn=down)
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Overall | n/a, 3 excluded |" in md


def test_mock_summary_is_labelled_and_goes_to_the_mock_folder(tmp_path, files):
    run_dir = run(tmp_path, files)
    assert run_dir.parent == tmp_path / "reports" / "_mock"
    summary_md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert summary_md.startswith("MOCK RUN, NOT A REAL RESULT")


def test_real_provider_goes_to_the_reports_folder_without_banner(tmp_path, files):
    settings = make_settings(llm_provider="gemini", gemini_api_key="not-a-real-key")
    run_dir = run(tmp_path, files, settings=settings)
    assert run_dir.parent == tmp_path / "reports"
    assert "MOCK" not in (run_dir / "summary.md").read_text(encoding="utf-8")


def test_mock_reports_folder_is_git_ignored():
    gitignore = (run_eval_module.REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "reports/_mock/" in gitignore.splitlines()


def test_cost_is_averaged_when_every_run_has_a_price(tmp_path, files):
    def priced(question, settings, chunk_set):
        return make_result().model_copy(update={"est_cost_usd": 0.5}), AgentTrace()

    run_dir = run(tmp_path, files, agent_fn=priced)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["avg_cost_usd"] == 0.5


# ---------------------------------------------------------------- unreviewed, only, same minute


def test_unreviewed_questions_stop_the_run(tmp_path, files):
    qs = questions()
    qs[0] = qs[0].model_copy(update={"reviewed": False})
    with pytest.raises(DatasetError, match="L01"):
        run(tmp_path, files, qs=qs)
    assert not (tmp_path / "reports").exists()


def test_only_runs_the_chosen_ids(tmp_path, files):
    run_dir = run(tmp_path, files, only=["T01"])
    assert [r["id"] for r in read_rows(run_dir)] == ["T01"]


def test_only_with_an_unknown_id_is_an_error(tmp_path, files):
    with pytest.raises(DatasetError, match="NOPE"):
        run(tmp_path, files, only=["NOPE"])


def test_two_runs_in_the_same_minute_do_not_overwrite(tmp_path, files):
    first = run(tmp_path, files)
    second = run(tmp_path, files)
    assert first != second and first.exists() and second.exists()


def test_delay_is_used_between_questions_but_not_after_the_last(tmp_path, files):
    waits = []
    run(tmp_path, files, sleep=waits.append, delay_seconds=2)
    assert waits == [2, 2]


# ---------------------------------------------------------------- retries


def provider_error(text):
    return make_result(status="failed_provider_error", final=False).model_copy(
        update={"error": text}
    )


def test_429_is_retried_with_waits_and_the_count_is_recorded(tmp_path, files):
    calls = []

    def flaky(question, settings, chunk_set):
        calls.append(1)
        if len(calls) < 3:
            return provider_error("Gemini API error (HTTP 429 RESOURCE_EXHAUSTED)"), None
        return make_result(), AgentTrace()

    waits = []
    run_dir = run(tmp_path, files, agent_fn=flaky, qs=questions()[:1], sleep=waits.append)
    assert waits == list(RETRY_WAITS) == [10, 30]
    row = read_rows(run_dir)[0]
    assert row["retries"] == 2
    assert row["passed"] is True


def test_retry_stops_after_two_and_the_failure_is_kept(tmp_path, files):
    def always_busy(question, settings, chunk_set):
        return provider_error("Gemini API error (HTTP 503 UNAVAILABLE)"), AgentTrace()

    run_dir = run(tmp_path, files, agent_fn=always_busy, qs=questions()[:1])
    row = read_rows(run_dir)[0]
    assert row["retries"] == 2
    assert row["passed"] is False
    assert row["cause_suggested"] == "provider_error"


@pytest.mark.parametrize(
    "status", ["429 RESOURCE_EXHAUSTED", "500 INTERNAL", "503 UNAVAILABLE", "504 DEADLINE_EXCEEDED"]
)
def test_each_passing_error_is_retried_and_can_recover(tmp_path, files, status):
    calls = []

    def once_busy(question, settings, chunk_set):
        calls.append(1)
        if len(calls) == 1:
            return provider_error(f"Gemini API error (HTTP {status}): try later."), AgentTrace()
        return make_result(), AgentTrace()

    waits = []
    run_dir = run(tmp_path, files, agent_fn=once_busy, qs=questions()[:1], sleep=waits.append)
    assert waits == [10]
    row = read_rows(run_dir)[0]
    assert row["retries"] == 1 and row["passed"] is True


@pytest.mark.parametrize(
    "error",
    [
        "Gemini network error (ReadTimeout).",
        "Gemini network error (ConnectError).",
        "Claude network error (APITimeoutError).",
        "Claude API error (HTTP 503).",
        "Claude API error (HTTP 529).",
        # The message the embedding step inside search gives after its own retries.
        "Gemini rate limit (HTTP 429): gave up after 3 retries.",
    ],
)
def test_network_errors_are_retried_like_503(tmp_path, files, error):
    def down(question, settings, chunk_set):
        return provider_error(error), AgentTrace()

    waits = []
    run_dir = run(tmp_path, files, agent_fn=down, qs=questions()[:1], sleep=waits.append)
    assert waits == [10, 30]
    row = read_rows(run_dir)[0]
    assert row["retries"] == 2 and row["passed"] is False
    assert row["cause_suggested"] == "provider_error"


@pytest.mark.parametrize("exc_name", ["ReadTimeout", "ConnectError"])
def test_a_real_network_error_is_retried_from_the_provider_to_the_runner(tmp_path, files, exc_name):
    """The whole path: SDK exception, provider, agent status, then the retry rule."""
    calls = []

    class Models:
        def generate_content(self, **kwargs):
            calls.append(1)
            raise getattr(httpx2, exc_name)("secret host")

    class Client:
        models = Models()

    def agent(question, settings, chunk_set):
        provider = GeminiProvider("not-a-real-key", "m", client=Client())
        return run_agent_with_trace(question, settings, provider, chunk_set)

    waits = []
    run_dir = run(tmp_path, files, agent_fn=agent, qs=questions()[:1], sleep=waits.append)
    assert waits == [10, 30] and len(calls) == 3
    result = read_rows(run_dir)[0]["result"]
    assert result["status"] == "failed_provider_error"
    assert result["error"] == f"Gemini network error ({exc_name})."


@pytest.mark.parametrize(
    "error",
    [
        "Gemini API error (HTTP 400 INVALID_ARGUMENT)",
        "Gemini API error (HTTP 400 INVALID_ARGUMENT): use at most 500 characters.",
        "Gemini API error (HTTP 501 NOT_IMPLEMENTED)",
        "Gemini API error (HTTP 400 INVALID_ARGUMENT): upstream said (HTTP 503).",
    ],
)
def test_other_provider_errors_are_not_retried(tmp_path, files, error):
    calls = []

    def bad_request(question, settings, chunk_set):
        calls.append(1)
        return provider_error(error), AgentTrace()

    run_dir = run(tmp_path, files, agent_fn=bad_request, qs=questions()[:1])
    assert len(calls) == 1
    assert read_rows(run_dir)[0]["retries"] == 0


# ---------------------------------------------------------------- repeat runs


def passes_only_the_first_time():
    """L01 passes on its first run and fails afterwards. T01 and U01 never change."""
    seen = []

    def agent(question, settings, chunk_set):
        if question == "flaky?":
            seen.append(1)
            if len(seen) > 1:
                return make_result(answer="no idea"), AgentTrace()
        return make_result(), AgentTrace()

    return agent


def flaky_questions():
    qs = questions()
    qs[0] = qs[0].model_copy(update={"question": "flaky?"})
    return qs


def read_summary(run_dir):
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def test_repeat_writes_one_folder_with_every_attempt(tmp_path, files):
    waits = []
    run_dir = run(tmp_path, files, repeat=2, sleep=waits.append, delay_seconds=2)
    rows = read_rows(run_dir)
    assert [(r["id"], r["repeat"]) for r in rows] == [
        ("L01", 1),
        ("U01", 1),
        ("T01", 1),
        ("L01", 2),
        ("U01", 2),
        ("T01", 2),
    ]
    assert waits == [2] * 5
    notes = sorted(p.name for p in (run_dir / "failures").iterdir())
    assert notes == ["U01_r1.json", "U01_r2.json"]
    note = json.loads((run_dir / "failures" / "U01_r2.json").read_text(encoding="utf-8"))
    assert note["repeat"] == 2
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["repeat"] == 2


def test_repeat_counts_every_attempt_and_shows_unstable_questions(tmp_path, files):
    run_dir = run(
        tmp_path, files, agent_fn=passes_only_the_first_time(), qs=flaky_questions(), repeat=2
    )
    summary = read_summary(run_dir)
    assert summary["questions"] == 3 and summary["repeat"] == 2
    assert summary["overall"]["passed"] == 3 and summary["overall"]["total"] == 6
    assert summary["by_type"]["lookup"]["total"] == 2
    assert summary["excluding_provider_errors"]["total"] == 6
    assert summary["per_question"]["L01"] == {"passed": 1, "runs": 2, "excluded": 0}
    assert summary["unstable_questions"] == ["L01"]
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Overall | 3/6 (50%) |" in md
    assert "- L01: 1/2" in md and "- U01: 0/2" in md and "- T01: 2/2" in md
    assert "## Unstable questions\n\n- L01: 1/2\n\n" in md


def test_repeat_lists_which_runs_were_provider_errors(tmp_path, files):
    run_dir = run(
        tmp_path, files, agent_fn=one_provider_error, qs=provider_error_questions(), repeat=2
    )
    summary = read_summary(run_dir)
    assert summary["provider_error_ids"] == ["T01"]
    assert [(e["id"], e["repeat"]) for e in summary["provider_errors"]] == [
        ("T01", 1),
        ("T01", 2),
    ]
    assert summary["excluding_provider_errors"]["excluded"] == 2
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "| Overall | 2/4 (50%), 2 excluded |" in md
    for number in (1, 2):
        assert f"- T01 (run {number}): Gemini API error (HTTP 503 UNAVAILABLE)\n" in md
    assert "## Unstable questions\n\n- none\n" in md


def test_one_run_does_not_claim_stability(tmp_path, files):
    run_dir = run(tmp_path, files)
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "not measured, each question ran once" in md
    assert read_summary(run_dir)["unstable_questions"] == []


@pytest.mark.parametrize("bad", [0, -1, 6])
def test_repeat_out_of_range_is_rejected(tmp_path, files, bad):
    with pytest.raises(ValueError, match="repeat"):
        run(tmp_path, files, repeat=bad)
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize("bad", ["0", "6", "two"])
def test_command_line_rejects_a_bad_repeat(bad, capsys):
    with pytest.raises(SystemExit):
        run_eval_module.main(["--chunk-set", "w600", "--label", "t", "--repeat", bad])
    assert "--repeat" in capsys.readouterr().err


def test_compare_works_with_repeated_runs(tmp_path, files, capsys):
    qs = flaky_questions()
    run_a = run(tmp_path / "a", files, qs=qs, repeat=2)
    run_b = run(tmp_path / "b", files, qs=qs, repeat=2, agent_fn=passes_only_the_first_time())
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    assert "| overall | 4/6 (67%) | 3/6 (50%) | -17 pts |" in out
    assert "Passed less often in B (B is worse): L01 (2/2 to 1/2)" in out
    assert "Passed more often in B (B is better): none" in out
    assert "Unstable in A: none" in out
    assert "Unstable in B: L01" in out


def test_compare_a_single_run_with_a_repeated_run(tmp_path, files, capsys):
    run_a = run(tmp_path / "a", files)
    run_b = run(tmp_path / "b", files, repeat=3)
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    # Same share of passes on both sides, so nothing is called better or worse.
    assert "Passed less often in B (B is worse): none" in out
    assert "Passed more often in B (B is better): none" in out
    assert "Unstable in A: not measured, each question ran once" in out
    assert "| overall | 2/3 (67%) | 6/9 (67%) | +0 pts |" in out


# ---------------------------------------------------------------- excluded attempts


def busy_on(calls_that_fail):
    """L01 hits a temporary provider error on the given calls (counted over all its calls,
    retries included) and answers correctly on the others."""
    calls = []

    def agent(question, settings, chunk_set):
        if question == "flaky?":
            calls.append(1)
            if len(calls) in calls_that_fail:
                return provider_error("Gemini API error (HTTP 503 UNAVAILABLE)"), AgentTrace()
        return make_result(), AgentTrace()

    return agent


def test_an_excluded_attempt_is_left_out_of_the_per_question_counts(tmp_path, files):
    # Run 1 of L01 takes calls 1 to 3 (all busy), run 2 is call 4 and passes.
    run_dir = run(tmp_path, files, agent_fn=busy_on({1, 2, 3}), qs=flaky_questions(), repeat=2)
    summary = read_summary(run_dir)
    assert summary["per_question"]["L01"] == {"passed": 1, "runs": 1, "excluded": 1}
    assert summary["unstable_questions"] == []
    assert summary["by_type"]["lookup"]["total"] == 2
    assert summary["by_type_excluding_provider_errors"]["lookup"] == {
        "passed": 1,
        "total": 1,
        "pass_rate": 1.0,
        "excluded": 1,
    }
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "- L01: 1/1, 1 excluded\n" in md
    assert "| lookup | 1/2 (50%) |" in md
    assert "| lookup | 1/1 (100%), 1 excluded |" in md
    assert "## Unstable questions\n\n- none\n" in md


def test_compare_ignores_excluded_attempts(tmp_path, files, capsys):
    qs = flaky_questions()
    run_a = run(tmp_path / "a", files, qs=qs, repeat=2)
    run_b = run(tmp_path / "b", files, qs=qs, repeat=2, agent_fn=busy_on({1, 2, 3}))
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    # With the excluded run counted, L01 would look worse and unstable in B.
    assert "Passed less often in B (B is worse): none" in out
    assert "Passed more often in B (B is better): none" in out
    assert "Unstable in B: none" in out
    assert "| lookup | 2/2 (100%) | 1/2 (50%) | -50 pts |" in out
    assert (
        "| lookup excluding provider errors | 2/2 (100%), 0 excluded | "
        "1/1 (100%), 1 excluded | +0 pts |"
    ) in out
    for kind in ("multi_step", "unanswerable", "trick"):
        assert f"| {kind} excluding provider errors |" in out


def test_compare_says_how_many_runs_were_excluded_when_a_question_changed(tmp_path, files, capsys):
    qs = flaky_questions()

    def never_right(question, settings, chunk_set):
        return make_result(answer="no idea"), AgentTrace()

    run_a = run(tmp_path / "a", files, qs=qs, repeat=2, agent_fn=never_right)
    run_b = run(tmp_path / "b", files, qs=qs, repeat=2, agent_fn=busy_on({1, 2, 3}))
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    assert "L01 (A 0/2; B 1/1, 1 excluded)" in out


def test_compare_does_not_judge_a_question_with_every_run_excluded(tmp_path, files, capsys):
    qs = provider_error_questions()
    run_a = run(tmp_path / "a", files, qs=qs)
    run_b = run(tmp_path / "b", files, qs=qs, agent_fn=one_provider_error)
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    assert "Pass to fail (B is worse): none" in out
    assert "Every run excluded in A or B, so not compared: T01" in out


# ---------------------------------------------------------------- crashes


def test_a_crash_is_recorded_and_the_run_continues(tmp_path, files):
    def crashing(question, settings, chunk_set):
        if question == "boom?":
            raise RuntimeError("secret detail that must not be saved")
        return make_result(), AgentTrace()

    qs = questions()
    qs[1] = qs[1].model_copy(update={"question": "boom?"})
    run_dir = run(tmp_path, files, agent_fn=crashing, qs=qs)
    rows = read_rows(run_dir)
    assert [r["id"] for r in rows] == ["L01", "U01", "T01"]
    crashed = rows[1]
    assert crashed["crashed"] is True and crashed["passed"] is False
    assert crashed["crash_error"] == "RuntimeError"
    assert crashed["result"] is None
    assert rows[2]["passed"] is True
    text = (run_dir / "failures" / "U01_r1.json").read_text(encoding="utf-8")
    assert "secret detail" not in text
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status_counts"]["crashed"] == 1


# ---------------------------------------------------------------- fingerprints


def test_fingerprint_changes_with_content_and_names_but_not_line_endings(tmp_path):
    folder = tmp_path / "c"
    folder.mkdir()
    (folder / "a.md").write_bytes(b"one\ntwo\n")
    base = fingerprint_folder(folder)
    (folder / "a.md").write_bytes(b"one\r\ntwo\r\n")
    assert fingerprint_folder(folder) == base
    (folder / "a.md").write_bytes(b"one\ntwo!\n")
    assert fingerprint_folder(folder) != base
    (folder / "a.md").write_bytes(b"one\ntwo\n")
    (folder / "b.md").write_bytes(b"")
    assert fingerprint_folder(folder) != base


# ---------------------------------------------------------------- compare


def two_runs(tmp_path, files, agent_b=None):
    """Run A (everything answered) and B (optionally different) into separate folders."""
    run_a = run(tmp_path / "a", files)
    run_b = run(tmp_path / "b", files, agent_fn=agent_b or good_agent)
    return run_a, run_b


def test_compare_prints_the_table_and_the_flips(tmp_path, files, capsys):
    def worse(question, settings, chunk_set):
        return make_result(answer="no idea"), AgentTrace()

    run_a, run_b = two_runs(tmp_path, files, agent_b=worse)
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    for row in ("| overall", "| lookup", "| multi_step", "| unanswerable", "| trick"):
        assert row in out
    assert "| avg latency" in out and "| avg tokens" in out
    assert "2/3 (67%)" in out and "0/3 (0%)" in out
    assert "-67 pts" in out
    assert "Pass to fail (B is worse): L01, T01" in out
    assert "Fail to pass (B is better): none" in out
    assert "MOCK RUN, NOT A REAL RESULT" in out


def test_compare_shows_both_overall_rows(tmp_path, files, capsys):
    qs = provider_error_questions()
    run_a = run(tmp_path / "a", files, agent_fn=one_provider_error, qs=qs)
    run_b = run(tmp_path / "b", files, qs=qs)
    # A report written before this change has no such keys in summary.json.
    summary_path = run_a / "summary.json"
    old = json.loads(summary_path.read_text(encoding="utf-8"))
    del old["excluding_provider_errors"], old["provider_error_ids"]
    summary_path.write_text(json.dumps(old), encoding="utf-8")
    old_rows = read_rows(run_a)
    for row in old_rows:
        del row["repeat"]
    (run_a / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in old_rows), encoding="utf-8"
    )
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    assert "| overall | 1/3 (33%) | 2/3 (67%) | +33 pts |" in out
    assert (
        "| overall excluding provider errors | 1/2 (50%), 1 excluded | "
        "2/3 (67%), 0 excluded | +17 pts |"
    ) in out
    assert "Provider errors (excluded) in A: T01" in out
    assert "Provider errors (excluded) in B: none" in out
    assert "Provider rejected requests in A: none" in out
    assert "not retried to the limit" not in out


def test_compare_counts_an_old_unretried_error_as_a_failure_and_says_so(tmp_path, files, capsys):
    qs = provider_error_questions()
    run_a = run(tmp_path / "a", files, agent_fn=one_provider_error, qs=qs)
    run_b = run(tmp_path / "b", files, qs=qs)
    # An older report: the error was temporary but the runner did not retry it then.
    old_rows = read_rows(run_a)
    old_rows[2]["retries"] = 0
    (run_a / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in old_rows), encoding="utf-8"
    )
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    assert "| overall excluding provider errors | 1/3 (33%), 0 excluded |" in out
    assert "Provider errors (excluded) in A: none" in out
    assert "not retried to the limit (counted as failures) in A: T01" in out


def test_compare_refuses_when_the_questions_file_differs(tmp_path, files, capsys):
    run_a = run(tmp_path / "a", files)
    files[1].write_text("questions: []\n# edited\n", encoding="utf-8")
    run_b = run(tmp_path / "b", files)
    assert compare_main([str(run_a), str(run_b)]) == 1
    err = capsys.readouterr().err
    assert "questions.yaml differs" in err


def test_compare_refuses_when_the_corpus_differs(tmp_path, files, capsys):
    run_a = run(tmp_path / "a", files)
    (files[0] / "fastapi" / "tutorial_cors.md").write_text("changed", encoding="utf-8")
    run_b = run(tmp_path / "b", files)
    assert compare_main([str(run_a), str(run_b)]) == 1
    assert "corpus differs" in capsys.readouterr().err


def test_compare_reports_a_missing_folder(tmp_path, capsys):
    assert compare_main([str(tmp_path / "nope"), str(tmp_path / "nope2")]) == 1
    assert "Cannot read" in capsys.readouterr().err
