"""Tests for marking a saved report again. No model, no database."""

import json

import pytest

from app.agent import AgentTrace
from evals import rescore as rescore_module
from evals.compare import main as compare_main
from evals.rescore import RescoreError, rescore
from tests.test_run_eval import files, run  # noqa: F401  (files is a fixture)
from tests.test_scoring import make_q, make_result

HEADER = "Re-scored with scoring version 2. Original scores in summary.md."


def questions():
    return [
        make_q("lookup", id="L01", expected_facts=[["normal def"]]),
        make_q("unanswerable", id="U01"),
    ]


def agent(question, settings, chunk_set):
    return make_result(answer="Use a normal `def` function."), AgentTrace({1: "passage text"})


def old_report(tmp_path, files, **kw):  # noqa: F811
    """A report as version 1 scoring left it: L01 failed because of the backticks."""
    folder = run(tmp_path, files, agent_fn=agent, qs=questions(), **kw)
    rows = read_rows(folder)
    for row in rows:
        if row["id"] == "L01":
            row.update(passed=False, failed_checks=["facts_present"])
            row["checks"]["facts_present"] = False
    (folder / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    summary = read_json(folder / "summary.json")
    del summary["scoring_version"]
    summary["overall"] = {"passed": 0, "total": len(rows), "pass_rate": 0.0}
    summary["by_type"]["lookup"] = {"passed": 0, "total": len(rows) // 2, "pass_rate": 0.0}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return folder


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(folder):
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def snapshot(folder):
    """Every original file and its bytes."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file() and "rescored" not in path.relative_to(folder).as_posix()
    }


def test_rescore_writes_the_new_files_and_leaves_the_originals_alone(tmp_path, files):  # noqa: F811
    folder = old_report(tmp_path, files)
    before = snapshot(folder)
    changed = rescore(folder, questions(), files[1])
    assert snapshot(folder) == before
    assert changed == ["L01 (run 1): fail to pass"]

    md = (folder / "summary_rescored.md").read_text(encoding="utf-8")
    assert md.startswith(HEADER + "\n")
    assert "| Overall | 1/2 (50%) |" in md
    assert "- Scoring version: 2" in md
    assert "## Changed by re-scoring\n\n- L01 (run 1): fail to pass\n" in md

    summary = read_json(folder / "summary_rescored.json")
    assert summary["rescored"] is True and summary["scoring_version"] == 2
    assert summary["overall"]["passed"] == 1
    assert [(a["id"], a["repeat"], a["passed"]) for a in summary["attempts"]] == [
        ("L01", 1, True),
        ("U01", 1, False),
    ]
    notes = sorted(p.name for p in (folder / "failures_rescored").iterdir())
    assert notes == ["U01_r1.json"]
    note = read_json(folder / "failures_rescored" / "U01_r1.json")
    assert note["failed_checks"] == ["refusal_correct"]
    # The passage preview is carried over from the original note.
    assert note["retrieved"][0]["doc_slug"] == "tutorial_cors"
    original = read_json(folder / "failures" / "U01_r1.json")
    assert note["retrieved"] == original["retrieved"]


def test_rescore_twice_gives_the_same_files(tmp_path, files):  # noqa: F811
    folder = old_report(tmp_path, files)
    rescore(folder, questions(), files[1])
    stale = folder / "failures_rescored" / "L01_r1.json"
    stale.write_text("{}", encoding="utf-8")
    first = (folder / "summary_rescored.json").read_bytes()
    rescore(folder, questions(), files[1])
    assert (folder / "summary_rescored.json").read_bytes() == first
    assert not stale.exists()


@pytest.mark.parametrize("where", ["failures", "failures_rescored"])
def test_a_confirmed_cause_is_kept(tmp_path, files, where):  # noqa: F811
    folder = old_report(tmp_path, files)
    if where == "failures_rescored":
        rescore(folder, questions(), files[1])
    path = folder / where / "U01_r1.json"
    note = read_json(path)
    note["cause_confirmed"] = "model_error"
    path.write_text(json.dumps(note), encoding="utf-8")
    rescore(folder, questions(), files[1])
    kept = read_json(folder / "failures_rescored" / "U01_r1.json")
    assert kept["cause_confirmed"] == "model_error"


def test_rescore_reads_a_report_from_before_repeat(tmp_path, files):  # noqa: F811
    folder = old_report(tmp_path, files)
    rows = read_rows(folder)
    for row in rows:
        del row["repeat"]
    (folder / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (folder / "failures" / "U01_r1.json").rename(folder / "failures" / "U01.json")
    note = read_json(folder / "failures" / "U01.json")
    del note["repeat"]
    (folder / "failures" / "U01.json").write_text(json.dumps(note), encoding="utf-8")
    rescore(folder, questions(), files[1])
    new = read_json(folder / "failures_rescored" / "U01_r1.json")
    assert new["retrieved"] == note["retrieved"]


def test_a_crashed_attempt_stays_a_failure(tmp_path, files):  # noqa: F811
    def crash(question, settings, chunk_set):
        raise RuntimeError("boom")

    folder = run(tmp_path, files, agent_fn=crash, qs=questions())
    assert rescore(folder, questions(), files[1]) == []
    summary = read_json(folder / "summary_rescored.json")
    assert summary["overall"]["passed"] == 0
    note = read_json(folder / "failures_rescored" / "L01_r1.json")
    assert note["cause_suggested"] == "harness_error"


def test_rescore_refuses_a_changed_questions_file(tmp_path, files):  # noqa: F811
    folder = old_report(tmp_path, files)
    files[1].write_text("questions: []\n# edited\n", encoding="utf-8")
    with pytest.raises(RescoreError, match="questions.yaml differs"):
        rescore(folder, questions(), files[1])
    assert not (folder / "summary_rescored.json").exists()


def test_command_line_rescores_a_folder(tmp_path, files, monkeypatch, capsys):  # noqa: F811
    folder = old_report(tmp_path, files)
    monkeypatch.setattr(rescore_module, "load_questions", lambda path: questions())
    assert rescore_module.main([str(folder), "--questions", str(files[1])]) == 0
    assert "L01 (run 1): fail to pass" in capsys.readouterr().out
    assert rescore_module.main([str(tmp_path / "nope"), "--questions", str(files[1])]) == 1
    assert "Cannot read" in capsys.readouterr().err


def test_compare_uses_the_rescored_summary_and_says_so(tmp_path, files, capsys):  # noqa: F811
    run_a = old_report(tmp_path / "a", files)
    run_b = run(tmp_path / "b", files, agent_fn=agent, qs=questions())

    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    assert "rescored summary" not in out
    assert "different scoring versions (A: 1, B: 2)" in out
    assert "| overall | 0/2 (0%) | 1/2 (50%) | +50 pts |" in out
    assert "Fail to pass (B is better): L01" in out

    rescore(run_a, questions(), files[1])
    assert compare_main([str(run_a), str(run_b)]) == 0
    out = capsys.readouterr().out
    assert "A uses the rescored summary (summary_rescored.json, scoring version 2)." in out
    assert "B uses" not in out
    assert "different scoring versions" not in out
    assert "| overall | 1/2 (50%) | 1/2 (50%) | +0 pts |" in out
    assert "| lookup excluding provider errors | 1/1 (100%), 0 excluded |" in out
    # The per question lines use the new marks too.
    assert "Fail to pass (B is better): none" in out


def test_compare_refuses_a_rescored_summary_that_does_not_match(tmp_path, files, capsys):  # noqa: F811
    run_a = old_report(tmp_path / "a", files)
    rescore(run_a, questions(), files[1])
    summary = read_json(run_a / "summary_rescored.json")
    summary["attempts"].pop()
    (run_a / "summary_rescored.json").write_text(json.dumps(summary), encoding="utf-8")
    assert compare_main([str(run_a), str(run_a)]) == 1
    assert "evals.rescore again" in capsys.readouterr().err
