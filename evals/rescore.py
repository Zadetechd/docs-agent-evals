"""Mark the saved answers of a report again with the current scoring. No model is called.

    python -m evals.rescore reports/<folder>

It reads config.json, results.jsonl and the failure notes, and writes summary_rescored.md,
summary_rescored.json and failures_rescored/ next to them. The original files are only
read, so the scores of the real run stay as they were.

It refuses when questions.yaml differs from the one the run used: then a changed score
could come from a changed question, not from the scoring.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.agent import AgentTrace
from app.schemas import AgentResult
from evals.dataset import DEFAULT_QUESTIONS_PATH, DatasetError, Question, load_questions
from evals.run_eval import build_summary, failure_note, fingerprint_file, summary_markdown
from evals.scoring import SCORING_VERSION, Score, score, score_crash, suggest_cause

SUMMARY_JSON = "summary_rescored.json"
SUMMARY_MD = "summary_rescored.md"
FAILURES_DIR = "failures_rescored"


class RescoreError(ValueError):
    """The report cannot be marked again. The message says why."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RescoreError(f"Cannot read {path}: {type(exc).__name__}") from exc


def _read_rows(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError) as exc:
        raise RescoreError(f"Cannot read {path}: {type(exc).__name__}") from exc
    if not rows:
        raise RescoreError(f"{path} holds no results.")
    return rows


def _mark(question: Question, row: dict[str, Any]) -> tuple[AgentResult | None, Score, str | None]:
    """The new score and suggested cause of one saved attempt."""
    if row["result"] is None:
        # The harness crashed on this attempt, so there is still no answer to mark.
        return None, score_crash(question), "harness_error"
    try:
        result = AgentResult.model_validate(row["result"])
    except ValidationError as exc:
        raise RescoreError(f"The saved result of {question.id} has an unknown shape.") from exc
    new = score(question, result)
    return result, new, None if new.passed else suggest_cause(question, result, new)


def _note_name(question_id: str, repeat: int) -> str:
    return f"{question_id}_r{repeat}.json"


def _saved_note(folder: Path, question_id: str, repeat: int) -> dict[str, Any] | None:
    """An earlier failure note of this attempt, if there is one. Reports from before
    --repeat ran each question once and named the note after the question only."""
    names = [_note_name(question_id, repeat)]
    if repeat == 1:
        names.append(f"{question_id}.json")
    for name in names:
        if (folder / name).is_file():
            return _read_json(folder / name)
    return None


def _new_note(
    folder: Path,
    question: Question,
    repeat: int,
    result: AgentResult | None,
    new: Score,
    cause: str,
) -> dict[str, Any]:
    original = _saved_note(folder / "failures", question.id, repeat)
    # results.jsonl has no passage text. Only the original note holds a short preview, so
    # an attempt that did not fail before gets empty previews.
    previews = {c["chunk_id"]: c["text_preview"] for c in (original or {}).get("retrieved", [])}
    note = failure_note(question, repeat, result, AgentTrace(previews), new, cause)
    # Keep a cause a person already confirmed, as long as the same checks still fail. A
    # note from an earlier rescore is newer than the original, so it wins.
    for earlier in (_saved_note(folder / FAILURES_DIR, question.id, repeat), original):
        confirmed = earlier.get("cause_confirmed") if earlier else None
        if confirmed is not None and earlier.get("failed_checks") == note["failed_checks"]:
            note["cause_confirmed"] = confirmed
            break
    return note


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rescore(
    folder: Path, questions: list[Question], questions_path: Path = DEFAULT_QUESTIONS_PATH
) -> list[str]:
    """Write the rescored files into `folder`. Returns which attempts changed."""
    config = _read_json(folder / "config.json")
    rows = _read_rows(folder / "results.jsonl")
    if config.get("questions_fingerprint") != fingerprint_file(questions_path):
        raise RescoreError(
            "questions.yaml differs from the one this run used (questions_fingerprint is "
            "not the same), so it cannot be marked again."
        )
    by_id = {q.id: q for q in questions}

    new_rows: list[dict[str, Any]] = []
    notes: dict[str, dict[str, Any]] = {}
    changed: list[str] = []
    for old in rows:
        question = by_id.get(old["id"])
        if question is None:
            raise RescoreError(f"Question {old['id']} is not in the questions file.")
        repeat = old.get("repeat", 1)
        result, new, cause = _mark(question, old)
        new_rows.append(
            {
                **old,
                "repeat": repeat,
                "passed": new.passed,
                "checks": new.checks,
                "failed_checks": new.failed_checks,
                "expected_sources_retrieved": new.expected_sources_retrieved,
                "fixture_retrieved": new.fixture_retrieved,
                "cause_suggested": cause,
            }
        )
        if bool(old["passed"]) != new.passed:
            direction = "fail to pass" if new.passed else "pass to fail"
            changed.append(f"{question.id} (run {repeat}): {direction}")
        if cause is not None:
            notes[_note_name(question.id, repeat)] = _new_note(
                folder, question, repeat, result, new, cause
            )

    summary = build_summary(new_rows, config["mock"])
    summary["rescored"] = True
    # compare reads the new marks from here, because results.jsonl keeps the old ones.
    summary["attempts"] = [
        {k: r[k] for k in ("id", "repeat", "passed", "failed_checks")} for r in new_rows
    ]

    out = folder / FAILURES_DIR
    out.mkdir(exist_ok=True)
    # Only our own output folder is tidied: a note for an attempt that now passes is stale.
    for stale in out.glob("*_r*.json"):
        if stale.name not in notes:
            stale.unlink()
    for name, note in notes.items():
        _write_json(out / name, note)
    _write_json(folder / SUMMARY_JSON, summary)

    header = f"Re-scored with scoring version {SCORING_VERSION}. Original scores in summary.md."
    lines = [header, "", summary_markdown(summary, config), "## Changed by re-scoring", ""]
    lines += [f"- {c}" for c in changed] or ["- none"]
    (folder / SUMMARY_MD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mark a saved report again. No model calls.")
    parser.add_argument("report", type=Path)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    args = parser.parse_args(argv)
    try:
        questions = load_questions(args.questions)
        changed = rescore(args.report, questions, args.questions)
    except (RescoreError, DatasetError) as exc:
        print(f"Cannot rescore: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.report / SUMMARY_MD}")
    print("Changed: " + ("; ".join(changed) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
