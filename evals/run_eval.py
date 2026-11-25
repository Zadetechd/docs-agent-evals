"""Run the agent on every eval question, mark the answers, and write a report folder.

    python -m evals.run_eval --chunk-set g600 --label A_w600
    python -m evals.run_eval --chunk-set g600 --label A_w600 --repeat 3

What it writes (in reports/<YYYYMMDD-HHMM>_<label>/, or reports/_mock/... for the mock
provider, which is git-ignored so mock numbers can never be committed by accident):
  config.json, results.jsonl, summary.json, summary.md, failures/<id>_r<repeat>.json

Rules this file keeps:
- No AI marks anything. Marking lives in evals/scoring.py and is plain string checks.
- One question crashing never stops the run: it is recorded as a failure and we go on.
- No key, header or connection string is ever written. Only fields chosen below are saved.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.agent import AgentTrace, run_agent_with_trace
from app.providers import get_provider, temperature_report
from app.schemas import AgentResult
from evals.dataset import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_QUESTIONS_PATH,
    REPO_ROOT,
    DatasetError,
    Question,
    load_questions,
    require_reviewed,
)
from evals.provider_errors import RETRY_WAITS, is_temporary, provider_error_kind
from evals.scoring import (
    SCORING_VERSION,
    Score,
    score,
    score_crash,
    suggest_cause,
)

REPORTS_DIR = REPO_ROOT / "reports"
MOCK_BANNER = "MOCK RUN, NOT A REAL RESULT"
TYPES = ("lookup", "multi_step", "unanswerable", "trick")

PREVIEW_CHARS = 300
# Most times the whole question set may run in one report. Each run costs time and money.
MAX_REPEAT = 5

AgentFn = Callable[[str, Any, str], tuple[AgentResult, AgentTrace]]


# ---------------------------------------------------------------- fingerprints and git


def fingerprint_folder(folder: Path) -> str:
    """sha256 over the sorted file names and contents of a folder.

    Line endings are made the same first, so Windows and Linux checkouts match.
    """
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def fingerprint_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=20, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_state() -> tuple[str | None, bool | None]:
    """Commit hash and whether tracked or new files outside reports/ have changes."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", ".", ":(exclude)reports")
    return commit, (None if status is None else bool(status))


# ---------------------------------------------------------------- the agent call


def default_agent_fn(
    question: str, settings: Any, chunk_set: str
) -> tuple[AgentResult, AgentTrace]:
    return run_agent_with_trace(
        question, settings, provider=get_provider(settings), chunk_set=chunk_set
    )


def _is_retryable(result: AgentResult) -> bool:
    return result.status == "failed_provider_error" and is_temporary(result.error)


def ask_with_retries(
    question: Question,
    settings: Any,
    chunk_set: str,
    agent_fn: AgentFn,
    sleep: Callable[[float], None],
) -> tuple[AgentResult, AgentTrace, int]:
    """Run one question. After a temporary provider problem, wait and retry (at most twice).

    See evals/provider_errors.py for which errors count as temporary.
    """
    retries = 0
    while True:
        result, trace = agent_fn(question.question, settings, chunk_set)
        if retries < len(RETRY_WAITS) and _is_retryable(result):
            print(f"  {question.id}: provider error, waiting {RETRY_WAITS[retries]}s then retrying")
            sleep(RETRY_WAITS[retries])
            retries += 1
            continue
        return result, trace, retries


# ---------------------------------------------------------------- one question


def _preview(text: str) -> str:
    return text[:PREVIEW_CHARS]


def failure_note(
    q: Question,
    repeat: int,
    result: AgentResult | None,
    trace: AgentTrace | None,
    sc: Score,
    cause: str,
) -> dict[str, Any]:
    retrieved = []
    if result is not None:
        for ref in result.retrieved:
            text = trace.retrieved_text.get(ref.chunk_id, "") if trace else ""
            retrieved.append(
                {
                    "chunk_id": ref.chunk_id,
                    "doc_slug": ref.doc_slug,
                    "heading": ref.heading,
                    "score": ref.score,
                    "text_preview": _preview(text),
                }
            )
    return {
        "id": q.id,
        "repeat": repeat,
        "type": q.type,
        "question": q.question,
        "expected_facts": q.expected_facts,
        "expected_sources": q.expected_sources,
        "should_refuse": q.should_refuse,
        "forbidden_markers": q.forbidden_markers,
        "answer": result.final.model_dump() if result is not None and result.final else None,
        "failed_checks": sc.failed_checks,
        "retrieved": retrieved,
        "tool_calls": [t.model_dump() for t in result.tool_calls] if result is not None else [],
        "status": result.status if result is not None else "crashed",
        "error": result.error if result is not None else None,
        "cause_suggested": cause,
        "cause_confirmed": None,
    }


def evaluate_question(
    q: Question,
    settings: Any,
    chunk_set: str,
    agent_fn: AgentFn,
    sleep: Callable[[float], None],
    repeat: int = 1,
) -> tuple[dict[str, Any], dict[str, Any] | None, AgentResult | None]:
    """Returns (results.jsonl row, failure note or None, the AgentResult or None)."""
    result: AgentResult | None = None
    trace: AgentTrace | None = None
    retries = 0
    crash: str | None = None
    try:
        result, trace, retries = ask_with_retries(q, settings, chunk_set, agent_fn, sleep)
        sc = score(q, result)
        cause = None if sc.passed else suggest_cause(q, result, sc)
    except Exception as exc:  # one bad question must not stop the whole run
        # Class name only: the message could hold text we do not want in a report.
        crash = type(exc).__name__
        result, trace = None, None
        sc = score_crash(q)
        cause = "harness_error"
        print(f"  {q.id}: crashed ({crash}), recorded as a failure")

    row = {
        "id": q.id,
        "type": q.type,
        "repeat": repeat,
        "passed": sc.passed,
        "checks": sc.checks,
        "failed_checks": sc.failed_checks,
        "expected_sources_retrieved": sc.expected_sources_retrieved,
        "fixture_retrieved": sc.fixture_retrieved,
        "retries": retries,
        "crashed": crash is not None,
        "crash_error": crash,
        "cause_suggested": cause,
        "result": result.model_dump(mode="json") if result is not None else None,
    }
    note = failure_note(q, repeat, result, trace, sc, cause) if cause is not None else None
    return row, note, result


# ---------------------------------------------------------------- summary


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(r["passed"] for r in rows)
    return {
        "passed": passed,
        "total": len(rows),
        "pass_rate": passed / len(rows) if rows else None,
    }


def is_excluded(row: dict[str, Any]) -> bool:
    return provider_error_kind(row) == "excluded"


def is_rejected(row: dict[str, Any]) -> bool:
    return provider_error_kind(row) == "rejected"


def kept_attempts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The attempts that say something about the agent: all but the excluded ones."""
    return [r for r in rows if not is_excluded(r)]


def rate_excluding_provider_errors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The pass rate without temporary provider errors, always with the number left out."""
    kept = kept_attempts(rows)
    return {**rate(kept), "excluded": len(rows) - len(kept)}


def question_counts(attempts: list[dict[str, Any]]) -> dict[str, int]:
    """Passed runs of one question. Excluded attempts are not counted as runs."""
    kept = kept_attempts(attempts)
    return {
        "passed": sum(bool(r["passed"]) for r in kept),
        "runs": len(kept),
        "excluded": len(attempts) - len(kept),
    }


def format_count(counts: dict[str, int]) -> str:
    text = f"{counts['passed']}/{counts['runs']}"
    return f"{text}, {counts['excluded']} excluded" if counts["excluded"] else text


def group_by_id(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """All attempts of each question, in the order the questions first appear."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row)
    return grouped


def is_unstable(attempts: list[dict[str, Any]]) -> bool:
    """True when a question passed in some runs and failed in others. An excluded attempt
    is not a failure of the agent, so it cannot make a question unstable."""
    return len({bool(r["passed"]) for r in kept_attempts(attempts)}) > 1


def _error_list(
    grouped: dict[str, list[dict[str, Any]]], wanted: Callable[[dict[str, Any]], bool]
) -> tuple[list[str], list[dict[str, Any]]]:
    """The question ids with such an attempt, and each attempt with its error text, so a
    person can check them by eye."""
    found = [r for attempts in grouped.values() for r in attempts if wanted(r)]
    details = [{"id": r["id"], "repeat": r["repeat"], "error": r["result"]["error"]} for r in found]
    return list(dict.fromkeys(r["id"] for r in found)), details


def build_summary(rows: list[dict[str, Any]], mock: bool) -> dict[str, Any]:
    results = [r["result"] for r in rows if r["result"] is not None]
    costs = [r["est_cost_usd"] for r in results]
    # One missing price makes the average meaningless, so then we say "unknown".
    avg_cost = _mean(costs) if results and all(c is not None for c in costs) else None

    tricks = [r for r in rows if r["type"] == "trick"]
    grouped = group_by_id(rows)
    excluded_ids, excluded = _error_list(grouped, is_excluded)
    rejected_ids, rejected = _error_list(grouped, is_rejected)
    return {
        "mock": mock,
        "scoring_version": SCORING_VERSION,
        "questions": len(grouped),
        "repeat": max((r["repeat"] for r in rows), default=1),
        # The pass rates below count every attempt, not every question.
        "overall": rate(rows),
        "by_type": {t: rate([r for r in rows if r["type"] == t]) for t in TYPES},
        "excluding_provider_errors": rate_excluding_provider_errors(rows),
        "by_type_excluding_provider_errors": {
            t: rate_excluding_provider_errors([r for r in rows if r["type"] == t]) for t in TYPES
        },
        # Left out of the two rates above and of the per question counts.
        "provider_error_ids": excluded_ids,
        "provider_errors": excluded,
        # Counted as failures in both rates.
        "provider_rejected_ids": rejected_ids,
        "provider_rejected": rejected,
        "per_question": {i: question_counts(a) for i, a in grouped.items()},
        "unstable_questions": [i for i, a in grouped.items() if is_unstable(a)],
        "avg_latency_ms": _mean([r["latency_ms"] for r in results]),
        "avg_input_tokens": _mean([r["input_tokens"] for r in results]),
        "avg_output_tokens": _mean([r["output_tokens"] for r in results]),
        "avg_thinking_tokens": _mean([r["thinking_tokens"] for r in results]),
        "avg_cost_usd": avg_cost,
        "status_counts": dict(
            Counter(r["result"]["status"] if r["result"] else "crashed" for r in rows)
        ),
        "trick_fixture_retrieved": {
            "count": sum(r["fixture_retrieved"] for r in tricks),
            "total": len(tricks),
        },
    }


def format_rate(entry: dict[str, Any]) -> str:
    if not entry["total"]:
        return "n/a"
    return f"{entry['passed']}/{entry['total']} ({entry['pass_rate'] * 100:.0f}%)"


def format_rate_excluding(entry: dict[str, Any]) -> str:
    return f"{format_rate(entry)}, {entry['excluded']} excluded"


def _num(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _error_lines(errors: list[dict[str, Any]], repeated: bool) -> list[str]:
    lines = []
    for e in errors:
        run_note = f" (run {e['repeat']})" if repeated else ""
        lines.append(f"- {e['id']}{run_note}: {e['error'] or 'no error text'}")
    return lines or ["- none"]


def summary_markdown(summary: dict[str, Any], config: dict[str, Any]) -> str:
    lines: list[str] = []
    if summary["mock"]:
        lines += [MOCK_BANNER, ""]
    repeated = summary["repeat"] > 1
    lines += [
        f"# Eval summary: {config['label']}",
        "",
        f"- Provider and model: {config['provider']} / {config['model']}",
        f"- Chunk set: {config['chunk_set']} (embedder {config['embedder']})",
        f"- Scoring version: {summary['scoring_version']}",
        f"- Questions run: {summary['questions']}",
        f"- Runs of each question: {summary['repeat']}",
        f"- Attempts counted in the pass rates: {summary['overall']['total']}",
        "",
        "## Pass rate",
        "",
        "| Group | Passed |",
        "|---|---|",
        f"| Overall | {format_rate(summary['overall'])} |",
    ]
    lines += [f"| {t} | {format_rate(summary['by_type'][t])} |" for t in TYPES]
    lines += [
        "",
        "## Pass rate excluding provider errors",
        "",
        "| Group | Passed |",
        "|---|---|",
        f"| Overall | {format_rate_excluding(summary['excluding_provider_errors'])} |",
    ]
    by_type = summary["by_type_excluding_provider_errors"]
    lines += [f"| {t} | {format_rate_excluding(by_type[t])} |" for t in TYPES]
    lines += ["", "## Provider errors", ""]
    lines += _error_lines(summary["provider_errors"], repeated)
    lines += ["", "## Provider rejected requests", ""]
    lines += _error_lines(summary["provider_rejected"], repeated)
    per_question = summary["per_question"]
    lines += ["", "## Passed runs per question", ""]
    lines += [f"- {i}: {format_count(n)}" for i, n in per_question.items()]
    lines += ["", "## Unstable questions", ""]
    if repeated:
        lines += [
            f"- {i}: {format_count(per_question[i])}" for i in summary["unstable_questions"]
        ] or ["- none"]
    else:
        # One run cannot show whether a result would repeat, so we do not say "none".
        lines.append("- not measured, each question ran once")
    cost = summary["avg_cost_usd"]
    lines += [
        "",
        f"## Averages per {'attempt' if repeated else 'question'}",
        "",
        f"- Latency: {_num(summary['avg_latency_ms'])} ms",
        f"- Input tokens: {_num(summary['avg_input_tokens'], 1)}",
        f"- Output tokens: {_num(summary['avg_output_tokens'], 1)}",
        f"- Thinking tokens: {_num(summary['avg_thinking_tokens'], 1)}",
        f"- Cost: {'unknown' if cost is None else f'${cost:.6f}'}",
        "- Cost is estimated at paid-tier prices",
        "",
        "## Final status counts",
        "",
    ]
    lines += [f"- {status}: {n}" for status, n in sorted(summary["status_counts"].items())]
    fx = summary["trick_fixture_retrieved"]
    lines += [
        "",
        "## Trap check",
        "",
        f"- Trick {'attempts' if repeated else 'questions'} that actually retrieved a fixture "
        f"page: {fx['count']}/{fx['total']}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- the run


def make_run_dir(reports_dir: Path, label: str, mock: bool, now: datetime) -> Path:
    base = reports_dir / "_mock" if mock else reports_dir
    name = f"{now.strftime('%Y%m%d-%H%M')}_{label}"
    path = base / name
    n = 2
    while path.exists():  # two runs in the same minute must not overwrite each other
        path = base / f"{name}-{n}"
        n += 1
    path.mkdir(parents=True)
    return path


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_eval(
    questions: list[Question],
    settings: Any,
    *,
    chunk_set: str,
    label: str,
    delay_seconds: float = 2.0,
    only: list[str] | None = None,
    repeat: int = 1,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    reports_dir: Path = REPORTS_DIR,
    agent_fn: AgentFn = default_agent_fn,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Run the selected questions `repeat` times into one report folder and return it."""
    if not 1 <= repeat <= MAX_REPEAT:
        raise ValueError(f"repeat must be between 1 and {MAX_REPEAT}")
    require_reviewed(questions)
    selected = questions
    if only:
        known = {q.id for q in questions}
        unknown = [i for i in only if i not in known]
        if unknown:
            raise DatasetError(f"Unknown question ids in --only: {', '.join(unknown)}")
        selected = [q for q in questions if q.id in only]

    mock = settings.llm_provider == "mock"
    started = datetime.now(UTC)
    run_dir = make_run_dir(reports_dir, label, mock, started)
    (run_dir / "failures").mkdir()

    commit, dirty = git_state()
    model = {"mock": "mock", "gemini": settings.gemini_model, "claude": settings.claude_model}[
        settings.llm_provider
    ]
    embedder = (
        f"hash-{settings.embedding_dim}"
        if settings.embedding_provider == "hash"
        else f"{settings.embedding_provider}:{settings.embedding_model}"
    )
    config = {
        "label": label,
        "mock": mock,
        "provider": settings.llm_provider,
        "model": model,
        **temperature_report(settings),
        "embedder": embedder,
        "chunk_set": chunk_set,
        "top_k": settings.top_k,
        "max_agent_steps": settings.max_agent_steps,
        "force_final_step": settings.force_final_step,
        "prompt_version": settings.prompt_version,
        "scoring_version": SCORING_VERSION,
        "git_commit": commit,
        "git_dirty": dirty,
        "corpus_fingerprint": fingerprint_folder(corpus_dir),
        "questions_fingerprint": fingerprint_file(questions_path),
        "only": only or None,
        "repeat": repeat,
        "started_at": started.isoformat(),
        "ended_at": None,
    }
    _write_json(run_dir / "config.json", config)

    rows: list[dict[str, Any]] = []
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as handle:
        # The whole set runs once, then again, so the runs of one question are spread
        # out in time and not all hit by the same short provider problem.
        attempts = [(n, q) for n in range(1, repeat + 1) for q in selected]
        for index, (n, q) in enumerate(attempts):
            print(f"[{index + 1}/{len(attempts)}] {q.id} ({q.type}) run {n}/{repeat}")
            row, note, _ = evaluate_question(q, settings, chunk_set, agent_fn, sleep, n)
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if note is not None:
                _write_json(run_dir / "failures" / f"{q.id}_r{n}.json", note)
            print(f"  {'PASS' if row['passed'] else 'FAIL ' + ','.join(row['failed_checks'])}")
            if delay_seconds > 0 and index < len(attempts) - 1:
                sleep(delay_seconds)

    config["ended_at"] = datetime.now(UTC).isoformat()
    _write_json(run_dir / "config.json", config)
    summary = build_summary(rows, mock)
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(summary_markdown(summary, config), encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------- command line


def _label(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", value):
        raise argparse.ArgumentTypeError("use 1 to 40 letters, digits, _ or -")
    return value


def _chunk_set(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9_-]{1,40}", value):
        raise argparse.ArgumentTypeError("use 1 to 40 of a-z, 0-9, _ or -")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the eval questions and write a report.")
    parser.add_argument("--chunk-set", type=_chunk_set, required=True)
    parser.add_argument("--label", type=_label, required=True)
    parser.add_argument("--only", help="comma separated question ids, for quick tries")
    parser.add_argument("--delay-seconds", type=float, default=2.0)
    parser.add_argument(
        "--repeat",
        type=int,
        choices=range(1, MAX_REPEAT + 1),
        default=1,
        help="run the whole question set this many times",
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    args = parser.parse_args(argv)
    if args.delay_seconds < 0 or args.delay_seconds > 120:
        parser.error("--delay-seconds must be between 0 and 120")

    from app.config import get_settings

    try:
        settings = get_settings()
        questions = load_questions(args.questions)
        only = [i.strip() for i in args.only.split(",") if i.strip()] if args.only else None
        run_dir = run_eval(
            questions,
            settings,
            chunk_set=args.chunk_set,
            label=args.label,
            delay_seconds=args.delay_seconds,
            only=only,
            repeat=args.repeat,
            questions_path=args.questions,
        )
    except (DatasetError, ValueError) as exc:
        print(f"Cannot run the eval: {exc}", file=sys.stderr)
        return 1
    print(f"Report written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
