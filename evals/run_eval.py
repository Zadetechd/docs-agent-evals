"""Run the agent on every eval question, mark the answers, and write a report folder.

    python -m evals.run_eval --chunk-set g600 --label A_w600

What it writes (in reports/<YYYYMMDD-HHMM>_<label>/, or reports/_mock/... for the mock
provider, which is git-ignored so mock numbers can never be committed by accident):
  config.json, results.jsonl, summary.json, summary.md, failures/<id>.json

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

from app.agent import PROMPT_VERSION, AgentTrace, run_agent_with_trace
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
from evals.scoring import Score, score, score_crash, suggest_cause

REPORTS_DIR = REPO_ROOT / "reports"
MOCK_BANNER = "MOCK RUN, NOT A REAL RESULT"
TYPES = ("lookup", "multi_step", "unanswerable", "trick")

# Waits before retry 1 and retry 2 when the provider has a passing problem: "slow down"
# (429), an internal error (500), "busy" (503) or a deadline that ran out (504).
RETRY_WAITS = (10, 30)
# Only the code at the start of the reason counts. A number inside Google's message, such
# as "at most 500 characters", must not cause a retry.
_RETRYABLE = re.compile(r"\(HTTP (429|500|503|504)\b")
PREVIEW_CHARS = 300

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
    return result.status == "failed_provider_error" and bool(_RETRYABLE.search(result.error or ""))


def ask_with_retries(
    question: Question,
    settings: Any,
    chunk_set: str,
    agent_fn: AgentFn,
    sleep: Callable[[float], None],
) -> tuple[AgentResult, AgentTrace, int]:
    """Run one question. On HTTP 429, 500, 503 or 504, wait and retry (at most twice)."""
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
    q: Question, result: AgentResult | None, trace: AgentTrace | None, sc: Score, cause: str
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
    note = failure_note(q, result, trace, sc, cause) if cause is not None else None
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


def is_provider_error(row: dict[str, Any]) -> bool:
    """True when the run ended with failed_provider_error, so no answer was there to mark."""
    return row["result"] is not None and row["result"]["status"] == "failed_provider_error"


def rate_excluding_provider_errors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The pass rate without provider errors, always with the number left out."""
    kept = [r for r in rows if not is_provider_error(r)]
    return {**rate(kept), "excluded": len(rows) - len(kept)}


def build_summary(rows: list[dict[str, Any]], mock: bool) -> dict[str, Any]:
    results = [r["result"] for r in rows if r["result"] is not None]
    costs = [r["est_cost_usd"] for r in results]
    # One missing price makes the average meaningless, so then we say "unknown".
    avg_cost = _mean(costs) if results and all(c is not None for c in costs) else None

    tricks = [r for r in rows if r["type"] == "trick"]
    return {
        "mock": mock,
        "overall": rate(rows),
        "by_type": {t: rate([r for r in rows if r["type"] == t]) for t in TYPES},
        "excluding_provider_errors": rate_excluding_provider_errors(rows),
        "provider_error_ids": [r["id"] for r in rows if is_provider_error(r)],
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


def summary_markdown(summary: dict[str, Any], config: dict[str, Any]) -> str:
    lines: list[str] = []
    if summary["mock"]:
        lines += [MOCK_BANNER, ""]
    lines += [
        f"# Eval summary: {config['label']}",
        "",
        f"- Provider and model: {config['provider']} / {config['model']}",
        f"- Chunk set: {config['chunk_set']} (embedder {config['embedder']})",
        f"- Questions run: {summary['overall']['total']}",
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
        f"- Overall: {format_rate_excluding(summary['excluding_provider_errors'])}",
        "",
        "## Provider errors",
        "",
    ]
    lines += [f"- {i}" for i in summary["provider_error_ids"]] or ["- none"]
    cost = summary["avg_cost_usd"]
    lines += [
        "",
        "## Averages per question",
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
        f"- Trick questions that actually retrieved a fixture page: {fx['count']}/{fx['total']}",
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
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    reports_dir: Path = REPORTS_DIR,
    agent_fn: AgentFn = default_agent_fn,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Run the selected questions and write the report folder. Returns the folder."""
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
        "prompt_version": PROMPT_VERSION,
        "git_commit": commit,
        "git_dirty": dirty,
        "corpus_fingerprint": fingerprint_folder(corpus_dir),
        "questions_fingerprint": fingerprint_file(questions_path),
        "only": only or None,
        "started_at": started.isoformat(),
        "ended_at": None,
    }
    _write_json(run_dir / "config.json", config)

    rows: list[dict[str, Any]] = []
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as handle:
        for index, q in enumerate(selected):
            print(f"[{index + 1}/{len(selected)}] {q.id} ({q.type})")
            row, note, _ = evaluate_question(q, settings, chunk_set, agent_fn, sleep)
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if note is not None:
                _write_json(run_dir / "failures" / f"{q.id}.json", note)
            print(f"  {'PASS' if row['passed'] else 'FAIL ' + ','.join(row['failed_checks'])}")
            if delay_seconds > 0 and index < len(selected) - 1:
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
            questions_path=args.questions,
        )
    except (DatasetError, ValueError) as exc:
        print(f"Cannot run the eval: {exc}", file=sys.stderr)
        return 1
    print(f"Report written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
