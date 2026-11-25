"""Compare two eval reports side by side.

    python -m evals.compare reports/A reports/B

Prints a markdown table (A, B and the change), then the questions that flipped between
pass and fail. For runs made with --repeat it shows how often each question passed
instead, and which questions were unstable. Attempts excluded as temporary provider
errors are left out of everything except the plain pass rate rows. It refuses to compare
when the question file or the corpus differ, because then the two scores were not measured
on the same exam.

A folder that holds summary_rescored.json (see evals/rescore.py) is compared with those
newer marks, and the output says so.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evals.provider_errors import provider_error_kind
from evals.rescore import SUMMARY_JSON as RESCORED_SUMMARY
from evals.run_eval import (
    MOCK_BANNER,
    TYPES,
    format_count,
    format_rate,
    format_rate_excluding,
    group_by_id,
    is_unstable,
    kept_attempts,
    question_counts,
    rate_excluding_provider_errors,
)


class CompareError(ValueError):
    """The two reports cannot be compared. The message says why."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CompareError(f"Cannot read {path}: {type(exc).__name__}") from exc


def _apply_new_marks(rows: list[dict[str, Any]], summary: Any, folder: Path) -> None:
    """results.jsonl keeps the marks of the real run, so take the newer ones from the
    rescored summary. Both the table and the per question lines then agree."""
    marks = {(a["id"], a["repeat"]): a for a in summary.get("attempts", [])}
    keys = [(r["id"], r.get("repeat", 1)) for r in rows]
    if set(marks) != set(keys):
        raise CompareError(
            f"{folder / RESCORED_SUMMARY} does not match results.jsonl. "
            "Run python -m evals.rescore again."
        )
    for row, key in zip(rows, keys, strict=True):
        row["passed"] = marks[key]["passed"]
        row["failed_checks"] = marks[key]["failed_checks"]


def _marking_lines(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Say which marks are being compared, and warn when they were made by different rules."""
    versions = {}
    lines = []
    for name, report in (("A", a), ("B", b)):
        # Reports from before the version was recorded were marked by version 1.
        versions[name] = report["summary"].get("scoring_version", 1)
        if report["rescored"]:
            lines.append(
                f"{name} uses the rescored summary ({RESCORED_SUMMARY}, scoring version "
                f"{versions[name]})."
            )
    if versions["A"] != versions["B"]:
        lines.append(
            "Warning: A and B were marked with different scoring versions "
            f"(A: {versions['A']}, B: {versions['B']}), so part of the change may come from "
            "the marking. Run python -m evals.rescore on both."
        )
    return [*lines, ""] if lines else []


def load_report(folder: Path) -> dict[str, Any]:
    rows = []
    results_path = folder / "results.jsonl"
    try:
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError) as exc:
        raise CompareError(f"Cannot read {results_path}: {type(exc).__name__}") from exc
    rescored = (folder / RESCORED_SUMMARY).is_file()
    summary = _read_json(folder / (RESCORED_SUMMARY if rescored else "summary.json"))
    if rescored:
        _apply_new_marks(rows, summary, folder)
    return {
        "folder": folder,
        "config": _read_json(folder / "config.json"),
        "summary": summary,
        "rescored": rescored,
        # Question id -> all its attempts. Reports without --repeat have one each.
        "rows": group_by_id(rows),
    }


def check_comparable(a: dict[str, Any], b: dict[str, Any]) -> None:
    for key, what in (
        ("questions_fingerprint", "questions.yaml"),
        ("corpus_fingerprint", "corpus"),
    ):
        if a["config"].get(key) != b["config"].get(key):
            raise CompareError(
                f"Cannot compare: the {what} differs between the two runs "
                f"({key} is not the same), so the scores are not comparable."
            )


def _rate_change(a: dict[str, Any], b: dict[str, Any]) -> str:
    if not a["total"] or not b["total"]:
        return "n/a"
    return f"{(b['pass_rate'] - a['pass_rate']) * 100:+.0f} pts"


def _tokens(summary: dict[str, Any]) -> float | None:
    parts = [
        summary["avg_input_tokens"],
        summary["avg_output_tokens"],
        summary["avg_thinking_tokens"],
    ]
    return None if any(p is None for p in parts) else sum(parts)


def _plain(value: float | None, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:.0f}{unit}"


def _diff(a: float | None, b: float | None) -> str:
    return "n/a" if a is None or b is None else f"{b - a:+.0f}"


def _all_attempts(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for attempts in report["rows"].values() for row in attempts]


def _change_lines(a: dict[str, Any], b: dict[str, Any], repeated: bool) -> list[str]:
    """Which questions got worse or better, judged by the share of runs that passed.
    Excluded attempts are not counted as runs."""
    worse, better, no_runs = [], [], []
    for i in sorted(set(a["rows"]) & set(b["rows"])):
        ca, cb = question_counts(a["rows"][i]), question_counts(b["rows"][i])
        if not ca["runs"] or not cb["runs"]:
            # Nothing is left on one side, so there is nothing to compare it with.
            no_runs.append(i)
            continue
        # Cross multiply, so 1 of 2 and 2 of 4 count as the same share without rounding.
        difference = cb["passed"] * ca["runs"] - ca["passed"] * cb["runs"]
        text = i
        if ca["excluded"] or cb["excluded"]:
            text += f" (A {format_count(ca)}; B {format_count(cb)})"
        elif repeated:
            text += f" ({format_count(ca)} to {format_count(cb)})"
        if difference < 0:
            worse.append(text)
        elif difference > 0:
            better.append(text)
    if repeated:
        labels = ("Passed less often in B (B is worse)", "Passed more often in B (B is better)")
    else:
        labels = ("Pass to fail (B is worse)", "Fail to pass (B is better)")
    lines = [
        f"{label}: " + (", ".join(ids) or "none")
        for label, ids in zip(labels, (worse, better), strict=True)
    ]
    if no_runs:
        lines.append("Every run excluded in A or B, so not compared: " + ", ".join(no_runs))
    if repeated:
        for name, report in (("A", a), ("B", b)):
            if all(len(x) == 1 for x in report["rows"].values()):
                text = "not measured, each question ran once"
            else:
                unstable = []
                for i, attempts in sorted(report["rows"].items()):
                    if is_unstable(attempts):
                        left_out = len(attempts) - len(kept_attempts(attempts))
                        unstable.append(f"{i} ({left_out} excluded)" if left_out else i)
                text = ", ".join(unstable) or "none"
            lines.append(f"Unstable in {name}: {text}")
    return lines


def _kind_line(
    label: str, name: str, report: dict[str, Any], kind: str, repeated: bool
) -> str | None:
    """Which questions had this kind of provider error, or None if none did."""
    found = []
    for i, attempts in sorted(report["rows"].items()):
        count = sum(provider_error_kind(r) == kind for r in attempts)
        if count:
            found.append(f"{i} ({count} of {len(attempts)} runs)" if repeated else i)
    return f"{label} in {name}: " + ", ".join(found) if found else None


def _provider_error_lines(a: dict[str, Any], b: dict[str, Any], repeated: bool) -> list[str]:
    lines = []
    for label, kind, always in (
        ("Provider errors (excluded)", "excluded", True),
        ("Provider rejected requests", "rejected", True),
        (
            "Temporary provider errors not retried to the limit (counted as failures)",
            "not_retried",
            False,
        ),
    ):
        for name, report in (("A", a), ("B", b)):
            line = _kind_line(label, name, report, kind, repeated)
            if line is None and always:
                line = f"{label} in {name}: none"
            if line is not None:
                lines.append(line)
    return lines


def _excluding_row(group: str, rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> str:
    xa, xb = rate_excluding_provider_errors(rows_a), rate_excluding_provider_errors(rows_b)
    return (
        f"| {group} excluding provider errors | {format_rate_excluding(xa)} | "
        f"{format_rate_excluding(xb)} | {_rate_change(xa, xb)} |"
    )


def compare_markdown(a: dict[str, Any], b: dict[str, Any]) -> str:
    sa, sb = a["summary"], b["summary"]
    label_a, label_b = a["config"]["label"], b["config"]["label"]
    lines: list[str] = []
    if sa.get("mock") or sb.get("mock"):
        lines += [MOCK_BANNER, ""]
    # Worked out from the rows, so reports written before this row existed still compare.
    lines += _marking_lines(a, b)
    rows_a, rows_b = _all_attempts(a), _all_attempts(b)
    lines += [
        f"| | A: {label_a} | B: {label_b} | change |",
        "|---|---|---|---|",
        f"| overall | {format_rate(sa['overall'])} | {format_rate(sb['overall'])} | "
        f"{_rate_change(sa['overall'], sb['overall'])} |",
        _excluding_row("overall", rows_a, rows_b),
    ]
    for t in TYPES:
        ea, eb = sa["by_type"][t], sb["by_type"][t]
        change = _rate_change(ea, eb)
        lines.append(f"| {t} | {format_rate(ea)} | {format_rate(eb)} | {change} |")
        lines.append(
            _excluding_row(
                t,
                [r for r in rows_a if r["type"] == t],
                [r for r in rows_b if r["type"] == t],
            )
        )
    la, lb = sa["avg_latency_ms"], sb["avg_latency_ms"]
    lines.append(
        f"| avg latency | {_plain(la, ' ms')} | {_plain(lb, ' ms')} | {_diff(la, lb)} ms |"
    )
    ta, tb = _tokens(sa), _tokens(sb)
    lines.append(f"| avg tokens | {_plain(ta)} | {_plain(tb)} | {_diff(ta, tb)} |")

    repeated = any(len(x) > 1 for report in (a, b) for x in report["rows"].values())
    lines += ["", "Average tokens are input + output + thinking.", ""]
    if repeated:
        lines += ["Pass rates count every run of every question.", ""]
    lines += _change_lines(a, b, repeated)
    lines += _provider_error_lines(a, b, repeated)
    only = sorted(set(a["rows"]) ^ set(b["rows"]))
    if only:
        lines.append("Not in both runs, so not compared: " + ", ".join(only))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two eval report folders.")
    parser.add_argument("report_a", type=Path)
    parser.add_argument("report_b", type=Path)
    args = parser.parse_args(argv)
    try:
        a, b = load_report(args.report_a), load_report(args.report_b)
        check_comparable(a, b)
    except CompareError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(compare_markdown(a, b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
