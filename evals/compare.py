"""Compare two eval reports side by side.

    python -m evals.compare reports/A reports/B

Prints a markdown table (A, B and the change), then the questions that flipped between
pass and fail. It refuses to compare when the question file or the corpus differ, because
then the two scores were not measured on the same exam.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evals.run_eval import (
    MOCK_BANNER,
    TYPES,
    format_rate,
    format_rate_excluding,
    is_provider_error,
    rate_excluding_provider_errors,
)


class CompareError(ValueError):
    """The two reports cannot be compared. The message says why."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CompareError(f"Cannot read {path}: {type(exc).__name__}") from exc


def load_report(folder: Path) -> dict[str, Any]:
    rows = []
    results_path = folder / "results.jsonl"
    try:
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError) as exc:
        raise CompareError(f"Cannot read {results_path}: {type(exc).__name__}") from exc
    return {
        "folder": folder,
        "config": _read_json(folder / "config.json"),
        "summary": _read_json(folder / "summary.json"),
        "rows": {row["id"]: row for row in rows},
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


def compare_markdown(a: dict[str, Any], b: dict[str, Any]) -> str:
    sa, sb = a["summary"], b["summary"]
    label_a, label_b = a["config"]["label"], b["config"]["label"]
    lines: list[str] = []
    if sa.get("mock") or sb.get("mock"):
        lines += [MOCK_BANNER, ""]
    # Worked out from the rows, so reports written before this row existed still compare.
    xa = rate_excluding_provider_errors(list(a["rows"].values()))
    xb = rate_excluding_provider_errors(list(b["rows"].values()))
    lines += [
        f"| | A: {label_a} | B: {label_b} | change |",
        "|---|---|---|---|",
        f"| overall | {format_rate(sa['overall'])} | {format_rate(sb['overall'])} | "
        f"{_rate_change(sa['overall'], sb['overall'])} |",
        f"| overall excluding provider errors | {format_rate_excluding(xa)} | "
        f"{format_rate_excluding(xb)} | {_rate_change(xa, xb)} |",
    ]
    for t in TYPES:
        ea, eb = sa["by_type"][t], sb["by_type"][t]
        change = _rate_change(ea, eb)
        lines.append(f"| {t} | {format_rate(ea)} | {format_rate(eb)} | {change} |")
    la, lb = sa["avg_latency_ms"], sb["avg_latency_ms"]
    lines.append(
        f"| avg latency | {_plain(la, ' ms')} | {_plain(lb, ' ms')} | {_diff(la, lb)} ms |"
    )
    ta, tb = _tokens(sa), _tokens(sb)
    lines.append(f"| avg tokens | {_plain(ta)} | {_plain(tb)} | {_diff(ta, tb)} |")

    common = sorted(set(a["rows"]) & set(b["rows"]))
    broke = [i for i in common if a["rows"][i]["passed"] and not b["rows"][i]["passed"]]
    fixed = [i for i in common if not a["rows"][i]["passed"] and b["rows"][i]["passed"]]
    lines += ["", "Average tokens are input + output + thinking.", ""]
    lines.append("Pass to fail (B is worse): " + (", ".join(broke) or "none"))
    lines.append("Fail to pass (B is better): " + (", ".join(fixed) or "none"))
    for name, report in (("A", a), ("B", b)):
        errors = sorted(i for i, row in report["rows"].items() if is_provider_error(row))
        lines.append(f"Provider errors in {name}: " + (", ".join(errors) or "none"))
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
