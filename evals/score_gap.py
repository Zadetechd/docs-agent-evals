"""Show how high the best search score was, for each question type.

    python -m evals.score_gap

The question behind it: could the agent refuse just because nothing it found scored high
enough? For every attempt this takes the BEST retrieval score of that attempt, then prints
the average and the range per question type.

Only complete real runs are read: a folder needs a summary.json and a config.json that says
the whole question set ran. Mock runs, quick tries (--only) and unfinished runs are left out.
It changes nothing.
"""

import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.dataset import REPO_ROOT

REPORTS_DIR = REPO_ROOT / "reports"
MOCK_DIR = "_mock"
TYPES = ("lookup", "multi_step", "unanswerable", "trick")
ANSWERABLE = ("lookup", "multi_step", "trick")


class ScoreGapError(ValueError):
    """The reports cannot be read. The message says why."""


# A saved row holds many more fields than this script needs, so the others are ignored.
class _Chunk(BaseModel):
    model_config = ConfigDict(extra="ignore")

    score: float = Field(allow_inf_nan=False)


class _Result(BaseModel):
    model_config = ConfigDict(extra="ignore")

    retrieved: list[_Chunk]


class _Row(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["lookup", "multi_step", "unanswerable", "trick"]
    # None when the harness itself crashed on the question.
    result: _Result | None


def _is_complete(folder: Path) -> bool:
    if not (folder / "summary.json").is_file():
        return False
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return isinstance(config, dict) and config.get("only") is None


def complete_runs(reports_dir: Path) -> list[Path]:
    if not reports_dir.is_dir():
        raise ScoreGapError(f"No reports folder at {reports_dir}.")
    folders = sorted(p for p in reports_dir.iterdir() if p.is_dir() and p.name != MOCK_DIR)
    try:
        return [f for f in folders if _is_complete(f)]
    except (OSError, ValueError) as exc:
        raise ScoreGapError(f"Cannot read a config.json: {type(exc).__name__}") from exc


def best_scores(folders: Iterable[Path]) -> tuple[dict[str, list[float]], int]:
    """The best score of every attempt by question type, and how many retrieved nothing."""
    scores: dict[str, list[float]] = {t: [] for t in TYPES}
    empty = 0
    for folder in folders:
        path = folder / "results.jsonl"
        try:
            for line in path.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                row = _Row.model_validate_json(line)
                if row.result is None or not row.result.retrieved:
                    empty += 1
                    continue
                scores[row.type].append(max(c.score for c in row.result.retrieved))
        except (OSError, UnicodeError, ValidationError) as exc:
            raise ScoreGapError(f"Cannot read {path}: {type(exc).__name__}") from exc
    return scores, empty


def _table_row(name: str, values: list[float]) -> str:
    if not values:
        return f"| {name} | 0 | - | - |"
    average = sum(values) / len(values)
    return f"| {name} | {len(values)} | {average:.3f} | {min(values):.3f} to {max(values):.3f} |"


def report_lines(reports_dir: Path) -> list[str]:
    folders = complete_runs(reports_dir)
    if not folders:
        return ["No results yet: no complete real run found."]
    scores, empty = best_scores(folders)
    answerable = [value for t in ANSWERABLE for value in scores[t]]
    return [
        "Best retrieval score per attempt, from these runs:",
        *[f"- {f.name}" for f in folders],
        "",
        "| Type | Attempts | Average | Range |",
        "|---|---|---|---|",
        *[_table_row(t, scores[t]) for t in TYPES],
        _table_row("answerable (all but unanswerable)", answerable),
        "",
        f"Attempts that retrieved nothing (left out): {empty}",
    ]


def main(reports_dir: Path = REPORTS_DIR) -> int:
    try:
        lines = report_lines(reports_dir)
    except ScoreGapError as exc:
        print(f"Cannot measure: {exc}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
