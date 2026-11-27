import json
from pathlib import Path

from evals.score_gap import best_scores, complete_runs, main


def _row(kind: str, *scores: float) -> dict:
    return {"type": kind, "result": {"retrieved": [{"score": s} for s in scores]}, "extra": 1}


def _make_run(reports: Path, name: str, rows: list[dict], only=None, summary=True) -> Path:
    folder = reports / name
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"only": only}), encoding="utf-8")
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (folder / "results.jsonl").write_text(text, encoding="utf-8")
    if summary:
        (folder / "summary.json").write_text("{}", encoding="utf-8")
    return folder


def test_only_complete_real_runs_are_read(tmp_path):
    full = _make_run(tmp_path, "full", [])
    _make_run(tmp_path, "quick", [], only=["L01"])
    _make_run(tmp_path, "unfinished", [], summary=False)
    _make_run(tmp_path, "_mock", [])

    assert complete_runs(tmp_path) == [full]


def test_best_score_per_attempt_and_empty_attempts(tmp_path):
    rows = [
        _row("lookup", 0.2, 0.9, 0.5),
        _row("unanswerable", 0.4),
        _row("trick"),
        {"type": "lookup", "result": None},
    ]
    scores, empty = best_scores([_make_run(tmp_path, "full", rows)])

    assert scores == {"lookup": [0.9], "multi_step": [], "unanswerable": [0.4], "trick": []}
    assert empty == 2


def test_main_prints_average_and_range(tmp_path, capsys):
    _make_run(tmp_path, "full", [_row("lookup", 0.6), _row("trick", 0.8)])

    assert main(tmp_path) == 0
    out = capsys.readouterr().out
    assert "| answerable (all but unanswerable) | 2 | 0.700 | 0.600 to 0.800 |" in out
    assert "| multi_step | 0 | - | - |" in out


def test_bad_row_gives_a_clean_error(tmp_path, capsys):
    _make_run(tmp_path, "full", [{"type": "other", "result": None}])

    assert main(tmp_path) == 1
    assert "Cannot measure" in capsys.readouterr().err
