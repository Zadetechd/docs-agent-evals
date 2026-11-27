"""Tests for evals.label, on made-up failure notes in a temporary folder."""

import json

import pytest

from evals import label


def _note(path, suggested="step_limit", confirmed=None, newline="\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "id": path.name[:3],
        # Looks like the field, but is inside a text value, so it must stay as it is.
        "answer": 'café "cause_confirmed": null',
        "failed_checks": ["refusal_correct"],
        "error": None,
        "cause_suggested": suggested,
        "cause_confirmed": confirmed,
    }
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return path


@pytest.fixture
def reports(tmp_path):
    _note(tmp_path / "run_a" / "failures" / "U03.json", newline="\r\n")
    _note(tmp_path / "run_b" / "failures" / "U03_r1.json")
    _note(tmp_path / "run_b" / "failures" / "U03_r2.json", suggested="model_error")
    _note(tmp_path / "run_b" / "failures_rescored" / "U03_r1.json")
    _note(tmp_path / "run_b" / "failures" / "U02_r1.json")
    _note(tmp_path / "_mock" / "run_m" / "failures" / "U03_r1.json")
    return tmp_path


def _contents(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*.json")}


def _changed(root, before):
    return sorted(k for k, v in _contents(root).items() if v != before[k])


def test_cause_changes_only_that_field_in_every_real_folder(reports):
    before = _contents(reports)
    assert label.main(["--id", "U03", "--cause", "ambiguous_question"], reports) == 0
    changed = _changed(reports, before)
    assert changed == [
        "run_a/failures/U03.json",
        "run_b/failures/U03_r1.json",
        "run_b/failures/U03_r2.json",
        "run_b/failures_rescored/U03_r1.json",
    ]
    for name in changed:
        # Only the last occurrence is the real field. Every other byte is unchanged.
        head, _, tail = before[name].rpartition(b"null")
        assert (reports / name).read_bytes() == head + b'"ambiguous_question"' + tail


def test_folder_and_repeat_narrow_the_change(reports):
    before = _contents(reports)
    args = ["--id", "U03", "--cause", "model_error", "--folder", "run_b", "--repeat", "2"]
    assert label.main(args, reports) == 0
    assert _changed(reports, before) == ["run_b/failures/U03_r2.json"]


def test_accept_suggested_uses_each_notes_own_suggestion(reports):
    assert label.main(["--accept-suggested", "--id", "U03"], reports) == 0
    read = lambda name: json.loads((reports / name).read_text(encoding="utf-8"))  # noqa: E731
    assert read("run_b/failures/U03_r1.json")["cause_confirmed"] == "step_limit"
    assert read("run_b/failures/U03_r2.json")["cause_confirmed"] == "model_error"
    assert read("run_b/failures/U02_r1.json")["cause_confirmed"] is None


def test_a_label_can_be_corrected(reports):
    assert label.main(["--id", "U02", "--cause", "step_limit"], reports) == 0
    assert label.main(["--id", "U02", "--cause", "ambiguous_question"], reports) == 0
    path = reports / "run_b" / "failures" / "U02_r1.json"
    assert json.loads(path.read_text(encoding="utf-8"))["cause_confirmed"] == "ambiguous_question"


@pytest.mark.parametrize(
    "args",
    [
        ["--id", "U03", "--cause", "harness_error"],
        ["--id", "U03", "--cause", "bad luck"],
        ["--id", "../x", "--cause", "model_error"],
        ["--id", "U99", "--cause", "model_error"],
        ["--id", "U03", "--id", "U02", "--accept-suggested"],
        ["--accept-suggested"],
        ["--id", "U03", "--cause", "model_error", "--folder", "_mock"],
        ["--id", "U03", "--cause", "model_error", "--repeat", "9"],
        ["--list", "--id", "U03"],
    ],
)
def test_refused_requests_change_nothing(reports, args):
    before = _contents(reports)
    assert label.main(args, reports) == 1
    assert _changed(reports, before) == []


def test_one_unusable_suggestion_stops_the_whole_change(reports):
    _note(reports / "run_c" / "failures" / "U03_r1.json", suggested="harness_error")
    before = _contents(reports)
    assert label.main(["--accept-suggested", "--id", "U03"], reports) == 1
    assert _changed(reports, before) == []


def test_list_shows_the_answer_text_not_the_whole_object():
    note = {"answer": {"answer": "Two  spaced   words", "refused": False}}
    assert label._short_line(note) == "Two spaced words"
    assert label._short_line({"answer": None, "error": "boom"}) == "boom"


def test_list_shows_each_attempt_once_and_skips_mock(reports, capsys):
    assert label.main(["--list"], reports) == 0
    out = capsys.readouterr().out
    assert "run_m" not in out
    assert "U03 r2  failed: refusal_correct  suggested: model_error  confirmed: -" in out
    assert "4 failed attempts, 4 without a confirmed cause." in out
