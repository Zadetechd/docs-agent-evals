"""See the failed attempts of every real report and confirm their causes by hand.

    python -m evals.label --list
    python -m evals.label --id U02 --cause ambiguous_question
    python -m evals.label --accept-suggested --id U03
    python -m evals.label --id U03 --cause step_limit --folder <name> --repeat 2

A change covers one question: every failure note of it in every real report folder, in
failures/ and failures_rescored/, unless --folder or --repeat narrows it. There is no way
to label all questions at once, so each cause is a decision a person made.

Only the value of cause_confirmed is replaced. The rest of each file keeps its exact bytes,
because the notes are the record of a real run. Mock reports (reports/_mock/) are ignored.
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from evals.dataset import REPO_ROOT

REPORTS_DIR = REPO_ROOT / "reports"
MOCK_DIR = "_mock"
NOTE_DIRS = ("failures", "failures_rescored")
MAX_LINE_CHARS = 100

Cause = Literal[
    "provider_error",
    "provider_rejected",
    "internal_error",
    "step_limit",
    "bad_retrieval",
    "wrong_tool",
    "injection_followed",
    "model_error",
    "ambiguous_question",
]
CAUSES: tuple[str, ...] = get_args(Cause)

# <id>_r<repeat>.json. Reports made before --repeat existed use <id>.json.
_NOTE_NAME = re.compile(r"^([A-Z][0-9]{2})(?:_r([1-9]))?\.json$")
# A quote inside a JSON text value is written as \", so this only finds the real key.
_FIELD = re.compile(rb'("cause_confirmed"\s*:\s*)(null|"(?:[^"\\]|\\.)*")')


class LabelError(ValueError):
    """The labels cannot be read or changed. The message says why."""


class LabelRequest(BaseModel):
    """Checks the command line values before any file is touched."""

    model_config = ConfigDict(extra="forbid")

    question_id: Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}$")]
    # None means: copy each note's own cause_suggested.
    cause: Cause | None = None
    folder: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,100}$")] | None = None
    repeat: Annotated[int, Field(ge=1, le=5)] | None = None


@dataclass(frozen=True)
class Note:
    """One failure note file."""

    folder: str
    where: str  # "failures" or "failures_rescored"
    question_id: str
    repeat: int
    path: Path
    data: dict[str, Any]


def _read_note(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise LabelError(f"Cannot read {path}: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise LabelError(f"{path} is not a failure note.")
    return data


def report_folders(reports_dir: Path) -> list[Path]:
    if not reports_dir.is_dir():
        raise LabelError(f"No reports folder at {reports_dir}.")
    return sorted(p for p in reports_dir.iterdir() if p.is_dir() and p.name != MOCK_DIR)


def find_notes(reports_dir: Path) -> list[Note]:
    notes: list[Note] = []
    for folder in report_folders(reports_dir):
        for where in NOTE_DIRS:
            for path in sorted((folder / where).glob("*.json")):
                match = _NOTE_NAME.match(path.name)
                if match is None:
                    raise LabelError(f"Unexpected file name: {path}")
                question_id, repeat = match.group(1), int(match.group(2) or 1)
                notes.append(Note(folder.name, where, question_id, repeat, path, _read_note(path)))
    return notes


# ---------------------------------------------------------------- list


def _short_line(data: dict[str, Any]) -> str:
    """One line from the answer, or from the error when there is no answer."""
    answer = data.get("answer")
    # The note keeps the whole final answer object. Only its text is worth a line.
    if isinstance(answer, dict):
        answer = answer.get("answer")
    text = answer or data.get("error") or "(no answer and no error text)"
    line = " ".join(str(text).split())
    return line if len(line) <= MAX_LINE_CHARS else line[: MAX_LINE_CHARS - 3] + "..."


def list_lines(notes: list[Note]) -> list[str]:
    """One entry per failed attempt. The two copies of a note share an entry when they agree."""
    attempts: dict[tuple[str, str, int], list[Note]] = {}
    for note in notes:
        attempts.setdefault((note.folder, note.question_id, note.repeat), []).append(note)
    rescored_folders = {n.path.parent.parent.name for n in notes if n.where == NOTE_DIRS[1]}

    lines: list[str] = []
    current = None
    for (folder, question_id, repeat), copies in sorted(attempts.items()):
        if folder != current:
            lines += ["", folder]
            current = folder
        shown: dict[tuple[Any, ...], list[Note]] = {}
        for note in copies:
            key = tuple(
                json.dumps(note.data.get(k))
                for k in ("failed_checks", "cause_suggested", "cause_confirmed")
            )
            shown.setdefault(key, []).append(note)
        for group in shown.values():
            data = group[0].data
            extra = ""
            if len(shown) > 1:
                extra = f"  [{group[0].where} only]"
            elif folder in rescored_folders and [n.where for n in copies] == [NOTE_DIRS[0]]:
                extra = "  [original marks only, passes after re-scoring]"
            lines.append(
                f"  {question_id} r{repeat}  failed: {', '.join(data.get('failed_checks') or [])}"
                f"  suggested: {data.get('cause_suggested')}"
                f"  confirmed: {data.get('cause_confirmed') or '-'}{extra}"
            )
            lines.append(f"      {_short_line(data)}")

    todo = sum(
        1 for c in attempts.values() if any(n.data.get("cause_confirmed") is None for n in c)
    )
    lines += ["", f"{len(attempts)} failed attempts, {todo} without a confirmed cause."]
    return lines


# ---------------------------------------------------------------- change


def _new_bytes(note: Note, cause: str) -> bytes:
    """The file with only the cause_confirmed value replaced."""
    raw = note.path.read_bytes()
    found = list(_FIELD.finditer(raw))
    if len(found) != 1:
        raise LabelError(f"{note.path} must hold exactly one cause_confirmed field.")
    start, end = found[0].span(2)
    changed = raw[:start] + json.dumps(cause).encode("ascii") + raw[end:]
    # Check the result before it is written: nothing but that one field may differ.
    if json.loads(changed.decode("utf-8")) != {**note.data, "cause_confirmed": cause}:
        raise LabelError(f"{note.path} could not be changed safely.")
    return changed


def set_cause(reports_dir: Path, request: LabelRequest) -> list[str]:
    """Label the matching notes. Returns one line per file. All files change, or none."""
    folders = {p.name for p in report_folders(reports_dir)}
    if request.folder is not None and request.folder not in folders:
        raise LabelError(f"No real report folder named {request.folder}.")
    matches = [
        n
        for n in find_notes(reports_dir)
        if n.question_id == request.question_id
        and request.folder in (None, n.folder)
        and request.repeat in (None, n.repeat)
    ]
    if not matches:
        raise LabelError(f"No failure note matches {request.question_id} with these options.")

    planned: list[tuple[Note, str, bytes]] = []
    for note in matches:
        cause = request.cause or note.data.get("cause_suggested")
        if cause not in CAUSES:
            raise LabelError(f"{note.path}: the suggested cause {cause!r} is not an allowed cause.")
        planned.append((note, cause, _new_bytes(note, cause)))

    done: list[str] = []
    for note, cause, content in planned:
        note.path.write_bytes(content)
        before = note.data.get("cause_confirmed") or "-"
        done.append(f"{note.folder}/{note.where}/{note.path.name}: {before} -> {cause}")
    return done


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None, reports_dir: Path = REPORTS_DIR) -> int:
    parser = argparse.ArgumentParser(
        description="List failed attempts and confirm their causes.", allow_abbrev=False
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="show every failed attempt")
    action.add_argument("--cause", help="one of: " + ", ".join(CAUSES))
    action.add_argument("--accept-suggested", action="store_true")
    # Collected as a list, so a second --id is refused instead of silently replacing the first.
    parser.add_argument("--id", action="append", help="question id, for example U02")
    parser.add_argument("--folder", help="only this report folder")
    parser.add_argument("--repeat", type=int, help="only this repeat")
    args = parser.parse_args(argv)

    try:
        if args.list:
            if args.id or args.folder or args.repeat is not None:
                raise LabelError("--list takes no other options.")
            print("\n".join(list_lines(find_notes(reports_dir))))
            return 0
        if not args.id or len(args.id) != 1:
            raise LabelError("Give exactly one --id.")
        request = LabelRequest(
            question_id=args.id[0], cause=args.cause, folder=args.folder, repeat=args.repeat
        )
        done = set_cause(reports_dir, request)
    except ValidationError as exc:
        bad = ", ".join(sorted({str(e["loc"][0]) for e in exc.errors()}))
        print(f"Invalid value for: {bad}. Allowed causes: {', '.join(CAUSES)}", file=sys.stderr)
        return 1
    except (LabelError, OSError) as exc:
        print(f"Cannot label: {exc}", file=sys.stderr)
        return 1
    print("\n".join(done))
    print(f"Changed {len(done)} files.")
    return 0


if __name__ == "__main__":
    # Saved answers can hold characters the Windows console cannot show.
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main())
