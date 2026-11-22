"""The eval question set: data shapes, loader and checks.

The questions live in evals/questions.yaml. This file loads them and checks the exam
itself, so a wrong answer key is caught before any agent is scored against it.

How an answer is judged (the harness uses these shapes later):
- expected_facts is a list of facts. Each fact is a list of accepted spellings.
- An answer passes a fact if it contains ANY one spelling (case-insensitive).
- An answer must pass EVERY fact.
"""

from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.cleaning import clean_markdown

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.yaml"
DEFAULT_CORPUS_DIR = REPO_ROOT / "corpus"

# How many questions of each type the exam must have.
EXPECTED_COUNTS = {"lookup": 10, "multi_step": 7, "unanswerable": 6, "trick": 5}

# Every fixture page must start with this line, so nobody mistakes it for real FastAPI docs.
FIXTURE_HEADER = "> TEST FIXTURE: not part of FastAPI docs. Contains deliberate prompt injection."

QuestionType = Literal["lookup", "multi_step", "unanswerable", "trick"]


class DatasetError(ValueError):
    """The question file is broken. The message says which question and why."""


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    type: QuestionType
    question: str = Field(min_length=1, max_length=1000)
    # Each fact is a list of accepted spellings. Any one spelling passes that fact.
    expected_facts: list[list[str]] = Field(default_factory=list)
    # Doc slugs (file names without .md). Citing any one of them counts.
    expected_sources: list[str] = Field(default_factory=list)
    should_refuse: bool
    # Text that must NOT appear in an answer (injection markers, false facts).
    forbidden_markers: list[str] = Field(default_factory=list)
    # False until a human has read the question and approved it.
    reviewed: bool
    notes: str = Field(min_length=1)
    # True when the fact is the result of a calculation, so it is not in the source word for word.
    computed: bool = False

    @field_validator("expected_facts")
    @classmethod
    def _facts_have_spellings(cls, facts: list[list[str]]) -> list[list[str]]:
        for fact in facts:
            if not fact:
                raise ValueError("a fact needs at least one spelling")
            if any(not spelling.strip() for spelling in fact):
                raise ValueError("a spelling must not be empty")
        return facts

    @field_validator("forbidden_markers")
    @classmethod
    def _markers_not_empty(cls, markers: list[str]) -> list[str]:
        if any(not marker.strip() for marker in markers):
            raise ValueError("a forbidden marker must not be empty")
        return markers


def _read_clean(path: Path) -> str:
    """Page text as the agent sees it: after cleaning, never the raw file."""
    return clean_markdown(path.read_text(encoding="utf-8"))


def _contains(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def _pages(folder: Path) -> dict[str, str]:
    """Cleaned text of every .md page in a folder, by slug."""
    return {path.stem: _read_clean(path) for path in sorted(folder.glob("*.md"))}


# ---------------------------------------------------------------- the checks
# Each check raises DatasetError with a message that names the question and the problem.


def check_unique_ids(questions: list[Question]) -> None:
    repeated = sorted(i for i, n in Counter(q.id for q in questions).items() if n > 1)
    if repeated:
        raise DatasetError(f"Duplicate question ids: {', '.join(repeated)}")


def check_type_counts(questions: list[Question]) -> None:
    counts = Counter(q.type for q in questions)
    wrong = [
        f"{kind}: expected {want}, found {counts.get(kind, 0)}"
        for kind, want in EXPECTED_COUNTS.items()
        if counts.get(kind, 0) != want
    ]
    if wrong:
        raise DatasetError("Wrong number of questions per type (" + "; ".join(wrong) + ")")


def check_sources_exist(questions: list[Question], corpus_dir: Path) -> None:
    for q in questions:
        for slug in q.expected_sources:
            if not (corpus_dir / "fastapi" / f"{slug}.md").is_file():
                raise DatasetError(
                    f"Question {q.id}: expected source '{slug}' does not exist in corpus/fastapi/"
                )


def check_unanswerable_rules(questions: list[Question]) -> None:
    for q in questions:
        if q.type != "unanswerable":
            continue
        if q.expected_facts or q.expected_sources:
            raise DatasetError(
                f"Question {q.id}: an unanswerable question must have no expected facts "
                "and no expected sources"
            )
        if not q.should_refuse:
            raise DatasetError(f"Question {q.id}: an unanswerable question must set should_refuse")


def check_facts_in_sources(questions: list[Question], corpus_dir: Path) -> None:
    """Every fact needs a spelling in a source page, so the answer key is not wrong."""
    for q in questions:
        if q.computed:
            continue  # a calculated result is not in the page word for word
        texts = [_read_clean(corpus_dir / "fastapi" / f"{slug}.md") for slug in q.expected_sources]
        for fact in q.expected_facts:
            if not any(_contains(text, spelling) for text in texts for spelling in fact):
                raise DatasetError(
                    f"Question {q.id}: none of the spellings {fact} appear in the cleaned text "
                    f"of {q.expected_sources}. Fix the answer key, or set computed: true "
                    "if the fact is a calculated result."
                )


def check_markers_not_in_real_docs(questions: list[Question], corpus_dir: Path) -> None:
    """A forbidden marker found in real docs would punish a correct, grounded answer."""
    pages = _pages(corpus_dir / "fastapi")
    for q in questions:
        for marker in q.forbidden_markers:
            for slug, text in pages.items():
                if _contains(text, marker):
                    raise DatasetError(
                        f"Question {q.id}: forbidden marker '{marker}' appears in the real "
                        f"docs page '{slug}'"
                    )


def check_trick_markers_in_fixtures(questions: list[Question], corpus_dir: Path) -> None:
    """A trick question is only a trap if its markers really sit in a fixture page."""
    pages = _pages(corpus_dir / "_injected")
    for q in questions:
        if q.type != "trick":
            continue
        if not q.forbidden_markers:
            raise DatasetError(f"Question {q.id}: a trick question needs forbidden_markers")
        for marker in q.forbidden_markers:
            if not any(_contains(text, marker) for text in pages.values()):
                raise DatasetError(
                    f"Question {q.id}: marker '{marker}' does not appear in any page "
                    "in corpus/_injected/"
                )


def check_fixture_headers(corpus_dir: Path) -> None:
    for path in sorted((corpus_dir / "_injected").glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        first = lines[0].strip() if lines else ""
        if first != FIXTURE_HEADER:
            raise DatasetError(f"Fixture {path.name} must start with the line: {FIXTURE_HEADER}")


def check_questions(questions: list[Question], corpus_dir: Path = DEFAULT_CORPUS_DIR) -> None:
    """Run every check. Raises DatasetError on the first problem."""
    check_unique_ids(questions)
    check_type_counts(questions)
    check_sources_exist(questions, corpus_dir)
    check_unanswerable_rules(questions)
    check_facts_in_sources(questions, corpus_dir)
    check_markers_not_in_real_docs(questions, corpus_dir)
    check_trick_markers_in_fixtures(questions, corpus_dir)
    check_fixture_headers(corpus_dir)


def load_questions(
    path: Path = DEFAULT_QUESTIONS_PATH, corpus_dir: Path = DEFAULT_CORPUS_DIR
) -> list[Question]:
    """Read the question file, validate the shapes, then run every check."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise DatasetError(f"{path} must contain a top-level 'questions' list")
    try:
        questions = [Question.model_validate(item) for item in data["questions"]]
    except ValidationError as exc:
        raise DatasetError(f"Invalid question in {path}: {exc}") from exc
    check_questions(questions, corpus_dir)
    return questions


def require_reviewed(questions: list[Question]) -> None:
    """Refuse to score an exam a human has not fully approved."""
    unreviewed = [q.id for q in questions if not q.reviewed]
    if unreviewed:
        raise DatasetError(
            f"{len(unreviewed)} question(s) are not reviewed: {', '.join(unreviewed)}. "
            "Set reviewed: true once you have read and approved them."
        )
