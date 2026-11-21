"""Check that cleaning works on every real corpus file.

Cleaning should remove FastAPI doc markup (include lines, HTML, anchors, "///" blocks)
from normal text. Code blocks are allowed to keep such text, so we skip them.
"""

import re
from pathlib import Path

import pytest

from app.cleaning import clean_markdown

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus" / "fastapi"
FILES = sorted(CORPUS_DIR.glob("*.md"))

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(\s[^<>]*)?/?>")


def text_outside_code_blocks(text: str) -> list[str]:
    """Return the lines that are not inside a fenced code block (``` or ~~~)."""
    lines: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        m = _FENCE_RE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
                continue
            lines.append(line)
        elif m and m.group(1) == fence:
            fence = None
    return lines


def test_corpus_files_found():
    assert FILES, "no corpus files found"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_cleaned_corpus_file(path):
    cleaned = clean_markdown(path.read_text(encoding="utf-8"))
    assert cleaned.strip()
    for line in text_outside_code_blocks(cleaned):
        assert not line.lstrip().startswith("{*"), f"include line: {line!r}"
        assert not line.lstrip().startswith("///"), f"/// line: {line!r}"
        assert "{ #" not in line, f"anchor: {line!r}"
        no_inline = _INLINE_CODE_RE.sub("", line)
        assert not _TAG_RE.search(no_inline), f"html tag: {line!r}"
