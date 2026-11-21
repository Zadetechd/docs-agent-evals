"""Cut a cleaned markdown page into chunks that are good for search.

Rules in plain words:
- A page is first split into sections at `#`, `##` and `###` headings. A chunk never
  crosses a section border, so its heading always describes all of its text.
- `####` and deeper headings stay as normal text inside their section.
- Lines inside fenced code blocks are never headings (a `# comment` in Python code
  is not a title).
- A long section is cut into overlapping windows of words. The overlap means a
  sentence that falls on a cut is still whole in at least one chunk.
"""

import re
from dataclasses import dataclass

# Only levels 1 to 3. The "(?!#)" stops "####" from matching as level 3.
_HEADING_LINE = re.compile(r"^ {0,3}#{1,3}(?!#)[ \t]+(.*?)\s*$")

# A fence line for code blocks: ``` or ~~~ (with optional indent).
_FENCE_LINE = re.compile(r"^\s*(`{3,}|~{3,})")

_WORD = re.compile(r"\S+")

# The database refuses content longer than this (CHECK constraint in schema.sql).
MAX_CONTENT_CHARS = 20000
MAX_HEADING_CHARS = 300


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    heading: str | None
    content: str
    word_count: int


def _split_sections(text: str) -> list[tuple[str | None, str]]:
    """Return (heading, body) pairs. Heading is None for text before the first one."""
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    fence: str | None = None  # the opening fence characters while inside a code block

    for line in text.splitlines():
        fence_match = _FENCE_LINE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                # Only a fence of the same kind and at least as long closes the block.
                fence = None
        elif fence is None:
            heading_match = _HEADING_LINE.match(line)
            if heading_match:
                sections.append((heading_match.group(1)[:MAX_HEADING_CHARS], []))
                continue
        sections[-1][1].append(line)

    return [(heading, "\n".join(lines)) for heading, lines in sections]


def _cap_length(content: str) -> list[str]:
    """Split content that is over the database limit, so no piece is too long."""
    if len(content) <= MAX_CONTENT_CHARS:
        return [content]
    words = list(_WORD.finditer(content))
    if len(words) < 2:
        # One giant "word" with no spaces: all we can do is cut it by characters.
        return [
            content[i : i + MAX_CONTENT_CHARS] for i in range(0, len(content), MAX_CONTENT_CHARS)
        ]
    middle = words[len(words) // 2].start()
    return _cap_length(content[:middle].strip()) + _cap_length(content[middle:].strip())


def _windows(body: str, size_words: int, overlap_words: int) -> list[tuple[str, int]]:
    """Cut one section body into (content, word_count) windows."""
    words = list(_WORD.finditer(body))
    total = len(words)
    if total == 0:
        return []

    step = size_words - overlap_words
    result: list[tuple[str, int]] = []
    start = 0
    while True:
        end = min(start + size_words, total)
        # Slice the original text between the first and last word of the window, so
        # line breaks and code indentation are kept exactly as they were.
        piece = body[words[start].start() : words[end - 1].end()]
        for part in _cap_length(piece):
            result.append((part, len(part.split())))
        if end == total:
            # Stop here. Another window would hold only words we already emitted.
            break
        start += step
    return result


def chunk_document(text: str, size_words: int, overlap_words: int) -> list[Chunk]:
    """Cut already-cleaned markdown into chunks. See the module docstring for the rules."""
    if size_words < 1:
        raise ValueError("size_words must be at least 1")
    if not 0 <= overlap_words < size_words:
        raise ValueError("overlap_words must be at least 0 and smaller than size_words")

    chunks: list[Chunk] = []
    for heading, body in _split_sections(text):
        for content, word_count in _windows(body, size_words, overlap_words):
            chunks.append(Chunk(len(chunks), heading, content, word_count))
    return chunks
