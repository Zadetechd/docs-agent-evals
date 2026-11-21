from pathlib import Path

import pytest

from app.chunking import MAX_CONTENT_CHARS, MAX_HEADING_CHARS, chunk_document
from app.cleaning import clean_markdown

CORPUS = Path(__file__).resolve().parent.parent / "corpus" / "fastapi"


def _numbers(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_never_mixes_sections():
    text = "# A\n\nalpha one\n\n## B\n\nbeta two\n\n### C\n\ngamma three\n"
    chunks = chunk_document(text, 100, 10)
    assert [c.heading for c in chunks] == ["A", "B", "C"]
    assert "beta" not in chunks[0].content and "gamma" not in chunks[1].content
    # Four hashes is body text, not a new section.
    deep = chunk_document("## B\n\ntext\n\n#### Deep\n\nmore\n", 100, 10)
    assert len(deep) == 1 and "#### Deep" in deep[0].content


def test_long_section_windows_overlap_correctly():
    text = "## Long\n\n" + _numbers(25) + "\n"
    chunks = chunk_document(text, 10, 3)
    words = [c.content.split() for c in chunks]
    assert words[0] == [f"w{i}" for i in range(0, 10)]
    assert words[1] == [f"w{i}" for i in range(7, 17)]
    assert words[2] == [f"w{i}" for i in range(14, 24)]
    assert words[3] == [f"w{i}" for i in range(21, 25)]
    assert all(c.heading == "Long" for c in chunks)
    assert [c.word_count for c in chunks] == [10, 10, 10, 4]


def test_short_section_single_chunk():
    chunks = chunk_document("## Short\n\nA few words here.\n", 600, 60)
    assert len(chunks) == 1
    assert chunks[0].content == "A few words here."
    assert chunks[0].word_count == 4


def test_chunk_index_contiguous():
    text = "pre\n\n# A\n\n" + _numbers(30) + "\n\n## B\n\n" + _numbers(30) + "\n"
    chunks = chunk_document(text, 10, 2)
    assert len(chunks) > 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_hash_comment_in_code_block_is_not_heading():
    text = "## Real\n\n```python\n# not a heading\nx = 1\n```\n\n~~~\n## also not\n~~~\n\nafter\n"
    chunks = chunk_document(text, 100, 10)
    assert len(chunks) == 1
    assert chunks[0].heading == "Real"
    assert "# not a heading\nx = 1" in chunks[0].content
    assert "## also not" in chunks[0].content
    # A heading after the closed fences is a heading again.
    more = chunk_document(text + "\n## Next\n\nbody\n", 100, 10)
    assert [c.heading for c in more] == ["Real", "Next"]


def test_preamble_has_no_heading():
    chunks = chunk_document("Intro text.\n\n# Title\n\nBody.\n", 100, 10)
    assert chunks[0].heading is None
    assert chunks[0].content == "Intro text."
    assert chunks[1].heading == "Title"


def test_invalid_size_or_overlap_raises():
    for size, overlap in [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)]:
        with pytest.raises(ValueError):
            chunk_document("text", size, overlap)


def test_no_tiny_overlap_only_tail():
    # 15 words, size 10, overlap 5: the first window ends at word 10, the second
    # at word 15 (the end). A third window would hold only words already emitted.
    chunks = chunk_document(_numbers(15), 10, 5)
    assert [c.content.split()[0] for c in chunks] == ["w0", "w5"]
    # Exactly 10 words: one window, no extra overlap-only chunk.
    assert len(chunk_document(_numbers(10), 10, 5)) == 1
    # Every chunk after the first brings at least one new word.
    seen = 0
    for c in chunks:
        last = int(c.content.split()[-1][1:])
        assert last + 1 > seen
        seen = last + 1


def test_empty_text_gives_no_chunks():
    assert chunk_document("", 10, 2) == []
    assert chunk_document("\n\n  \n", 10, 2) == []
    # A heading with no body has nothing to search, so it is skipped.
    assert chunk_document("# Only heading\n", 10, 2) == []


def test_keeps_line_breaks_and_caps_length():
    chunks = chunk_document("## C\n\nline one\nline two\n    indented\n", 100, 10)
    assert chunks[0].content == "line one\nline two\n    indented"
    huge = chunk_document("x" * (MAX_CONTENT_CHARS * 2 + 5), 600, 60)
    assert len(huge) == 3
    assert all(len(c.content) <= MAX_CONTENT_CHARS for c in huge)
    long_heading = chunk_document("# " + "h" * 500 + "\n\nbody\n", 10, 1)
    assert len(long_heading[0].heading) == MAX_HEADING_CHARS


def test_every_corpus_page_chunks_cleanly():
    pages = sorted(CORPUS.glob("*.md"))
    assert pages
    for page in pages:
        cleaned = clean_markdown(page.read_text(encoding="utf-8"))
        chunks = chunk_document(cleaned, 600, 60)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks))), page.name
        for c in chunks:
            assert c.content.strip(), page.name
            assert len(c.content) <= MAX_CONTENT_CHARS, page.name
            assert c.heading is None or len(c.heading) <= MAX_HEADING_CHARS, page.name
