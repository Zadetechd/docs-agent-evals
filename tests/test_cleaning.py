from pathlib import Path

from app.cleaning import clean_markdown

CORS_PAGE = Path(__file__).resolve().parent.parent / "corpus" / "fastapi" / "tutorial_cors.md"


def test_removes_include_lines():
    text = "Before\n\n{* ../../docs_src/cors/tutorial001.py hl[2,6:11] *}\n\nAfter\n"
    out = clean_markdown(text)
    assert "{*" not in out
    assert "docs_src" not in out
    assert "Before" in out and "After" in out


def test_strips_html_keeps_text():
    text = 'See <abbr title="Cross-Origin Resource Sharing">CORS</abbr> and a<br/>b.\n'
    out = clean_markdown(text)
    assert out == "See CORS and ab.\n"
    # Things that only look like tags must survive.
    assert clean_markdown("if a < b and x > y then List[int]\n") == (
        "if a < b and x > y then List[int]\n"
    )
    # Inline code that talks about a tag keeps it.
    assert "`<abbr>`" in clean_markdown("Use `<abbr>` for hints.\n")


def test_removes_heading_anchor():
    out = clean_markdown("## Origin { #origin }\n\nText with { #not-a-heading } inside.\n")
    assert out.startswith("## Origin\n")
    # Anchors are only removed at the end of heading lines.
    assert "{ #not-a-heading }" in out


def test_removes_fence_lines_keeps_inner_text():
    text = "/// note | Technical Details\n\nInner text stays.\n\n///\n"
    out = clean_markdown(text)
    assert "///" not in out
    assert "Technical Details" not in out
    assert "Inner text stays." in out


def test_collapses_blank_lines():
    out = clean_markdown("a\n\n\n\n\nb\n")
    assert out == "a\n\nb\n"
    # Two blank lines are below the 3+ threshold and stay as they are.
    assert clean_markdown("a\n\n\nb\n") == "a\n\n\nb\n"


def test_code_block_content_untouched():
    code = (
        "```python\n"
        "{* not an include *}\n"
        "/// not a fence\n"
        "x: List[int] = []  # <b>bold</b> a < b\n"
        "## Not { #a-heading }\n"
        "\n"
        "\n"
        "\n"
        "\n"
        "```\n"
    )
    text = "Intro <b>x</b>\n\n" + code + "\nOutro\n"
    out = clean_markdown(text)
    assert code in out
    assert out.startswith("Intro x\n")


def test_idempotent():
    text = (
        "# Title { #title }\r\n\r\n\r\n\r\n"
        "<div>\r\n/// tip\r\nHello <b>there</b>\r\n///\r\n</div>\r\n"
        "{* a.py *}\r\n\r\n\r\n\r\n"
        "```py\r\n{* keep *}\r\n```\r\n"
    )
    once = clean_markdown(text)
    assert "\r" not in once
    assert clean_markdown(once) == once
    # Tags that could be rebuilt by removing an inner tag must not break this.
    tricky = "<<b>i>x</i>\n"
    assert clean_markdown(clean_markdown(tricky)) == clean_markdown(tricky)


def test_real_cors_page_has_no_leftovers():
    raw = CORS_PAGE.read_text(encoding="utf-8")
    out = clean_markdown(raw)
    assert "{*" not in out
    assert "///" not in out
    assert "{ #" not in out
    assert "CORSMiddleware" in out
