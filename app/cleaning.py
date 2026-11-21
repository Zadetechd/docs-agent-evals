"""Clean FastAPI markdown pages before they are cut into chunks.

The docs contain markup that is useful for building the website but is noise for
search: include lines, HTML tags, heading anchors and "///" box fences. We remove
that noise and keep the readable text.

Fenced code blocks are never changed, because code can legally contain things that
look like noise (for example `List[int]`, `a < b`, or a `{* ... *}` line).
"""

import re

# A line that only pulls in an example file, like: {* ../../docs_src/x.py hl[2] *}
_INCLUDE_LINE = re.compile(r"^\s*\{\*.*\*\}\s*$")

# A "///" line opens or closes a note box, like "/// note | Title" or just "///".
_BOX_FENCE_LINE = re.compile(r"^\s*///")

# A heading line starts with 1 to 6 "#" characters followed by a space.
_HEADING_LINE = re.compile(r"^\s{0,3}#{1,6}\s")

# The anchor id at the very end of a heading, like "{ #cors }".
_HEADING_ANCHOR = re.compile(r"\s*\{\s*#[\w\-]+\s*\}\s*$")

# Only real tag shapes: "<name ...>", "</name>" or "<name/>", plus HTML comments.
# A bare "<" as in "a < b" has no letter right after it, so it does not match.
# Quoted attribute values may contain ">" so they are matched as a unit.
_HTML_TAG = re.compile(
    r"<!--.*?-->"
    r"|</?[A-Za-z][A-Za-z0-9-]*(?:\s+(?:[^<>\"']|\"[^\"]*\"|'[^']*')*)?/?>"
)

# Inline code spans in backticks. We leave their content alone, so documentation
# that talks ABOUT a tag (like `<abbr>`) keeps it.
_INLINE_CODE = re.compile(r"(`+[^`\n]*`+)")

# A fence line for code blocks: ``` or ~~~ (with optional indent).
_CODE_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def _strip_html(line: str) -> str:
    """Remove HTML tags from one line, skipping inline code spans."""
    parts = _INLINE_CODE.split(line)
    # Odd positions are the inline code spans captured by the split.
    for i in range(0, len(parts), 2):
        previous = None
        # Repeat until stable, so removing one tag can never leave a new one
        # behind. This keeps the function idempotent.
        while previous != parts[i]:
            previous = parts[i]
            parts[i] = _HTML_TAG.sub("", parts[i])
    return "".join(parts)


def _clean_line(line: str) -> str | None:
    """Clean one line outside code blocks. Return None to drop the whole line."""
    if _INCLUDE_LINE.match(line) or _BOX_FENCE_LINE.match(line):
        return None

    cleaned = _strip_html(line)
    if _HEADING_LINE.match(cleaned):
        cleaned = _HEADING_ANCHOR.sub("", cleaned)

    # A line that held only tags would be left as spaces. Make it truly empty so
    # the blank line rule below treats it the same way every time.
    if cleaned != line and not cleaned.strip():
        return ""
    return cleaned


def clean_markdown(text: str) -> str:
    """Return the page text without website-only markup. Safe to run twice."""
    # Windows line endings would make the line rules miss, so normalise first.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Pass 1: apply the line rules, remembering which lines are inside code.
    lines: list[tuple[str, bool]] = []
    fence_marker: str | None = None
    for line in text.split("\n"):
        match = _CODE_FENCE.match(line)
        if fence_marker is None:
            if match:
                fence_marker = match.group(1)[0] * 3
                lines.append((line, True))
                continue
            cleaned = _clean_line(line)
            if cleaned is not None:
                lines.append((cleaned, False))
        else:
            lines.append((line, True))
            # The block closes on a fence made of the same character.
            if match and match.group(1).startswith(fence_marker):
                fence_marker = None

    # Pass 2: collapse runs of 3 or more blank lines into one. Blank lines inside
    # code blocks are part of the code, so they are never counted.
    result: list[str] = []
    run: list[str] = []
    for line, in_code in lines:
        if not in_code and not line.strip():
            run.append(line)
            continue
        result.extend(run if len(run) < 3 else [""])
        run = []
        result.append(line)
    result.extend(run if len(run) < 3 else [""])

    return "\n".join(result)
