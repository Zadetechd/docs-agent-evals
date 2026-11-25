"""A fake model for tests and offline runs. No network, no key.

With a script it replays prepared replies in order. Without one it follows a
simple default: search with the question, then answer citing the first document
found (or refuse if there was none).
"""

import re

from app.providers.base import Message, ProviderError, ProviderReply, ToolCall, ToolSpec
from app.schemas import Citation, FinalAnswer

# The tool result format puts each chunk in a tag like <document id="7" slug="tutorial_cors">.
_DOCUMENT_RE = re.compile(r'<document id="(\d+)" slug="([a-z0-9_-]+)"')

# Fixed counts so tests and cost maths are predictable.
MOCK_INPUT_TOKENS = 10
MOCK_OUTPUT_TOKENS = 5


class MockProvider:
    name = "mock"
    model = "mock"

    def __init__(self, script: list[ProviderReply | Exception] | None = None) -> None:
        self._script = list(script) if script is not None else None
        self._position = 0

    def next_step(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ProviderReply:
        if self._script is not None:
            return self._next_scripted()
        return self._default_step(messages, tools)

    def _next_scripted(self) -> ProviderReply:
        assert self._script is not None
        if self._position >= len(self._script):
            raise ProviderError("Mock script is used up.")
        item = self._script[self._position]
        self._position += 1
        if isinstance(item, Exception):
            raise item
        return item

    def _reply(self, **kwargs) -> ProviderReply:
        return ProviderReply(
            input_tokens=MOCK_INPUT_TOKENS, output_tokens=MOCK_OUTPUT_TOKENS, **kwargs
        )

    def _default_step(self, messages: list[Message], tools: list[ToolSpec]) -> ProviderReply:
        tool_messages = [m for m in messages if m["role"] == "tool"]
        if not tool_messages and tools:
            first_user = next((m for m in messages if m["role"] == "user"), None)
            question = first_user["text"] if first_user else ""
            return self._reply(tool_call=ToolCall(name="search_docs", args={"query": question}))

        match = _DOCUMENT_RE.search(tool_messages[-1]["text"]) if tool_messages else None
        if match is None:
            final = FinalAnswer(
                answer="I could not find this in the documentation.",
                citations=[],
                refused=True,
                confidence="low",
            )
        else:
            final = FinalAnswer(
                answer="Mock answer based on the first document found.",
                citations=[Citation(doc_slug=match.group(2), chunk_id=int(match.group(1)))],
                refused=False,
                confidence="medium",
            )
        return self._reply(text=final.model_dump_json())
