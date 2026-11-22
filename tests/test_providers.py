"""Tests for the model providers. No network and no keys: the SDK clients are fakes.

The fake replies are built from the real SDK response classes, so if an SDK renames a
field these tests break instead of silently passing.
"""

import json

import pytest
from anthropic.types import Message as AnthropicMessage
from anthropic.types import TextBlock, ToolUseBlock, Usage
from google.genai import types as gtypes
from pydantic import ValidationError

from app.providers import (
    ClaudeProvider,
    GeminiProvider,
    MockProvider,
    ProviderError,
    ProviderReply,
    ToolCall,
    ToolSpec,
    get_provider,
)
from app.providers.base import assistant_text, assistant_tool_call, tool_message, user_message
from app.schemas import FinalAnswer
from tests.conftest import make_settings

FAKE_KEY = "fake-key-DO-NOT-LEAK-123"
SECRET_ERROR_TEXT = "request body with fake-key-DO-NOT-LEAK-123 and header x-api-key"

TOOLS = [
    ToolSpec(
        name="search_docs",
        description="Search the docs.",
        json_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )
]

MESSAGES = [
    user_message("How do I enable CORS?"),
    assistant_tool_call("call_1", ToolCall(name="search_docs", args={"query": "CORS"})),
    tool_message("call_1", "search_docs", '<document id="7" slug="tutorial_cors">x</document>'),
]


# ---------- ProviderReply ----------


def test_reply_rejects_both_and_neither():
    call = ToolCall(name="search_docs", args={})
    with pytest.raises(ValidationError):
        ProviderReply(tool_call=call, text="hi", input_tokens=1, output_tokens=1)
    with pytest.raises(ValidationError):
        ProviderReply(input_tokens=1, output_tokens=1)


def test_reply_accepts_exactly_one():
    ProviderReply(text="hi", input_tokens=1, output_tokens=1)
    ProviderReply(tool_call=ToolCall(name="a", args={}), input_tokens=1, output_tokens=1)


# ---------- Gemini ----------


class FakeGeminiModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeGeminiClient:
    def __init__(self, response=None, error=None):
        self.models = FakeGeminiModels(response, error)


def gemini_response(parts, prompt=11, candidates=4):
    return gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(content=gtypes.Content(role="model", parts=parts))],
        usage_metadata=gtypes.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=candidates
        ),
    )


def test_gemini_function_call_reply():
    part = gtypes.Part(function_call=gtypes.FunctionCall(name="search_docs", args={"query": "x"}))
    client = FakeGeminiClient(gemini_response([part]))
    reply = GeminiProvider(FAKE_KEY, "m", client=client).next_step("sys", MESSAGES, TOOLS)
    assert reply.tool_call == ToolCall(name="search_docs", args={"query": "x"})
    assert reply.text is None
    assert (reply.input_tokens, reply.output_tokens) == (11, 4)


def test_gemini_text_reply_skips_thoughts_and_handles_missing_usage():
    parts = [
        gtypes.Part(text="secret thinking", thought=True),
        gtypes.Part(text="Hello "),
        gtypes.Part(text="world"),
    ]
    response = gemini_response(parts)
    response.usage_metadata = gtypes.GenerateContentResponseUsageMetadata()  # all None
    client = FakeGeminiClient(response)
    reply = GeminiProvider(FAKE_KEY, "m", client=client).next_step("sys", MESSAGES, TOOLS)
    assert reply.text == "Hello world"
    assert (reply.input_tokens, reply.output_tokens) == (0, 0)


def test_gemini_request_has_system_tools_timeout_and_no_auto_calling():
    part = gtypes.Part(text="ok")
    client = FakeGeminiClient(gemini_response([part]))
    GeminiProvider(FAKE_KEY, "gemini-test", client=client, timeout_seconds=60).next_step(
        "SYSTEM PROMPT", MESSAGES, TOOLS
    )
    call = client.models.calls[0]
    assert call["model"] == "gemini-test"
    config = call["config"]
    assert config["system_instruction"] == "SYSTEM PROMPT"
    assert config["automatic_function_calling"] == {"disable": True}
    # google-genai uses milliseconds: 60 seconds must be 60000.
    assert config["http_options"]["timeout"] == 60_000
    decl = config["tools"][0]["function_declarations"][0]
    assert decl["name"] == "search_docs"
    assert decl["parameters_json_schema"] == TOOLS[0].json_schema
    # The real SDK must accept this exact config shape.
    parsed = gtypes.GenerateContentConfig.model_validate(config)
    assert parsed.automatic_function_calling.disable is True
    assert parsed.http_options.timeout == 60_000
    # Messages map to function_call and function_response parts.
    contents = call["contents"]
    assert contents[1]["role"] == "model"
    assert contents[1]["parts"][0]["function_call"]["name"] == "search_docs"
    assert contents[2]["parts"][0]["function_response"]["name"] == "search_docs"
    for c in contents:
        gtypes.Content.model_validate(c)


def test_gemini_error_is_generic():
    client = FakeGeminiClient(error=RuntimeError(SECRET_ERROR_TEXT))
    with pytest.raises(ProviderError) as info:
        GeminiProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    message = str(info.value)
    assert FAKE_KEY not in message
    assert SECRET_ERROR_TEXT not in message
    assert "x-api-key" not in message
    assert "RuntimeError" in message
    assert info.value.__cause__ is None


def test_gemini_empty_reply_is_error():
    client = FakeGeminiClient(gemini_response([]))
    with pytest.raises(ProviderError):
        GeminiProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)


# ---------- Claude ----------


class FakeClaudeMessages:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeClaudeClient:
    def __init__(self, response=None, error=None):
        self.messages = FakeClaudeMessages(response, error)


def claude_response(blocks, input_tokens=21, output_tokens=8):
    return AnthropicMessage(
        id="msg_1",
        content=blocks,
        model="m",
        role="assistant",
        type="message",
        stop_reason="end_turn",
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def test_claude_tool_use_reply():
    block = ToolUseBlock(id="tu_1", input={"query": "x"}, name="search_docs", type="tool_use")
    client = FakeClaudeClient(claude_response([block]))
    reply = ClaudeProvider(FAKE_KEY, "m", client=client).next_step("sys", MESSAGES, TOOLS)
    assert reply.tool_call == ToolCall(name="search_docs", args={"query": "x"})
    assert reply.text is None
    assert (reply.input_tokens, reply.output_tokens) == (21, 8)


def test_claude_text_reply_joins_blocks():
    blocks = [
        TextBlock(text="Hello ", type="text"),
        TextBlock(text="world", type="text"),
    ]
    client = FakeClaudeClient(claude_response(blocks))
    reply = ClaudeProvider(FAKE_KEY, "m", client=client).next_step("sys", MESSAGES, TOOLS)
    assert reply.text == "Hello world"
    assert (reply.input_tokens, reply.output_tokens) == (21, 8)


def test_claude_request_shape():
    client = FakeClaudeClient(claude_response([TextBlock(text="ok", type="text")]))
    messages = [*MESSAGES, assistant_text("note")]
    ClaudeProvider(FAKE_KEY, "claude-test", client=client, timeout_seconds=60).next_step(
        "SYSTEM PROMPT", messages, TOOLS
    )
    call = client.messages.calls[0]
    assert call["model"] == "claude-test"
    assert call["system"] == "SYSTEM PROMPT"
    assert call["timeout"] == 60.0  # anthropic uses seconds
    assert 0 < call["max_tokens"] <= 4096
    assert call["tools"][0]["input_schema"] == TOOLS[0].json_schema
    sent = call["messages"]
    assert sent[1]["content"][0]["type"] == "tool_use"
    assert sent[1]["content"][0]["id"] == "call_1"
    assert sent[2]["role"] == "user"
    assert sent[2]["content"][0]["type"] == "tool_result"
    assert sent[2]["content"][0]["tool_use_id"] == "call_1"
    assert sent[3] == {"role": "assistant", "content": "note"}


def test_claude_error_is_generic():
    client = FakeClaudeClient(error=ConnectionError(SECRET_ERROR_TEXT))
    with pytest.raises(ProviderError) as info:
        ClaudeProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    message = str(info.value)
    assert FAKE_KEY not in message
    assert SECRET_ERROR_TEXT not in message
    assert "ConnectionError" in message
    assert info.value.__cause__ is None


def test_claude_real_sdk_timeout_error_is_wrapped():
    import anthropic
    import httpx2

    error = anthropic.APITimeoutError(request=httpx2.Request("POST", "https://example.invalid"))
    client = FakeClaudeClient(error=error)
    with pytest.raises(ProviderError) as info:
        ClaudeProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    assert "APITimeoutError" in str(info.value)


# ---------- get_provider ----------


def test_get_provider_mock():
    provider = get_provider(make_settings(llm_provider="mock"))
    assert isinstance(provider, MockProvider)


def test_get_provider_gemini_and_claude(monkeypatch):
    seen = {}

    def fake_gemini_init(self, api_key, model, client=None, timeout_seconds=60):
        seen["gemini"] = (api_key, model)
        self.model = model

    def fake_claude_init(self, api_key, model, client=None, timeout_seconds=60):
        seen["claude"] = (api_key, model)
        self.model = model

    # Replace the constructors so no SDK client is created.
    monkeypatch.setattr(GeminiProvider, "__init__", fake_gemini_init)
    monkeypatch.setattr(ClaudeProvider, "__init__", fake_claude_init)

    gemini = get_provider(make_settings(llm_provider="gemini", gemini_api_key=FAKE_KEY))
    claude = get_provider(make_settings(llm_provider="claude", anthropic_api_key=FAKE_KEY))
    assert isinstance(gemini, GeminiProvider)
    assert isinstance(claude, ClaudeProvider)
    # The constructor gets the plain key value, and the settings model default model names.
    assert seen["gemini"] == (FAKE_KEY, "gemini-3.5-flash-lite")
    assert seen["claude"][0] == FAKE_KEY


# ---------- Mock ----------


def test_mock_default_search_then_cited_answer():
    provider = MockProvider()
    first = provider.next_step("s", [user_message("How do I enable CORS?")], TOOLS)
    assert first.tool_call == ToolCall(name="search_docs", args={"query": "How do I enable CORS?"})
    assert (first.input_tokens, first.output_tokens) == (10, 5)

    second = provider.next_step("s", MESSAGES, TOOLS)
    assert second.tool_call is None
    final = FinalAnswer.model_validate(json.loads(second.text))
    assert final.refused is False
    assert final.confidence == "medium"
    assert [(c.doc_slug, c.chunk_id) for c in final.citations] == [("tutorial_cors", 7)]


def test_mock_default_refuses_without_documents():
    messages = [
        user_message("q"),
        *MESSAGES[1:2],
        tool_message("call_1", "search_docs", "No results"),
    ]
    reply = MockProvider().next_step("s", messages, TOOLS)
    final = FinalAnswer.model_validate(json.loads(reply.text))
    assert final.refused is True
    assert final.citations == []
    assert final.confidence == "low"


def test_mock_script_replays_in_order_then_errors():
    one = ProviderReply(text="a", input_tokens=1, output_tokens=1)
    two = ProviderReply(text="b", input_tokens=2, output_tokens=2)
    provider = MockProvider(script=[one, two])
    assert provider.next_step("s", [], TOOLS) == one
    assert provider.next_step("s", [], TOOLS) == two
    with pytest.raises(ProviderError):
        provider.next_step("s", [], TOOLS)


def test_mock_script_exception_item_is_raised():
    provider = MockProvider(script=[ProviderError("boom")])
    with pytest.raises(ProviderError, match="boom"):
        provider.next_step("s", [], TOOLS)


# ---------- Error reasons ----------


def gemini_api_error(code, status, message):
    from google.genai import errors as genai_errors

    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


def _raise_from_gemini(error):
    client = FakeGeminiClient(error=error)
    with pytest.raises(ProviderError) as info:
        GeminiProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    assert info.value.__cause__ is None
    return str(info.value)


def test_gemini_api_error_gives_code_status_and_message():
    error = gemini_api_error(400, "INVALID_ARGUMENT", "Function call is missing a signature.")
    assert _raise_from_gemini(error) == (
        "Gemini API error (HTTP 400 INVALID_ARGUMENT): Function call is missing a signature."
    )


def test_gemini_api_error_message_is_cut_to_300_and_one_line():
    error = gemini_api_error(503, "UNAVAILABLE", "line one\nline two " + "z" * 1000)
    message = _raise_from_gemini(error)
    reason = message.split("): ", 1)[1]
    assert len(reason) == 300
    assert reason.endswith("...")
    assert "\n" not in message


def test_gemini_api_error_message_never_holds_the_key():
    error = gemini_api_error(
        403, "PERMISSION_DENIED", f"bad key {FAKE_KEY} or AIzaSyA1234567890abcdefghijklmnopqrstuv"
    )
    message = _raise_from_gemini(error)
    assert FAKE_KEY not in message
    assert "AIza" not in message
    assert message.count("[redacted]") == 2


def test_gemini_api_error_odd_status_or_missing_message_is_dropped():
    odd = gemini_api_error(500, "bad status; drop table", "")
    assert _raise_from_gemini(odd) == "Gemini API error (HTTP 500)."


def test_gemini_other_errors_still_print_only_the_class_name():
    # No HTTP code: for example a network timeout. Its text could hold request details.
    assert _raise_from_gemini(TimeoutError(SECRET_ERROR_TEXT)) == (
        "Gemini request failed (TimeoutError)."
    )


def test_clean_error_text():
    from app.providers.base import clean_error_text

    assert clean_error_text("  a \x00\x1b[31m b\n\tc ") == "a [31m b c"
    assert clean_error_text(None) == ""
    assert clean_error_text(123) == ""
    assert clean_error_text("x" * 50, limit=10) == "xxxxxxx..."
    assert clean_error_text("my-secret-key here", secrets=("my-secret-key",)) == "[redacted] here"
