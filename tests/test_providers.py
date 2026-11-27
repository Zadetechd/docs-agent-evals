"""Tests for the model providers. No network and no keys: the SDK clients are fakes.

The fake replies are built from the real SDK response classes, so if an SDK renames a
field these tests break instead of silently passing.
"""

import json

import httpx
import httpx2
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
from app.providers.base import (
    EmptyReplyError,
    ProviderClientError,
    assistant_text,
    assistant_tool_call,
    tool_message,
    user_message,
)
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


@pytest.mark.parametrize("value", [0.0, 0.7])
def test_gemini_sends_the_temperature(value):
    client = FakeGeminiClient(gemini_response([gtypes.Part(text="ok")]))
    GeminiProvider(FAKE_KEY, "m", client=client, temperature=value).next_step("s", MESSAGES, TOOLS)
    config = client.models.calls[0]["config"]
    assert config["temperature"] == value
    assert gtypes.GenerateContentConfig.model_validate(config).temperature == value


def test_gemini_without_a_temperature_sends_none():
    client = FakeGeminiClient(gemini_response([gtypes.Part(text="ok")]))
    GeminiProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    assert "temperature" not in client.models.calls[0]["config"]


def test_get_provider_passes_the_gemini_temperature(monkeypatch):
    seen = {}

    def fake_init(self, api_key, model, client=None, timeout_seconds=60, temperature=None):
        seen["temperature"] = temperature

    monkeypatch.setattr(GeminiProvider, "__init__", fake_init)
    get_provider(
        make_settings(llm_provider="gemini", gemini_api_key=FAKE_KEY, gemini_temperature=0.3)
    )
    assert seen["temperature"] == 0.3


def test_claude_never_sends_a_temperature():
    # The API version this SDK sends rejects the field, even through extra_body.
    client = FakeClaudeClient(claude_response([TextBlock(text="ok", type="text")]))
    ClaudeProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    call = client.messages.calls[0]
    assert "temperature" not in call and "extra_body" not in call


def test_gemini_error_is_generic():
    client = FakeGeminiClient(error=RuntimeError(SECRET_ERROR_TEXT))
    with pytest.raises(ProviderClientError) as info:
        GeminiProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    message = str(info.value)
    assert FAKE_KEY not in message
    assert SECRET_ERROR_TEXT not in message
    assert "x-api-key" not in message
    assert "RuntimeError" in message
    assert info.value.__cause__ is None


def test_gemini_empty_reply_is_error():
    client = FakeGeminiClient(gemini_response([]))
    with pytest.raises(EmptyReplyError):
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


def test_no_tools_means_no_tools_field():
    gemini = FakeGeminiClient(gemini_response([gtypes.Part(text="ok")]))
    GeminiProvider(FAKE_KEY, "m", client=gemini).next_step("s", MESSAGES, [])
    config = gemini.models.calls[0]["config"]
    assert "tools" not in config
    gtypes.GenerateContentConfig.model_validate(config)

    claude = FakeClaudeClient(claude_response([TextBlock(text="ok", type="text")]))
    ClaudeProvider(FAKE_KEY, "m", client=claude).next_step("s", MESSAGES, [])
    assert "tools" not in claude.messages.calls[0]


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

    error = anthropic.APITimeoutError(request=httpx2.Request("POST", "https://example.invalid"))
    client = FakeClaudeClient(error=error)
    with pytest.raises(ProviderError) as info:
        ClaudeProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    assert str(info.value) == "Claude network error (APITimeoutError)."


@pytest.mark.parametrize("code", [400, 429, 500, 503])
def test_claude_http_error_gives_the_code_only(code):
    import anthropic

    response = httpx2.Response(code, request=httpx2.Request("POST", "https://example.invalid"))
    error = anthropic.APIStatusError(SECRET_ERROR_TEXT, response=response, body=None)
    with pytest.raises(ProviderError) as info:
        ClaudeProvider(FAKE_KEY, "m", client=FakeClaudeClient(error=error)).next_step(
            "s", MESSAGES, TOOLS
        )
    assert str(info.value) == f"Claude API error (HTTP {code})."


def test_claude_our_own_error_is_not_a_provider_error():
    client = FakeClaudeClient(error=KeyError(SECRET_ERROR_TEXT))
    with pytest.raises(ProviderClientError) as info:
        ClaudeProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    assert str(info.value) == "Claude call failed inside our code (KeyError)."


def test_claude_empty_reply_is_its_own_error():
    client = FakeClaudeClient(claude_response([]))
    with pytest.raises(EmptyReplyError):
        ClaudeProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)


# ---------- get_provider ----------


def test_get_provider_mock():
    provider = get_provider(make_settings(llm_provider="mock"))
    assert isinstance(provider, MockProvider)


def test_get_provider_gemini_and_claude(monkeypatch):
    seen = {}

    def fake_gemini_init(self, api_key, model, client=None, timeout_seconds=60, temperature=None):
        seen["gemini"] = (api_key, model)
        seen["gemini_temperature"] = temperature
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
    # Built while the test runs, so no file holds a string that secret scanners read as a key.
    key_shaped = "AIza" + "Sy" + "0" * 33
    error = gemini_api_error(403, "PERMISSION_DENIED", f"bad key {FAKE_KEY} or {key_shaped}")
    message = _raise_from_gemini(error)
    assert FAKE_KEY not in message
    assert key_shaped not in message
    assert "AIza" not in message
    assert message.count("[redacted]") == 2


def test_gemini_api_error_odd_status_or_missing_message_is_dropped():
    odd = gemini_api_error(500, "bad status; drop table", "")
    assert _raise_from_gemini(odd) == "Gemini API error (HTTP 500)."


NETWORK_ERRORS = [
    TimeoutError,
    ConnectionError,
    httpx.ReadTimeout,
    httpx.ConnectError,
    httpx2.ReadTimeout,
    httpx2.ConnectTimeout,
    httpx2.ConnectError,
    httpx2.ReadError,
    httpx2.RemoteProtocolError,
]


@pytest.mark.parametrize("cls", NETWORK_ERRORS)
def test_gemini_network_errors_print_only_the_class_name(cls):
    # No HTTP code, and the error text could hold request details.
    assert _raise_from_gemini(cls(SECRET_ERROR_TEXT)) == (f"Gemini network error ({cls.__name__}).")


@pytest.mark.parametrize("cls", [RuntimeError, KeyError, ValueError, httpx2.UnsupportedProtocol])
def test_gemini_our_own_errors_are_not_provider_errors(cls):
    client = FakeGeminiClient(error=cls(SECRET_ERROR_TEXT))
    with pytest.raises(ProviderClientError) as info:
        GeminiProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    assert str(info.value) == f"Gemini call failed inside our code ({cls.__name__})."
    assert info.value.__cause__ is None


def test_clean_error_text():
    from app.providers.base import clean_error_text

    assert clean_error_text("  a \x00\x1b[31m b\n\tc ") == "a [31m b c"
    assert clean_error_text(None) == ""
    assert clean_error_text(123) == ""
    assert clean_error_text("x" * 50, limit=10) == "xxxxxxx..."
    assert clean_error_text("my-secret-key here", secrets=("my-secret-key",)) == "[redacted] here"


# ---------- Gemini multi-turn tool calling (thought signatures) ----------

SIGNATURE = b"opaque-thought-signature-0123456789"


class SequenceGeminiClient:
    """Returns one prepared response per call, in order, and records every request."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.models = self
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        # Keep a shallow copy of the list: the provider builds a new one per call anyway.
        self.calls.append({**kwargs, "contents": list(kwargs["contents"])})
        return self._responses[len(self.calls) - 1]


def signed_call_part(name="search_docs", args=None, call_id="gemini-call-1", signature=SIGNATURE):
    return gtypes.Part(
        function_call=gtypes.FunctionCall(id=call_id, name=name, args=args or {"query": "CORS"}),
        thought_signature=signature,
    )


def test_second_request_sends_the_original_model_content_with_its_signature():
    call_response = gemini_response([signed_call_part()], prompt=563, candidates=17)
    answer_response = gemini_response([gtypes.Part(text="done")])
    client = SequenceGeminiClient([call_response, answer_response])
    provider = GeminiProvider(FAKE_KEY, "m", client=client)
    question = user_message("How do I enable CORS?")

    first = provider.next_step("sys", [question], TOOLS)
    original = call_response.candidates[0].content
    # The reply keeps the SDK's own Content object, not a copy built from our fields.
    assert first.raw is original
    assert first.tool_call == ToolCall(name="search_docs", args={"query": "CORS"})
    assert (first.input_tokens, first.output_tokens) == (563, 17)

    history = [
        question,
        assistant_tool_call("call_1", first.tool_call, first.raw),
        tool_message("call_1", "search_docs", "THE TOOL RESULT TEXT"),
    ]
    second = provider.next_step("sys", history, TOOLS)
    assert second.text == "done"

    contents = client.calls[1]["contents"]
    assert len(contents) == 3
    # The very same object, so the signature cannot have been lost or changed.
    assert contents[1] is original
    assert contents[1].role == "model"
    sent_part = contents[1].parts[0]
    assert sent_part.thought_signature == SIGNATURE
    assert sent_part.function_call.name == "search_docs"
    assert sent_part.function_call.args == {"query": "CORS"}
    assert sent_part.function_call.id == "gemini-call-1"


def test_tool_result_is_a_function_response_part_in_a_user_turn():
    call_response = gemini_response([signed_call_part()])
    client = SequenceGeminiClient([call_response, gemini_response([gtypes.Part(text="ok")])])
    provider = GeminiProvider(FAKE_KEY, "m", client=client)
    question = user_message("q")
    first = provider.next_step("sys", [question], TOOLS)
    history = [
        question,
        assistant_tool_call("call_1", first.tool_call, first.raw),
        tool_message("call_1", "search_docs", "THE TOOL RESULT TEXT"),
    ]
    provider.next_step("sys", history, TOOLS)

    answer = client.calls[1]["contents"][2]
    assert isinstance(answer, gtypes.Content)
    # The SDK itself sends function responses with role "user".
    assert answer.role == "user"
    assert len(answer.parts) == 1
    response = answer.parts[0].function_response
    assert response.name == "search_docs"
    assert response.response == {"result": "THE TOOL RESULT TEXT"}
    # Answers with the id Gemini gave (not our own call_1).
    assert response.id == "gemini-call-1"


def test_several_function_calls_run_the_first_and_answer_the_rest_as_not_run():
    parts = [
        signed_call_part("search_docs", {"query": "first"}, "id-a"),
        # Parallel calls: only the first one carries a signature.
        gtypes.Part(
            function_call=gtypes.FunctionCall(
                id="id-b", name="calculate", args={"expression": "1+1"}
            )
        ),
    ]
    call_response = gemini_response(parts)
    client = SequenceGeminiClient([call_response, gemini_response([gtypes.Part(text="ok")])])
    provider = GeminiProvider(FAKE_KEY, "m", client=client)
    question = user_message("q")

    first = provider.next_step("sys", [question], TOOLS)
    # Only the first call is handed to the agent.
    assert first.tool_call == ToolCall(name="search_docs", args={"query": "first"})
    history = [
        question,
        assistant_tool_call("call_1", first.tool_call, first.raw),
        tool_message("call_1", "search_docs", "RESULT"),
    ]
    provider.next_step("sys", history, TOOLS)

    contents = client.calls[1]["contents"]
    # The model message is unchanged: both calls and the signature are still there.
    assert contents[1] is call_response.candidates[0].content
    assert [p.function_call.name for p in contents[1].parts] == ["search_docs", "calculate"]
    assert contents[1].parts[0].thought_signature == SIGNATURE
    # One function response per function call, in the same order.
    answers = contents[2].parts
    assert [a.function_response.name for a in answers] == ["search_docs", "calculate"]
    assert [a.function_response.id for a in answers] == ["id-a", "id-b"]
    assert answers[0].function_response.response == {"result": "RESULT"}
    assert list(answers[1].function_response.response) == ["error"]
    assert "Not run" in answers[1].function_response.response["error"]


def test_text_reply_is_kept_as_is_for_a_retry():
    text_part = gtypes.Part(text='{"bad": true}', thought_signature=SIGNATURE)
    first_response = gemini_response([text_part])
    client = SequenceGeminiClient([first_response, gemini_response([gtypes.Part(text="fixed")])])
    provider = GeminiProvider(FAKE_KEY, "m", client=client)
    question = user_message("q")
    first = provider.next_step("sys", [question], TOOLS)
    assert first.text == '{"bad": true}'

    history = [question, assistant_text(first.text, first.raw), user_message("Fix it.")]
    provider.next_step("sys", history, TOOLS)
    contents = client.calls[1]["contents"]
    assert contents[1] is first_response.candidates[0].content
    assert contents[1].parts[0].thought_signature == SIGNATURE


def test_history_without_the_original_content_still_builds_plain_parts():
    # For example a history written by another provider or a test. No signature to keep.
    client = FakeGeminiClient(gemini_response([gtypes.Part(text="ok")]))
    GeminiProvider(FAKE_KEY, "m", client=client).next_step("s", MESSAGES, TOOLS)
    contents = client.models.calls[0]["contents"]
    assert contents[1]["role"] == "model"
    assert contents[1]["parts"][0]["function_call"]["name"] == "search_docs"
    assert contents[2]["parts"][0]["function_response"]["response"] == {
        "result": '<document id="7" slug="tutorial_cors">x</document>'
    }


def test_raw_is_never_dumped_or_printed():
    response = gemini_response([signed_call_part()])
    reply = GeminiProvider(FAKE_KEY, "m", client=FakeGeminiClient(response)).next_step(
        "s", MESSAGES, TOOLS
    )
    assert reply.raw is not None
    assert "raw" not in reply.model_dump()
    assert "raw" not in reply.model_dump_json()
    assert "opaque-thought-signature" not in repr(reply)


def test_other_providers_ignore_provider_data():
    # Claude must not choke on a history that carries a Gemini message.
    from app.providers.claude import ClaudeProvider

    provider = ClaudeProvider.__new__(ClaudeProvider)
    messages = [
        user_message("q"),
        assistant_tool_call("call_1", ToolCall(name="search_docs", args={}), object()),
        tool_message("call_1", "search_docs", "r"),
    ]
    out = provider._messages(messages)
    assert out[1]["content"][0]["type"] == "tool_use"
    assert "provider_data" not in str(out)


def test_full_agent_loop_with_signed_function_call(monkeypatch):
    # The real agent loop and the real GeminiProvider, with a fake client and a stub tool.
    from app import agent as agent_module
    from app.agent import run_agent
    from app.tools import ToolOutcome

    chunk = {
        "chunk_id": 1,
        "doc_slug": "tutorial_cors",
        "heading": "CORS",
        "content": "text",
        "score": 0.5,
    }

    def fake_run_tool(name, raw_args, ctx):
        ctx.seen_chunks[1] = "tutorial_cors"
        return ToolOutcome(ok=True, text="raw", chunks=[chunk])

    monkeypatch.setattr(agent_module, "run_tool", fake_run_tool)
    final = FinalAnswer(
        answer="Use CORSMiddleware.",
        citations=[{"doc_slug": "tutorial_cors", "chunk_id": 1}],
        refused=False,
        confidence="high",
    )
    call_response = gemini_response([signed_call_part()], prompt=563, candidates=17)
    client = SequenceGeminiClient(
        [call_response, gemini_response([gtypes.Part(text=final.model_dump_json())])]
    )
    provider = GeminiProvider(FAKE_KEY, "gemini-test", client=client)

    result = run_agent("How do I enable CORS?", make_settings(), provider)

    assert result.status == "answered"
    assert result.error is None
    assert result.steps == 2
    assert len(client.calls) == 2
    sent = client.calls[1]["contents"][1]
    assert sent is call_response.candidates[0].content
    assert sent.parts[0].thought_signature == SIGNATURE


# ---------- Thinking tokens ----------


def _with_thoughts(response, thoughts):
    response.usage_metadata = gtypes.GenerateContentResponseUsageMetadata(
        prompt_token_count=100, candidates_token_count=20, thoughts_token_count=thoughts
    )
    return response


def test_gemini_reports_thinking_tokens_apart_from_output_tokens():
    response = _with_thoughts(gemini_response([gtypes.Part(text="hi")]), 345)
    reply = GeminiProvider(FAKE_KEY, "m", client=FakeGeminiClient(response)).next_step(
        "s", MESSAGES, TOOLS
    )
    assert (reply.input_tokens, reply.output_tokens, reply.thinking_tokens) == (100, 20, 345)


def test_gemini_function_call_reply_also_reports_thinking_tokens():
    response = _with_thoughts(gemini_response([signed_call_part()]), 77)
    reply = GeminiProvider(FAKE_KEY, "m", client=FakeGeminiClient(response)).next_step(
        "s", MESSAGES, TOOLS
    )
    assert reply.tool_call is not None
    assert reply.thinking_tokens == 77


def test_gemini_missing_thinking_count_is_zero():
    # gemini_response() sets no thoughts_token_count, like a model that does not think.
    response = gemini_response([gtypes.Part(text="hi")])
    reply = GeminiProvider(FAKE_KEY, "m", client=FakeGeminiClient(response)).next_step(
        "s", MESSAGES, TOOLS
    )
    assert reply.thinking_tokens == 0


def test_claude_and_mock_replies_have_zero_thinking_tokens():
    claude_reply = ClaudeProvider(
        FAKE_KEY, "m", client=FakeClaudeClient(claude_response([TextBlock(type="text", text="x")]))
    ).next_step("s", MESSAGES, TOOLS)
    assert claude_reply.thinking_tokens == 0
    mock_reply = MockProvider().next_step("s", [user_message("q")], TOOLS)
    assert mock_reply.thinking_tokens == 0


def test_negative_thinking_tokens_are_rejected():
    with pytest.raises(ValidationError):
        ProviderReply(text="x", input_tokens=1, output_tokens=1, thinking_tokens=-1)
