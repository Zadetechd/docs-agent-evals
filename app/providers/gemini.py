"""Gemini provider (google-genai SDK) with function calling.

We turn off the SDK's automatic function calling on purpose: the agent loop must
run the tools itself, so it can validate arguments, count steps and log each call.
"""

import re
from typing import Any

from pydantic import SecretStr

from app.network import is_network_error
from app.providers.base import (
    EmptyReplyError,
    Message,
    ProviderClientError,
    ProviderError,
    ProviderReply,
    ToolCall,
    ToolSpec,
    clean_error_text,
)

# Gemini's status word, like RESOURCE_EXHAUSTED or INVALID_ARGUMENT.
_STATUS_WORD = re.compile(r"^[A-Z_]{1,40}$")

# Google documents that these models accept a temperature but ignore it, and that later
# model generations will reject it (checked 2026-11-25):
# https://ai.google.dev/gemini-api/docs/generate-content/whats-new-gemini-3.6
MODELS_IGNORING_TEMPERATURE = frozenset({"gemini-3.5-flash-lite", "gemini-3.6-flash"})

# Answer for a function call the agent chose not to run (it runs one call per step).
_NOT_RUN = "Not run: only one tool call is run per step. Call it again if you still need it."


def _is_gemini_content(value: Any) -> bool:
    """True for a Content object from the SDK (it has a list of parts). Duck typing, so
    this file does not have to import the SDK just to check."""
    return value is not None and isinstance(getattr(value, "parts", None), list)


# The google-genai HTTP timeout is in MILLISECONDS (see HttpOptions.timeout).
# Passing 60 would mean 60 ms, so we convert from seconds.
_MS_PER_SECOND = 1000


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: SecretStr | str,
        model: str,
        client: Any = None,
        timeout_seconds: int = 60,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        # None means "send nothing", so the model uses its own default.
        self._temperature = temperature
        self._timeout_ms = int(timeout_seconds * _MS_PER_SECOND)
        key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        # Kept only to blank it out of error messages. It is never logged or returned.
        self._secrets = (key,) if key else ()
        if client is None:
            # Imported here so tests and mock-only runs do not need the SDK.
            from google import genai

            client = genai.Client(api_key=key)
        self._client = client

    def _tools(self, tools: list[ToolSpec]) -> list[dict[str, Any]]:
        declarations = [
            {
                "name": t.name,
                "description": t.description,
                # parameters_json_schema takes a plain JSON schema as it is.
                "parameters_json_schema": t.json_schema,
            }
            for t in tools
        ]
        return [{"function_declarations": declarations}]

    def _contents(self, messages: list[Message]) -> list[Any]:
        """Turn our neutral history into Gemini contents.

        A model message that came from Gemini is sent back AS IS (the very Content object
        the SDK returned). It holds the thought signature on its function call, and Gemini 3
        rejects the next request if that signature is missing or changed. So we never
        rebuild it from our own fields when the original is available.
        """
        contents: list[Any] = []
        last_model_content: Any = None  # the original model Content just before a tool result
        for m in messages:
            if m["role"] == "user":
                last_model_content = None
                contents.append({"role": "user", "parts": [{"text": m["text"]}]})
            elif m["role"] == "assistant":
                original = m.get("provider_data")
                if _is_gemini_content(original):
                    last_model_content = original
                    contents.append(original)
                    continue
                last_model_content = None
                if "tool_name" in m:
                    part: dict[str, Any] = {
                        "function_call": {
                            "id": m.get("tool_call_id"),
                            "name": m["tool_name"],
                            "args": m.get("tool_args", {}),
                        }
                    }
                else:
                    part = {"text": m.get("text", "")}
                contents.append({"role": "model", "parts": [part]})
            else:
                original, last_model_content = last_model_content, None
                answers = self._function_responses(m, original)
                if answers is not None:
                    contents.append(answers)
                    continue
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "function_response": {
                                    "id": m["tool_call_id"],
                                    "name": m["tool_name"],
                                    "response": {"result": m["text"]},
                                }
                            }
                        ],
                    }
                )
        return contents

    def _function_responses(self, m: Message, original: Any) -> Any:
        """The user turn that answers the function calls of the original model Content.

        Gemini wants ONE function response part for EACH function call part of the model
        turn, in the same order. The agent runs only the first call, so the first part
        carries the real result and any extra calls get a short "not run" answer. Returns
        None when there is no original Content (then the caller builds the plain form).
        """
        if original is None:
            return None
        from google.genai import types as gtypes

        calls = [
            p.function_call
            for p in (original.parts or [])
            if getattr(p, "function_call", None) is not None and p.function_call.name
        ]
        if not calls:
            return None
        parts = []
        for index, call in enumerate(calls):
            payload = {"result": m["text"]} if index == 0 else {"error": _NOT_RUN}
            part = gtypes.Part.from_function_response(name=call.name, response=payload)
            if call.id and part.function_response is not None:
                part.function_response.id = call.id  # answer with the id Gemini gave
            parts.append(part)
        return gtypes.Content(role="user", parts=parts)

    def next_step(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ProviderReply:
        config = {
            "system_instruction": system,
            "automatic_function_calling": {"disable": True},
            "http_options": {"timeout": self._timeout_ms},
        }
        # No tools means no "tools" key at all, not an empty list of declarations.
        if tools:
            config["tools"] = self._tools(tools)
        if self._temperature is not None:
            config["temperature"] = self._temperature
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=self._contents(messages), config=config
            )
            return self._to_reply(response)
        except EmptyReplyError:
            raise
        except Exception as exc:
            # `from None`: the original error (and its request details) is not chained.
            raise self._wrap_error(exc) from None

    def _wrap_error(self, exc: Exception) -> Exception:
        """Safe error for a failed call, saying whose failure it was.

        A Gemini API error has an HTTP code, a status word and a short message from Google.
        We print those (the message cleaned and cut to 300 characters). Any other error
        prints only its class name, because its text could hold request details.
        """
        code = getattr(exc, "code", None)
        if not isinstance(code, int) or isinstance(code, bool) or not 100 <= code <= 599:
            if is_network_error(exc):
                return ProviderError(f"Gemini network error ({type(exc).__name__}).")
            return ProviderClientError(
                f"Gemini call failed inside our code ({type(exc).__name__})."
            )
        status = getattr(exc, "status", None)
        head = f"Gemini API error (HTTP {code}"
        if isinstance(status, str) and _STATUS_WORD.match(status):
            head += f" {status}"
        head += ")"
        message = clean_error_text(getattr(exc, "message", None), secrets=self._secrets)
        return ProviderError(f"{head}: {message}" if message else f"{head}.")

    def _to_reply(self, response: Any) -> ProviderReply:
        usage = getattr(response, "usage_metadata", None)
        input_tokens = (getattr(usage, "prompt_token_count", None) or 0) if usage else 0
        output_tokens = (getattr(usage, "candidates_token_count", None) or 0) if usage else 0
        thinking_tokens = (getattr(usage, "thoughts_token_count", None) or 0) if usage else 0

        candidates = getattr(response, "candidates", None) or []
        content = getattr(candidates[0], "content", None) if candidates else None
        parts = (getattr(content, "parts", None) or []) if content else []

        # The model message exactly as returned, kept so it can be sent back unchanged.
        raw = content if _is_gemini_content(content) else None

        # Only the FIRST function call is run. If the model made several, the others are
        # answered with a "not run" note on the next turn (see _function_responses).
        for part in parts:
            call = getattr(part, "function_call", None)
            if call is not None and getattr(call, "name", None):
                return ProviderReply(
                    tool_call=ToolCall(name=call.name, args=dict(call.args or {})),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    thinking_tokens=thinking_tokens,
                    raw=raw,
                )

        # Skip "thought" parts: they are the model's private notes, not the answer.
        text = "".join(
            p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", None)
        )
        if not text:
            raise EmptyReplyError("Gemini returned an empty reply.")
        return ProviderReply(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            raw=raw,
        )
