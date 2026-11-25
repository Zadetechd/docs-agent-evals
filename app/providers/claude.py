"""Claude provider (anthropic SDK) with tool use."""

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
)

# Upper limit on the reply length. The final answer is short JSON (answer max 2000
# chars), so 1024 tokens is enough and keeps cost and run time bounded.
MAX_OUTPUT_TOKENS = 1024


class ClaudeProvider:
    name = "claude"

    def __init__(
        self,
        api_key: SecretStr | str,
        model: str,
        client: Any = None,
        timeout_seconds: int = 60,
    ) -> None:
        self.model = model
        # The anthropic SDK takes seconds (a float or an httpx Timeout).
        self._timeout_seconds = float(timeout_seconds)
        if client is None:
            # Imported here so tests and mock-only runs do not need the SDK.
            import anthropic

            key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
            client = anthropic.Anthropic(api_key=key)
        self._client = client

    def _tools(self, tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.json_schema}
            for t in tools
        ]

    def _messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                if "tool_name" in m:
                    use_block = {
                        "type": "tool_use",
                        "id": m["tool_call_id"],
                        "name": m["tool_name"],
                        "input": m.get("tool_args", {}),
                    }
                    out.append({"role": "assistant", "content": [use_block]})
                else:
                    out.append({"role": "assistant", "content": m.get("text", "")})
            else:
                result_block = {
                    "type": "tool_result",
                    "tool_use_id": m["tool_call_id"],
                    "content": m["text"],
                }
                out.append({"role": "user", "content": [result_block]})
        return out

    def next_step(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ProviderReply:
        # No tools means no "tools" field at all.
        offered = {"tools": self._tools(tools)} if tools else {}
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=self._messages(messages),
                timeout=self._timeout_seconds,
                **offered,
            )
            return self._to_reply(response)
        except EmptyReplyError:
            raise
        except Exception as exc:
            raise self._wrap_error(exc) from None

    def _wrap_error(self, exc: Exception) -> Exception:
        """Safe error saying whose failure it was. Only a class name or an HTTP code is
        printed: the message text may hold request details."""
        import anthropic

        if isinstance(exc, anthropic.APIStatusError):
            return ProviderError(f"Claude API error (HTTP {int(exc.status_code)}).")
        # The SDK's connection error also covers its timeout error.
        if isinstance(exc, anthropic.APIConnectionError) or is_network_error(exc):
            return ProviderError(f"Claude network error ({type(exc).__name__}).")
        return ProviderClientError(f"Claude call failed inside our code ({type(exc).__name__}).")

    def _to_reply(self, response: Any) -> ProviderReply:
        usage = getattr(response, "usage", None)
        input_tokens = (getattr(usage, "input_tokens", None) or 0) if usage else 0
        output_tokens = (getattr(usage, "output_tokens", None) or 0) if usage else 0
        blocks = getattr(response, "content", None) or []

        for block in blocks:
            if getattr(block, "type", None) == "tool_use":
                return ProviderReply(
                    tool_call=ToolCall(name=block.name, args=dict(block.input or {})),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

        text = "".join(b.text for b in blocks if getattr(b, "type", None) == "text")
        if not text:
            raise EmptyReplyError("Claude returned an empty reply.")
        return ProviderReply(text=text, input_tokens=input_tokens, output_tokens=output_tokens)
