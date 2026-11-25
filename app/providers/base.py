"""The one interface every model provider follows.

The agent loop only talks to this interface, so it does not care whether the
model behind it is the mock, Gemini or Claude. Each provider turns these neutral
shapes into its own SDK format and turns the answer back.
"""

import re
from typing import Any, Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProviderError(Exception):
    """The model provider failed: its API answered with an HTTP error, or we could not
    reach it (network timeout or connection error). Nothing else: a bug on our side must
    never use this, because the eval can leave provider failures out of a pass rate.

    The message is stored in the run result and the run log, and returned by /ask, so it
    must be safe to show. Never put a key, a header or a request body in one. Allowed: our
    own wording, the class name of the underlying error, an HTTP code, the provider's status
    word, and the provider's short error message after clean_error_text().
    """


class ProviderClientError(Exception):
    """Our own code failed while preparing a model request or reading the reply.

    Same safety rule for the message as ProviderError.
    """


class EmptyReplyError(Exception):
    """The API answered normally, but the reply held no text and no tool call."""


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")
# Shape of a Google API key. Removed from any text even if we do not know the key.
_GOOGLE_KEY = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
MAX_PROVIDER_MESSAGE_CHARS = 300


def clean_error_text(
    text: object, limit: int = MAX_PROVIDER_MESSAGE_CHARS, secrets: tuple[str, ...] = ()
) -> str:
    """Make a provider's error message safe to store: one line, no keys, cut to `limit`.

    `secrets` are values we know must never appear (our own API key). Anything that is not
    text gives an empty string.
    """
    if not isinstance(text, str):
        return ""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    text = _GOOGLE_KEY.sub("[redacted]", text)
    text = " ".join(_CONTROL_CHARS.sub(" ", text).split())
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


class ToolSpec(BaseModel):
    """A tool the model may call: name, a short description and a JSON schema for args."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    description: str
    json_schema: dict[str, Any]


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    args: dict[str, Any]


class UserMessage(TypedDict):
    role: Literal["user"]
    text: str


class AssistantMessage(TypedDict, total=False):
    """Either text (a final answer or a note) or a tool call with its id, never both.

    provider_data is the model's own message exactly as its SDK returned it (see
    ProviderReply.raw). Only the provider that made it may read it. Others ignore it.
    """

    role: Literal["assistant"]
    text: str
    tool_call_id: str
    tool_name: str
    tool_args: dict[str, Any]
    provider_data: Any


class ToolMessage(TypedDict):
    """The result of running a tool. It points back at the call by id."""

    role: Literal["tool"]
    tool_call_id: str
    tool_name: str
    text: str


Message = UserMessage | AssistantMessage | ToolMessage


def user_message(text: str) -> UserMessage:
    return {"role": "user", "text": text}


def assistant_text(text: str, provider_data: Any = None) -> AssistantMessage:
    message: AssistantMessage = {"role": "assistant", "text": text}
    if provider_data is not None:
        message["provider_data"] = provider_data
    return message


def assistant_tool_call(
    call_id: str, call: ToolCall, provider_data: Any = None
) -> AssistantMessage:
    message: AssistantMessage = {
        "role": "assistant",
        "tool_call_id": call_id,
        "tool_name": call.name,
        "tool_args": call.args,
    }
    if provider_data is not None:
        message["provider_data"] = provider_data
    return message


def tool_message(call_id: str, tool_name: str, text: str) -> ToolMessage:
    return {"role": "tool", "tool_call_id": call_id, "tool_name": tool_name, "text": text}


class ProviderReply(BaseModel):
    """What the model said this step: EITHER a tool call OR text, plus token counts."""

    model_config = ConfigDict(extra="forbid")

    tool_call: ToolCall | None = None
    text: str | None = None
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    # Tokens the model spent thinking before it replied. Gemini reports them apart from
    # output_tokens but bills them as output. 0 for providers that do not report any.
    thinking_tokens: int = Field(default=0, ge=0)
    # The model's whole message exactly as its SDK returned it, or None. The agent loop
    # stores it in the history and hands it back untouched. Gemini 3 needs this: its
    # function calls carry a signature that must be sent back unchanged, and rebuilding
    # the message from our neutral fields would lose it. Never shown, logged or dumped.
    raw: Any = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def _exactly_one(self) -> "ProviderReply":
        # Both or neither would leave the agent loop guessing what to do next.
        if (self.tool_call is None) == (self.text is None):
            raise ValueError("a reply must have exactly one of tool_call or text")
        return self


class Provider(Protocol):
    name: str
    model: str

    def next_step(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> ProviderReply: ...
