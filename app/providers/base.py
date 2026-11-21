"""The one interface every model provider follows.

The agent loop only talks to this interface, so it does not care whether the
model behind it is the mock, Gemini or Claude. Each provider turns these neutral
shapes into its own SDK format and turns the answer back.
"""

from typing import Any, Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProviderError(Exception):
    """Any failure talking to a model (timeout, 5xx, bad key, odd reply).

    Messages must stay generic. Never put a key, a header or a request body in one,
    because this text can end up in logs and API responses. The class name of the
    underlying error is fine to include.
    """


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
    """Either text (a final answer or a note) or a tool call with its id, never both."""

    role: Literal["assistant"]
    text: str
    tool_call_id: str
    tool_name: str
    tool_args: dict[str, Any]


class ToolMessage(TypedDict):
    """The result of running a tool. It points back at the call by id."""

    role: Literal["tool"]
    tool_call_id: str
    tool_name: str
    text: str


Message = UserMessage | AssistantMessage | ToolMessage


def user_message(text: str) -> UserMessage:
    return {"role": "user", "text": text}


def assistant_text(text: str) -> AssistantMessage:
    return {"role": "assistant", "text": text}


def assistant_tool_call(call_id: str, call: ToolCall) -> AssistantMessage:
    return {
        "role": "assistant",
        "tool_call_id": call_id,
        "tool_name": call.name,
        "tool_args": call.args,
    }


def tool_message(call_id: str, tool_name: str, text: str) -> ToolMessage:
    return {"role": "tool", "tool_call_id": call_id, "tool_name": tool_name, "text": text}


class ProviderReply(BaseModel):
    """What the model said this step: EITHER a tool call OR text, plus token counts."""

    model_config = ConfigDict(extra="forbid")

    tool_call: ToolCall | None = None
    text: str | None = None
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)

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
