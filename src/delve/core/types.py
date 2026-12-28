from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from .deadline import Signal
from .usage import Usage


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ThinkingBlock(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str
    signature: str


class RedactedThinkingBlock(BaseModel):
    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: str


class SystemMessage(BaseModel):
    role: Literal["system"] = "system"
    content: str


class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] = []
    reasoning_content: str | None = None
    thinking_blocks: list[ThinkingBlock | RedactedThinkingBlock] | None = None


class ToolMessage(BaseModel):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    content: str


Message = SystemMessage | UserMessage | AssistantMessage | ToolMessage

Outcome = Literal["ok", "error", "blocked", "cancelled", "paused"]

@dataclass
class OperationResult[T]:
    outcome: Outcome = "ok"
    value: T | None = None
    code: str | None = None
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


ToolDefinition = dict[str, Any]

ResponseFormat = dict[str, Any]
ToolChoice = str | dict[str, Any]


def to_api_dict(message: Message) -> dict[str, Any]:
    data = message.model_dump(exclude_none=True)
    if not data.get("tool_calls"):
        data.pop("tool_calls", None)
    return data


class ChatRequest(BaseModel):
    messages: list[Message]
    tools: list[ToolDefinition] | None = None
    tool_choice: ToolChoice | None = None
    response_format: ResponseFormat | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None


class ChatResult(BaseModel):
    message: AssistantMessage
    finish_reason: str
    usage: Usage


@dataclass
class ChatOptions:
    on_text: Callable[[str], None] | None = None
    on_reasoning: Callable[[str], None] | None = None
    timeout_ms: int | None = None
    signal: Signal | None = None


class Model(Protocol):
    name: str

    def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult: ...
