from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from delve.core.types import (
    AssistantMessage,
    ChatOptions,
    ChatRequest,
    ChatResult,
    Model,
    ToolCall,
    ToolCallFunction,
)
from delve.core.usage import Usage


def make_tool_call(name: str, arguments: str | dict[str, Any], call_id: str | None = None) -> ToolCall:
    import json

    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    return ToolCall(
        id=call_id or f"call_{name}",
        function=ToolCallFunction(name=name, arguments=arguments),
    )


def make_reply(
    content: str | None = None,
    *,
    tool_calls: list[ToolCall] | None = None,
    finish_reason: str | None = None,
    usage: Usage | None = None,
    reasoning_content: str | None = None,
    thinking_blocks: list[Any] | None = None,
) -> ChatResult:
    if finish_reason is None:
        finish_reason = "tool_calls" if tool_calls else "stop"
    return ChatResult(
        message=AssistantMessage(
            content=content,
            tool_calls=tool_calls or [],
            reasoning_content=reasoning_content,
            thinking_blocks=thinking_blocks,
        ),
        finish_reason=finish_reason,
        usage=usage or Usage(),
    )


Reply = ChatResult | BaseException | Callable[[ChatRequest], ChatResult]


@dataclass
class ScriptedModel:
    name: str = "scripted"
    replies: list[Reply] = field(default_factory=list)
    requests: list[ChatRequest] = field(default_factory=list)
    on_chat: Callable[[ChatRequest], None] | None = None

    def queue(self, *replies: Reply) -> "ScriptedModel":
        self.replies.extend(replies)
        return self

    def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult:
        self.requests.append(request)
        if self.on_chat:
            self.on_chat(request)
        if not self.replies:
            raise AssertionError("ScriptedModel 没有可用的回复了")
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            reply = reply(request)
        if options:
            content = reply.message.content or ""
            reasoning = reply.message.reasoning_content or ""
            if reasoning and options.on_reasoning:
                options.on_reasoning(reasoning)
            if content and options.on_text:
                options.on_text(content)
        return reply
