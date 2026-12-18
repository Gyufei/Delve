from collections.abc import Callable
from dataclasses import dataclass

from .openai import LLMConfig, chat_stream
from .tool import Tool, ToolContext, ToolResult, run_tool_calls, to_tool_definition
from .types import (
    ChatOptions,
    ChatRequest,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from .usage import Usage, add_usage, empty_usage

SYSTEM_PROMPT = "你是一个能使用工具的助手。能用工具得到准确结果时就用工具，不要猜。"


@dataclass
class AgentResult:
    answer: str
    usage: Usage


class Agent:
    def __init__(
        self,
        tools: list[Tool],
        *,
        system_prompt: str = SYSTEM_PROMPT,
        config: LLMConfig | None = None,
        max_steps: int = 10,
        on_usage: Callable[[Usage], None] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None,
    ) -> None:
        self.tools = tools
        self.system_prompt = system_prompt
        self.config = config
        self.max_steps = max_steps
        self.on_usage = on_usage
        self.on_text = on_text
        self.on_reasoning = on_reasoning
        self.on_tool_call = on_tool_call

    def run(self, question: str) -> AgentResult:
        messages: list[Message] = [
            SystemMessage(content=self.system_prompt),
            UserMessage(content=question),
        ]
        definitions = [to_tool_definition(tool) for tool in self.tools]
        options = ChatOptions(on_text=self.on_text, on_reasoning=self.on_reasoning)
        usage = empty_usage()
        for _ in range(self.max_steps):
            result = chat_stream(
                ChatRequest(messages=messages, tools=definitions or None),
                config=self.config,
                options=options,
            )
            usage = add_usage(usage, result.usage)
            if self.on_usage:
                self.on_usage(result.usage)
            reply = result.message
            messages.append(reply)
            if not reply.tool_calls:
                return AgentResult(answer=reply.content or "", usage=usage)
            results = run_tool_calls(self.tools, reply.tool_calls, ToolContext())
            for call, tool_result in zip(reply.tool_calls, results):
                if self.on_tool_call:
                    self.on_tool_call(call, tool_result)
                messages.append(ToolMessage(tool_call_id=call.id, content=tool_result.content))
        raise RuntimeError(f"走了 {self.max_steps} 步还没有给出最终回答")
