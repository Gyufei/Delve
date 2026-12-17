from collections.abc import Callable
from dataclasses import dataclass

from .openai import LLMConfig, chat_stream
from .tools import ToolRegistry
from .types import ChatOptions, ChatRequest, Message, SystemMessage, ToolMessage, UserMessage
from .usage import Usage, add_usage, empty_usage


@dataclass
class AgentResult:
    answer: str
    usage: Usage


class Agent:
    def __init__(
        self,
        system_prompt: str,
        tools: ToolRegistry | None = None,
        *,
        config: LLMConfig | None = None,
        max_steps: int = 10,
        on_usage: Callable[[Usage], None] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.tools = tools or ToolRegistry()
        self.config = config
        self.max_steps = max_steps
        self.on_usage = on_usage
        self.on_text = on_text
        self.on_reasoning = on_reasoning

    def run(self, question: str) -> AgentResult:
        messages: list[Message] = [
            SystemMessage(content=self.system_prompt),
            UserMessage(content=question),
        ]
        options = ChatOptions(on_text=self.on_text, on_reasoning=self.on_reasoning)
        usage = empty_usage()
        for _ in range(self.max_steps):
            result = chat_stream(
                ChatRequest(messages=messages, tools=self.tools.schemas() or None),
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
            for call in reply.tool_calls:
                tool_output = self.tools.call(call.function.name, call.function.arguments)
                messages.append(ToolMessage(tool_call_id=call.id, content=tool_output))
        raise RuntimeError(f"走了 {self.max_steps} 步还没有给出最终回答")
