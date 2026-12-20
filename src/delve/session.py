from collections.abc import Callable
from dataclasses import dataclass

from .agent import SYSTEM_PROMPT, Agent, AgentResult
from .tool import ApprovalRequest, Tool, ToolResult
from .types import Message, Model, ToolCall
from .usage import Usage, add_usage, empty_usage


@dataclass
class TurnOptions:
    on_usage: Callable[[Usage], None] | None = None
    on_text: Callable[[str], None] | None = None
    on_reasoning: Callable[[str], None] | None = None
    on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None
    confirm: Callable[[ApprovalRequest], bool] | None = None


class Session:
    def __init__(
        self,
        model: Model,
        tools: list[Tool],
        *,
        max_steps: int = 10,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self._messages: list[Message] = []
        self._usage = empty_usage()
        self._turns = 0

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    @property
    def usage(self) -> Usage:
        return self._usage

    @property
    def turns(self) -> int:
        return self._turns

    def send(self, text: str, options: TurnOptions | None = None) -> AgentResult:
        turn = options or TurnOptions()

        def on_usage(call_usage: Usage) -> None:
            self._usage = add_usage(self._usage, call_usage)
            if turn.on_usage is not None:
                turn.on_usage(call_usage)

        result = Agent(
            self.model,
            self.tools,
            max_steps=self.max_steps,
            system_prompt=self.system_prompt,
            on_usage=on_usage,
            on_text=turn.on_text,
            on_reasoning=turn.on_reasoning,
            on_tool_call=turn.on_tool_call,
            history=self._messages,
            confirm=turn.confirm,
        ).run(text)
        self._messages = result.messages
        self._turns += 1
        return result

    def clear(self) -> None:
        self._messages = []
