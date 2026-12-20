from collections.abc import Callable
from dataclasses import dataclass

from .agent import SYSTEM_PROMPT, Agent, AgentResult
from .context import (
    ContextBudget,
    ContextParts,
    ContextReport,
    DynamicSection,
    build_context,
)
from .tool import ApprovalRequest, Tool, ToolResult, to_tool_definition
from .types import Message, Model, ToolCall
from .usage import Usage, add_usage, empty_usage


@dataclass
class TurnOptions:
    on_usage: Callable[[Usage], None] | None = None
    on_text: Callable[[str], None] | None = None
    on_reasoning: Callable[[str], None] | None = None
    on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None
    confirm: Callable[[ApprovalRequest], bool] | None = None
    dynamic: list[DynamicSection] | None = None


class Session:
    def __init__(
        self,
        model: Model,
        tools: list[Tool],
        *,
        max_steps: int = 10,
        system_prompt: str = SYSTEM_PROMPT,
        budget: ContextBudget | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.budget = budget
        self._messages: list[Message] = []
        self._usage = empty_usage()
        self._turns = 0
        self._last_context: ContextReport | None = None

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    @property
    def usage(self) -> Usage:
        return self._usage

    @property
    def turns(self) -> int:
        return self._turns

    @property
    def last_context(self) -> ContextReport | None:
        return self._last_context

    def send(self, text: str, options: TurnOptions | None = None) -> AgentResult:
        turn = options or TurnOptions()
        question = text
        history: list[Message] = self._messages
        report: ContextReport | None = None
        if self.budget is not None:
            built = build_context(
                ContextParts(
                    system=self.system_prompt,
                    tools=[to_tool_definition(tool) for tool in self.tools],
                    history=self._messages,
                    question=text,
                    dynamic=turn.dynamic,
                ),
                self.budget,
            )
            question = built.question
            history = built.history
            report = built.report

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
            history=history,
            confirm=turn.confirm,
        ).run(question)
        self._messages = result.messages
        self._turns += 1
        self._last_context = report
        return result

    def clear(self) -> None:
        self._messages = []
