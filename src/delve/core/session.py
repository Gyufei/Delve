from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .agent import Agent, AgentResult
from .compact import (
    PruneOptions,
    compact_history,
    history_tokens,
    prune_tool_outputs,
)
from .context import (
    ContextBudget,
    ContextParts,
    ContextReport,
    DynamicSection,
    build_context,
)
from .permissions import PermissionPolicy
from .prompts import SYSTEM_PROMPT
from .tool import ApprovalRequest, Tool, ToolResult, to_tool_definition
from .types import Message, Model, ToolCall
from .usage import Usage, add_usage, empty_usage


@dataclass
class CompactInfo:
    kind: Literal["prune", "summary"]
    before: int
    after: int
    pruned: int
    compacted_turns: int


@dataclass
class CompactConfig:
    threshold_tokens: int
    keep_recent_turns: int = 2
    model: Model | None = None


@dataclass
class TurnOptions:
    on_usage: Callable[[Usage], None] | None = None
    on_text: Callable[[str], None] | None = None
    on_reasoning: Callable[[str], None] | None = None
    on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None
    confirm: Callable[[ApprovalRequest], bool] | None = None
    policy: PermissionPolicy | None = None
    grants: set[str] | None = None
    ask: Callable[[str, list[str] | None], str] | None = None
    dynamic: list[DynamicSection] | None = None
    on_compact: Callable[[CompactInfo], None] | None = None


@dataclass
class SessionRestore:
    messages: list[Message]
    usage: Usage
    turns: int


class Session:
    def __init__(
        self,
        model: Model,
        tools: list[Tool],
        *,
        max_steps: int = 10,
        system_prompt: str = SYSTEM_PROMPT,
        budget: ContextBudget | None = None,
        compact: CompactConfig | None = None,
        restore: SessionRestore | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.budget = budget
        self._compact_config = compact
        self._messages: list[Message] = (
            list(restore.messages) if restore is not None else []
        )
        self._usage = (
            Usage(
                input_tokens=restore.usage.input_tokens,
                cached_tokens=restore.usage.cached_tokens,
                output_tokens=restore.usage.output_tokens,
                reasoning_tokens=restore.usage.reasoning_tokens,
            )
            if restore is not None
            else empty_usage()
        )
        self._turns = restore.turns if restore is not None else 0
        self._last_context: ContextReport | None = None

    @property
    def messages(self) -> list[Message]:
        return self._messages

    @property
    def usage(self) -> Usage:
        return self._usage

    @property
    def turns(self) -> int:
        return self._turns

    @property
    def last_context(self) -> ContextReport | None:
        return self._last_context

    def compact(self, *, force: bool = False) -> CompactInfo | None:
        config = self._compact_config
        threshold = config.threshold_tokens if config is not None else 0
        keep_recent = config.keep_recent_turns if config is not None else 2
        model = (
            config.model
            if config is not None and config.model is not None
            else self.model
        )
        before = history_tokens(self._messages, self.tools)
        if not force and before <= threshold:
            return None
        pruned = prune_tool_outputs(
            self._messages, PruneOptions(keep_recent_turns=keep_recent)
        )
        next_messages = pruned.messages
        kind: Literal["prune", "summary"] = "prune"
        compacted_turns = 0
        if force or history_tokens(next_messages, self.tools) > threshold:
            result = compact_history(
                next_messages, model, keep_recent_turns=keep_recent
            )
            if result.usage is not None:
                self._usage = add_usage(self._usage, result.usage)
            if result.compacted_turns > 0:
                next_messages = result.messages
                kind = "summary"
                compacted_turns = result.compacted_turns
        if pruned.pruned == 0 and compacted_turns == 0:
            return None
        self._messages = next_messages
        return CompactInfo(
            kind=kind,
            before=before,
            after=history_tokens(next_messages, self.tools),
            pruned=pruned.pruned,
            compacted_turns=compacted_turns,
        )

    def send(self, text: str, options: TurnOptions | None = None) -> AgentResult:
        turn = options or TurnOptions()
        if self._compact_config is not None:
            info = self.compact()
            if info is not None and turn.on_compact is not None:
                turn.on_compact(info)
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
            policy=turn.policy,
            grants=turn.grants,
            ask=turn.ask,
        ).run(question)
        self._messages = result.messages
        self._turns += 1
        self._last_context = report
        return result

    def clear(self) -> None:
        self._messages = []
