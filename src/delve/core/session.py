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
from .trace import ActiveSpan, Attributes, Tracer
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
        tracer: Tracer | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.tracer = tracer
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
        if self.tracer is None:
            return self._compact(force=force)
        config = self._compact_config
        attributes: Attributes = {
            "delve.compact.force": force,
            "delve.compact.messages": len(self._messages),
        }
        if config is not None:
            attributes["delve.compact.threshold_tokens"] = config.threshold_tokens
            attributes["delve.compact.keep_recent_turns"] = config.keep_recent_turns
        with self.tracer.span("session.compact", attributes) as active:
            info = self._compact(force=force)
            self._finish_compact_span(active, info)
            return info

    def _finish_compact_span(
        self, active: ActiveSpan, info: CompactInfo | None
    ) -> None:
        if info is None:
            active.set_attributes({"delve.compact.skipped": True})
            active.mark_ok()
            return
        active.set_attributes(
            {
                "delve.compact.kind": info.kind,
                "delve.compact.before_tokens": info.before,
                "delve.compact.after_tokens": info.after,
                "delve.compact.pruned_outputs": info.pruned,
                "delve.compact.compacted_turns": info.compacted_turns,
            }
        )
        active.add_event(
            "compacted",
            {
                "kind": info.kind,
                "before": info.before,
                "after": info.after,
            },
        )
        active.mark_ok()

    def _compact(self, *, force: bool) -> CompactInfo | None:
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

    def _send(self, text: str, turn: TurnOptions) -> AgentResult:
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
            if self.tracer is not None:
                self.tracer.set_attributes(
                    {
                        "delve.context.system_tokens": report.system,
                        "delve.context.tools_tokens": report.tools,
                        "delve.context.history_tokens": report.history,
                        "delve.context.dynamic_tokens": report.dynamic,
                        "delve.context.question_tokens": report.question,
                        "delve.context.total_tokens": report.total,
                        "delve.context.limit_tokens": report.limit,
                        "delve.context.dropped_turns": report.dropped_turns,
                    }
                )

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
            tracer=self.tracer,
            trace_name=None,
        ).run(question)
        self._messages = result.messages
        self._turns += 1
        self._last_context = report
        return result

    def _finish_send_span(
        self, active: ActiveSpan, result: AgentResult
    ) -> None:
        attributes: Attributes = {
            "delve.session.turn": self._turns,
            "delve.agent.outcome": result.outcome,
            "delve.agent.steps": result.steps,
            "delve.agent.finish_reason": result.finish_reason,
            "delve.history.messages": len(self._messages),
            "gen_ai.usage.input_tokens": result.usage.input_tokens,
            "gen_ai.usage.output_tokens": result.usage.output_tokens,
            "delve.usage.cached_tokens": result.usage.cached_tokens,
            "delve.usage.reasoning_tokens": result.usage.reasoning_tokens,
        }
        if result.code:
            attributes["delve.agent.code"] = result.code
        active.set_attributes(attributes)
        if result.outcome == "paused":
            active.add_event("paused", {"steps": result.steps})
        elif result.outcome == "ok":
            active.mark_ok()
        else:
            active.mark_error(
                result.code or result.outcome,
                error_type=result.code or result.outcome,
            )
        result.trace_id = active.span.trace_id

    def send(self, text: str, options: TurnOptions | None = None) -> AgentResult:
        turn = options or TurnOptions()
        if self.tracer is None:
            return self._send(text, turn)
        attributes: Attributes = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "chat",
            "delve.session.turn": self._turns + 1,
            "delve.history.messages": len(self._messages),
        }
        with self.tracer.span(
            "invoke_agent chat", attributes
        ) as active:
            result = self._send(text, turn)
            self._finish_send_span(active, result)
            return result

    def clear(self) -> None:
        self._messages = []
