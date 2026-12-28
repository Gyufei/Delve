import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from .deadline import DeadlineExceededError, Signal
from .permissions import PermissionPolicy
from .prompts import SYSTEM_PROMPT
from .tool import (
    ApprovalRequest,
    Interrupt,
    Tool,
    ToolContext,
    ToolResult,
    execute_tool,
    execute_traced_tool,
    run_tool_calls,
    to_tool_definition,
)
from .trace import ActiveSpan, Attributes, Tracer
from .types import (
    AssistantMessage,
    ChatOptions,
    ChatRequest,
    Message,
    Model,
    Outcome,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from .usage import Usage, add_usage, empty_usage

NORMAL = {"stop", "tool_calls"}
TRUNCATED = {"length", "model_context_window_exceeded"}
BLOCKED = {"content_filter", "sensitive"}

AgentCode = Literal[
    "max_steps",
    "repeated_calls",
    "tool_error_limit",
    "truncated",
    "content_filter",
    "empty_answer",
    "unexpected_finish",
]

Action = Literal["continue", "finish", "abort"]

Resolution = dict[str, Any]


@dataclass
class _Decision:
    action: Action
    outcome: Outcome = "ok"
    code: AgentCode | None = None


class PausedCall(BaseModel):
    call: ToolCall
    result: ToolResult | None = None
    interrupt: Interrupt | None = None


class PausedRun(BaseModel):
    messages: list[Message]
    calls: list[PausedCall]
    steps: int
    usage: Usage
    seen: list[tuple[str, int]]
    tool_errors: int


@dataclass
class AgentResult:
    outcome: Outcome
    code: AgentCode | None
    answer: str
    finish_reason: str
    steps: int
    usage: Usage
    messages: list[Message]
    paused: PausedRun | None = None
    trace_id: str | None = None


@dataclass
class _LoopState:
    messages: list[Message]
    steps: int
    usage: Usage
    seen: dict[str, int]
    tool_errors: int


def _decide_reply(reply: AssistantMessage, finish_reason: str) -> _Decision:
    if finish_reason in TRUNCATED:
        return _Decision("abort", "error", "truncated")
    if finish_reason in BLOCKED:
        return _Decision("abort", "blocked", "content_filter")
    if finish_reason not in NORMAL:
        return _Decision("abort", "error", "unexpected_finish")
    if not reply.tool_calls:
        if (reply.content or "").strip():
            return _Decision("finish", "ok")
        return _Decision("abort", "error", "empty_answer")
    return _Decision("continue")


def _decide_tools(
    results: list[ToolResult], consecutive_errors: int, max_tool_errors: int
) -> tuple[Action, int]:
    for result in results:
        consecutive_errors = (
            consecutive_errors + 1 if result.outcome == "error" else 0
        )
    action: Action = (
        "abort" if consecutive_errors >= max_tool_errors else "continue"
    )
    return action, consecutive_errors


def call_key(call: ToolCall) -> str:
    arguments = call.function.arguments
    try:
        arguments = json.dumps(
            json.loads(arguments), ensure_ascii=False, separators=(",", ":")
        )
    except json.JSONDecodeError:
        pass
    return f"{call.function.name} {arguments}"


class Agent:
    def __init__(
        self,
        model: Model,
        tools: list[Tool],
        *,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 10,
        max_repeats: int = 2,
        max_tool_errors: int = 3,
        on_usage: Callable[[Usage], None] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None,
        history: list[Message] | None = None,
        confirm: Callable[[ApprovalRequest], bool] | None = None,
        policy: PermissionPolicy | None = None,
        grants: set[str] | None = None,
        pausable: bool = False,
        ask: Callable[[str, list[str] | None], str] | None = None,
        tracer: Tracer | None = None,
        trace_name: str | None = "agent",
        trace_attributes: Attributes | None = None,
        signal: Signal | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_repeats = max_repeats
        self.max_tool_errors = max_tool_errors
        self.on_usage = on_usage
        self.on_text = on_text
        self.on_reasoning = on_reasoning
        self.on_tool_call = on_tool_call
        self.history = history
        self.confirm = confirm
        self.policy = policy
        self.grants = grants
        self.pausable = pausable
        self.ask = ask
        self.tracer = tracer
        self.trace_name = trace_name
        self.trace_attributes = trace_attributes
        self.signal = signal

    def _tool_context(self) -> ToolContext:
        return ToolContext(
            confirm=self.confirm,
            policy=self.policy,
            grants=self.grants,
            pausable=self.pausable,
            ask=self.ask,
            tracer=self.tracer,
        )

    def _finish_span(self, active: ActiveSpan, result: AgentResult) -> None:
        attributes: Attributes = {
            "gen_ai.operation.name": "invoke_agent",
            "delve.agent.outcome": result.outcome,
            "delve.agent.steps": result.steps,
            "delve.agent.finish_reason": result.finish_reason,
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

    def _run_traced[**P, R: AgentResult](
        self,
        fn: Callable[P, R],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        if self.tracer is None or self.trace_name is None:
            return fn(*args, **kwargs)
        attributes: Attributes = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": self.trace_name,
            "delve.agent.max_steps": self.max_steps,
            "delve.agent.pausable": self.pausable,
        }
        if self.trace_attributes:
            attributes.update(self.trace_attributes)
        with self.tracer.span(
            f"invoke_agent {self.trace_name}", attributes
        ) as active:
            result = fn(*args, **kwargs)
            self._finish_span(active, result)
            return result

    def _loop(
        self,
        state: _LoopState,
        resumed: tuple[list[ToolCall], list[ToolResult]] | None = None,
    ) -> AgentResult:
        if self.signal is not None and self.signal.is_set():
            raise DeadlineExceededError()
        options = ChatOptions(
            on_text=self.on_text,
            on_reasoning=self.on_reasoning,
            signal=self.signal,
        )
        messages = state.messages
        answer = ""
        finish_reason = ""
        pending: list[ToolCall] = []

        def finish(
            outcome: Outcome,
            code: AgentCode | None = None,
            paused: PausedRun | None = None,
        ) -> AgentResult:
            if paused is None:
                for call in pending:
                    messages.append(
                        ToolMessage(
                            tool_call_id=call.id,
                            content="没有执行：Agent 已经停止",
                        )
                    )
            return AgentResult(
                outcome=outcome,
                code=code,
                answer=answer,
                finish_reason=finish_reason,
                steps=state.steps,
                usage=state.usage,
                messages=messages,
                paused=paused,
            )

        def settle(
            calls: list[ToolCall], results: list[ToolResult]
        ) -> tuple[Outcome, AgentCode | None] | None:
            nonlocal pending
            for call, tool_result in zip(calls, results):
                if self.on_tool_call:
                    self.on_tool_call(call, tool_result)
                messages.append(
                    ToolMessage(tool_call_id=call.id, content=tool_result.content)
                )
            pending = []
            action, state.tool_errors = _decide_tools(
                results, state.tool_errors, self.max_tool_errors
            )
            if action == "abort":
                return ("blocked", "tool_error_limit")
            return None

        if resumed is not None:
            settled = settle(resumed[0], resumed[1])
            if settled is not None:
                return finish(*settled)

        while state.steps < self.max_steps:
            state.steps += 1
            # 每一步都重新生成工具定义：search_tools 可能刚往 tools 里加了新工具
            tools = [to_tool_definition(tool) for tool in self.tools]
            result = self.model.chat(
                ChatRequest(messages=messages, tools=tools or None),
                options,
            )
            state.usage = add_usage(state.usage, result.usage)
            if self.on_usage:
                self.on_usage(result.usage)
            reply = result.message
            messages.append(reply)
            answer = reply.content or ""
            finish_reason = result.finish_reason
            calls = reply.tool_calls
            pending = calls
            decision = _decide_reply(reply, finish_reason)
            if decision.action != "continue":
                return finish(decision.outcome, decision.code)

            for call in calls:
                key = call_key(call)
                count = state.seen.get(key, 0) + 1
                if count > self.max_repeats:
                    return finish("blocked", "repeated_calls")
                state.seen[key] = count

            results = run_tool_calls(
                self.tools, calls, self._tool_context()
            )
            if any(item.interrupt is not None for item in results):
                paused = PausedRun(
                    messages=list(messages),
                    calls=[
                        PausedCall(
                            call=call,
                            result=(
                                None
                                if tool_result.interrupt is not None
                                else tool_result
                            ),
                            interrupt=tool_result.interrupt,
                        )
                        for call, tool_result in zip(calls, results)
                    ],
                    steps=state.steps,
                    usage=state.usage,
                    seen=list(state.seen.items()),
                    tool_errors=state.tool_errors,
                )
                return finish("paused", paused=paused)

            settled = settle(calls, results)
            if settled is not None:
                return finish(*settled)

        return finish("blocked", "max_steps")

    def run(self, question: str) -> AgentResult:
        if self.history:
            messages: list[Message] = [*self.history, UserMessage(content=question)]
        else:
            messages = [
                SystemMessage(content=self.system_prompt),
                UserMessage(content=question),
            ]
        return self._run_traced(
            self._loop,
            _LoopState(
                messages=messages,
                steps=0,
                usage=empty_usage(),
                seen={},
                tool_errors=0,
            ),
        )

    def resume(
        self,
        paused: PausedRun,
        resolutions: dict[str, Resolution],
    ) -> AgentResult:
        return self._run_traced(
            self._resume,
            paused,
            resolutions,
        )

    def _resume(
        self,
        paused: PausedRun,
        resolutions: dict[str, Resolution],
    ) -> AgentResult:
        missing = [
            item
            for item in paused.calls
            if item.interrupt is not None
            and item.call.id not in resolutions
        ]
        if missing:
            ids = "、".join(item.call.id for item in missing)
            raise ValueError(f"还有 {len(missing)} 个工具调用在等答复：{ids}")
        if self.tracer is not None:
            self.tracer.add_event(
                "resumed",
                {"calls": len(paused.calls), "steps": paused.steps},
            )
        context = self._tool_context()
        results: list[ToolResult] = []
        for item in paused.calls:
            call = item.call
            if item.result is not None:
                results.append(item.result)
                continue
            interrupt = item.interrupt
            if interrupt is None:
                raise ValueError(f"工具调用 {call.id} 没有结果，也没有中断")
            resolution = resolutions[call.id]
            if interrupt.kind == "input":
                if "answer" not in resolution:
                    raise ValueError(
                        f"{call.id} 在等用户回答问题，答复要写成 {{ answer }}"
                    )
                results.append(
                    ToolResult(content=f"用户回答：{resolution['answer']}")
                )
                continue
            if "approved" not in resolution:
                raise ValueError(
                    f"{call.id} 在等用户批准，答复要写成 {{ approved }}"
                )
            if not resolution["approved"]:
                results.append(
                    ToolResult(
                        content=(
                            "用户没有同意执行这个操作。不要换个参数再试同样的操作，"
                            "可以换个办法，或者问问用户"
                        ),
                        outcome="blocked",
                        code="permission_denied",
                        metadata={"tool": call.function.name},
                    )
                )
                continue
            if resolution.get("always") and self.grants is not None:
                self.grants.add(call.function.name)
            tool = next(
                (item for item in self.tools if item.name == call.function.name),
                None,
            )
            if tool is None:
                results.append(
                    ToolResult(
                        content=f"工具 {call.function.name} 已经不在了",
                        outcome="error",
                        code="tool_not_found",
                        metadata={"tool": call.function.name},
                    )
                )
                continue
            try:
                parsed = tool.schema.model_validate(interrupt.input)
            except ValidationError as exc:
                results.append(
                    ToolResult(
                        content=f"工具执行出错：{exc}",
                        outcome="error",
                        code="invalid_arguments",
                        metadata={"tool": tool.name},
                    )
                )
                continue
            results.append(execute_traced_tool(tool, parsed, call, context))
        state = _LoopState(
            messages=list(paused.messages),
            steps=paused.steps,
            usage=paused.usage,
            seen=dict(paused.seen),
            tool_errors=paused.tool_errors,
        )
        return self._loop(
            state,
            resumed=([item.call for item in paused.calls], results),
        )


def resume_agent(
    paused: PausedRun,
    resolutions: dict[str, Resolution],
    agent: Agent,
) -> AgentResult:
    return agent.resume(paused, resolutions)


def describe_status(result: AgentResult) -> str:
    if result.outcome == "paused":
        return "暂停了，在等用户批准或者回答问题"
    if result.outcome == "ok":
        return ""
    if result.code == "max_steps":
        return f"调用了 {result.steps} 次模型还没有完成，已停止"
    if result.code == "repeated_calls":
        return "模型反复用同样的参数调用同一个工具，已停止"
    if result.code == "tool_error_limit":
        return "工具连续出错，已停止"
    if result.code == "truncated":
        return "回答达到了长度上限，被截断了"
    if result.code == "content_filter":
        return "回答被内容审核拦截了"
    if result.code == "empty_answer":
        return "模型没有返回内容"
    if result.code == "unexpected_finish":
        return f"模型异常停止（finish_reason：{result.finish_reason or '空'}）"
    return f"模型异常停止（finish_reason：{result.finish_reason or '空'}）"
