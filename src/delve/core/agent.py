import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .prompts import SYSTEM_PROMPT
from .tool import (
    ApprovalRequest,
    Tool,
    ToolContext,
    ToolResult,
    run_tool_calls,
    to_tool_definition,
)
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


@dataclass
class _Decision:
    action: Action
    outcome: Outcome = "ok"
    code: AgentCode | None = None


@dataclass
class AgentResult:
    outcome: Outcome
    code: AgentCode | None
    answer: str
    finish_reason: str
    steps: int
    usage: Usage
    messages: list[Message]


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

    def run(self, question: str) -> AgentResult:
        if self.history:
            messages: list[Message] = [*self.history, UserMessage(content=question)]
        else:
            messages = [
                SystemMessage(content=self.system_prompt),
                UserMessage(content=question),
            ]
        options = ChatOptions(on_text=self.on_text, on_reasoning=self.on_reasoning)
        seen: dict[str, int] = {}
        usage = empty_usage()
        tool_errors = 0
        answer = ""
        finish_reason = ""
        steps = 0
        pending: list[ToolCall] = []

        def finish(
            outcome: Outcome, code: AgentCode | None = None
        ) -> AgentResult:
            for call in pending:
                messages.append(
                    ToolMessage(tool_call_id=call.id, content="没有执行：Agent 已经停止")
                )
            return AgentResult(
                outcome=outcome,
                code=code,
                answer=answer,
                finish_reason=finish_reason,
                steps=steps,
                usage=usage,
                messages=messages,
            )

        while steps < self.max_steps:
            steps += 1
            # 每一步都重新生成工具定义：search_tools 可能刚往 tools 里加了新工具
            tools = [to_tool_definition(tool) for tool in self.tools]
            result = self.model.chat(
                ChatRequest(messages=messages, tools=tools or None),
                options,
            )
            usage = add_usage(usage, result.usage)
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
                count = seen.get(key, 0) + 1
                if count > self.max_repeats:
                    return finish("blocked", "repeated_calls")
                seen[key] = count

            results = run_tool_calls(self.tools, calls, ToolContext(confirm=self.confirm))
            for call, tool_result in zip(calls, results):
                if self.on_tool_call:
                    self.on_tool_call(call, tool_result)
                messages.append(ToolMessage(tool_call_id=call.id, content=tool_result.content))
            pending = []

            action, tool_errors = _decide_tools(
                results, tool_errors, self.max_tool_errors
            )
            if action == "abort":
                return finish("blocked", "tool_error_limit")

        return finish("blocked", "max_steps")


def describe_status(result: AgentResult) -> str:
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
