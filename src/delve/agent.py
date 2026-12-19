import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .tool import (
    ApprovalRequest,
    Tool,
    ToolContext,
    ToolResult,
    run_tool_calls,
    to_tool_definition,
)
from .types import (
    ChatOptions,
    ChatRequest,
    Message,
    Model,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from .usage import Usage, add_usage, empty_usage

SYSTEM_PROMPT = "你是一个能使用工具的助手。能用工具得到准确结果时就用工具，不要猜。"

NORMAL = {"stop", "tool_calls"}
TRUNCATED = {"length", "model_context_window_exceeded"}
BLOCKED = {"content_filter", "sensitive"}

AgentStatus = Literal[
    "completed",
    "max_steps",
    "repeated_calls",
    "tool_errors",
    "truncated",
    "blocked",
    "unexpected",
]


@dataclass
class AgentResult:
    status: AgentStatus
    answer: str
    finish_reason: str
    steps: int
    usage: Usage
    messages: list[Message]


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
        definitions = [to_tool_definition(tool) for tool in self.tools]
        options = ChatOptions(on_text=self.on_text, on_reasoning=self.on_reasoning)
        seen: dict[str, int] = {}
        usage = empty_usage()
        tool_errors = 0
        answer = ""
        finish_reason = ""
        steps = 0
        pending: list[ToolCall] = []

        def finish(status: AgentStatus) -> AgentResult:
            for call in pending:
                messages.append(
                    ToolMessage(tool_call_id=call.id, content="没有执行：Agent 已经停止")
                )
            return AgentResult(
                status=status,
                answer=answer,
                finish_reason=finish_reason,
                steps=steps,
                usage=usage,
                messages=messages,
            )

        while steps < self.max_steps:
            steps += 1
            result = self.model.chat(
                ChatRequest(messages=messages, tools=definitions or None),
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

            if finish_reason in TRUNCATED:
                return finish("truncated")
            if finish_reason in BLOCKED:
                return finish("blocked")
            if finish_reason not in NORMAL:
                return finish("unexpected")
            if not calls:
                return finish("completed" if answer.strip() else "unexpected")

            for call in calls:
                key = call_key(call)
                count = seen.get(key, 0) + 1
                if count > self.max_repeats:
                    return finish("repeated_calls")
                seen[key] = count

            results = run_tool_calls(self.tools, calls, ToolContext(confirm=self.confirm))
            for call, tool_result in zip(calls, results):
                if self.on_tool_call:
                    self.on_tool_call(call, tool_result)
                messages.append(ToolMessage(tool_call_id=call.id, content=tool_result.content))
            pending = []

            for tool_result in results:
                tool_errors = tool_errors + 1 if tool_result.is_error else 0
            if tool_errors >= self.max_tool_errors:
                return finish("tool_errors")

        return finish("max_steps")


def describe_status(result: AgentResult) -> str:
    if result.status == "completed":
        return ""
    if result.status == "max_steps":
        return f"调用了 {result.steps} 次模型还没有完成，已停止"
    if result.status == "repeated_calls":
        return "模型反复用同样的参数调用同一个工具，已停止"
    if result.status == "tool_errors":
        return "工具连续出错，已停止"
    if result.status == "truncated":
        return "回答达到了长度上限，被截断了"
    if result.status == "blocked":
        return "回答被内容审核拦截了"
    return f"模型异常停止（finish_reason：{result.finish_reason or '空'}）"
