from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from ..core.agent import Agent, describe_status
from ..core.deadline import Signal
from ..core.parallel import Rejected, map_limit
from ..core.prompts import SUBAGENT_PROMPT
from ..core.text import truncate
from ..core.tool import Tool, ToolContext, define_tool
from ..core.trace import ActiveSpan, Attributes, Tracer
from ..core.types import Model
from ..core.usage import Usage, add_usage, empty_usage

SUBAGENT_EXCLUDED = frozenset(
    {
        "write_file",
        "http_request",
        "remember",
        "forget",
        "update_plan",
        "delegate_research",
        "browser_open",
        "browser_click",
        "browser_type",
        "browser_read",
        "ask_user",
    }
)

SubagentStatus = Literal[
    "completed",
    "max_steps",
    "repeated_calls",
    "tool_error_limit",
    "truncated",
    "content_filter",
    "empty_answer",
    "unexpected_finish",
    "error",
]


@dataclass
class SubagentTask:
    question: str
    context: str | None = None


@dataclass
class SubagentResult:
    task: SubagentTask
    status: SubagentStatus
    findings: str
    usage: Usage
    steps: int
    tool_calls: int
    trace_id: str | None = None


@dataclass
class SubagentOptions:
    model: Model
    tools: list[Tool]
    max_steps: int = 8
    max_chars: int = 1500
    tracer: Tracer | None = None
    trace_attributes: Attributes | None = None
    signal: Signal | None = None


@dataclass
class SubagentConfig:
    model: Model | None = None
    max_steps: int = 8
    max_chars: int = 1500
    concurrency: int = 3
    max_tasks: int = 5


@dataclass
class SubagentEvent:
    type: Literal["start", "done"]
    index: int
    task: SubagentTask
    result: SubagentResult | None = None


def subagent_prompt(task: SubagentTask) -> str:
    if task.context:
        return f"子问题：{task.question}\n\n背景：{task.context}"
    return f"子问题：{task.question}"


def _finish_subagent_span(
    active: ActiveSpan, result: SubagentResult
) -> None:
    active.set_attributes(
        {
            "delve.subagent.status": result.status,
            "delve.agent.steps": result.steps,
            "delve.subagent.tool_calls": result.tool_calls,
            "delve.subagent.findings_chars": len(result.findings),
            "gen_ai.usage.input_tokens": result.usage.input_tokens,
            "gen_ai.usage.output_tokens": result.usage.output_tokens,
            "delve.usage.cached_tokens": result.usage.cached_tokens,
            "delve.usage.reasoning_tokens": result.usage.reasoning_tokens,
        }
    )
    if result.status == "completed":
        active.mark_ok()
    else:
        active.mark_error(result.status, error_type=result.status)
    result.trace_id = active.span.trace_id


def _execute_subagent(
    task: SubagentTask, options: SubagentOptions
) -> SubagentResult:
    tool_calls = 0

    def on_tool_call(_call: Any, _result: Any) -> None:
        nonlocal tool_calls
        tool_calls += 1

    result = Agent(
        options.model,
        options.tools,
        system_prompt=SUBAGENT_PROMPT,
        max_steps=options.max_steps,
        on_tool_call=on_tool_call,
        tracer=options.tracer,
        trace_name=None,
        signal=options.signal,
    ).run(subagent_prompt(task))
    status: SubagentStatus = (
        "completed"
        if result.outcome == "ok"
        else (result.code or "unexpected_finish")
    )
    findings = result.answer.strip()
    if result.outcome != "ok":
        reason = describe_status(result)
        findings = (
            f"{findings}\n（没有查完：{reason}）"
            if findings
            else f"（没有查完：{reason}）"
        )
    return SubagentResult(
        task=task,
        status=status,
        findings=truncate(findings, options.max_chars),
        usage=result.usage,
        steps=result.steps,
        tool_calls=tool_calls,
    )


def run_subagent(task: SubagentTask, options: SubagentOptions) -> SubagentResult:
    if options.tracer is None:
        try:
            return _execute_subagent(task, options)
        except Exception as error:
            return SubagentResult(
                task=task,
                status="error",
                findings=f"（出错了：{error}）",
                usage=empty_usage(),
                steps=0,
                tool_calls=0,
            )
    attributes: Attributes = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "subagent",
        "research.subquestion": task.question,
        "delve.subagent.context_chars": len(task.context or ""),
    }
    if options.trace_attributes:
        attributes.update(options.trace_attributes)
    with options.tracer.span(
        "invoke_agent subagent", attributes
    ) as active:
        try:
            result = _execute_subagent(task, options)
        except Exception as error:
            result = SubagentResult(
                task=task,
                status="error",
                findings=f"（出错了：{error}）",
                usage=empty_usage(),
                steps=0,
                tool_calls=0,
            )
            _finish_subagent_span(active, result)
            active.add_event("exception", {"message": str(error)[:300]})
            return result
        _finish_subagent_span(active, result)
        return result


def format_findings(results: list[SubagentResult]) -> str:
    return "\n\n".join(
        f"## 子问题 {index}：{result.task.question}\n"
        f"{result.findings or '（没有结论）'}"
        for index, result in enumerate(results, start=1)
    )


def subagent_tools(tools: list[Tool]) -> list[Tool]:
    return [tool for tool in tools if tool.name not in SUBAGENT_EXCLUDED]


def subagent_usage(results: list[SubagentResult]) -> Usage:
    total = empty_usage()
    for result in results:
        total = add_usage(total, result.usage)
    return total


@dataclass
class DelegateOptions(SubagentOptions):
    concurrency: int = 3
    max_tasks: int = 5
    on_subagent: Callable[[SubagentEvent], None] | None = None


@dataclass
class DelegateTool:
    tool: Tool
    results: list[SubagentResult]


class SubagentTaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        description="子问题，写得具体、能独立理解，比如「潮汐协议 3.0 的性能比 2.x 提升了多少」",
    )
    context: str | None = Field(
        default=None,
        description="子 Agent 需要知道的背景，比如原来的问题、已经知道的事",
    )


def _delegate_schema(max_tasks: int) -> type[BaseModel]:
    return create_model(
        "DelegateResearchInput",
        __config__=ConfigDict(extra="forbid"),
        tasks=(
            list[SubagentTaskInput],
            Field(
                min_length=1,
                max_length=max_tasks,
                description="要同时调研的子问题",
            ),
        ),
    )


def create_delegate_tool(options: DelegateOptions) -> DelegateTool:
    results: list[SubagentResult] = []

    def delegate_research(input: Any, _context: ToolContext) -> str:
        tasks = [
            SubagentTask(question=item.question, context=item.context)
            for item in input.tasks
        ]

        def run(task: SubagentTask, index: int) -> SubagentResult:
            if options.on_subagent is not None:
                options.on_subagent(
                    SubagentEvent(type="start", index=index, task=task)
                )
            trace_attributes: Attributes = {
                "delve.subagent.index": index + 1,
                "delve.subagent.batch_size": len(tasks),
            }
            if options.trace_attributes:
                trace_attributes.update(options.trace_attributes)
            result = run_subagent(
                task,
                SubagentOptions(
                    model=options.model,
                    tools=options.tools,
                    max_steps=options.max_steps,
                    max_chars=options.max_chars,
                    tracer=options.tracer,
                    trace_attributes=trace_attributes,
                ),
            )
            if options.on_subagent is not None:
                options.on_subagent(
                    SubagentEvent(
                        type="done", index=index, task=task, result=result
                    )
                )
            return result

        settled = map_limit(tasks, options.concurrency, run)
        batch: list[SubagentResult] = []
        for index, item in enumerate(settled):
            if isinstance(item, Rejected):
                reason = str(item.reason) or "已取消"
                batch.append(
                    SubagentResult(
                        task=tasks[index],
                        status="error",
                        findings=f"（没有执行：{reason}）",
                        usage=empty_usage(),
                        steps=0,
                        tool_calls=0,
                    )
                )
            else:
                batch.append(item.value)
        results.extend(batch)
        return (
            f"{format_findings(batch)}\n\n"
            "汇总时保留结论里的 [编号]。哪个子问题没有查到，就在回答里说明"
        )

    tool = define_tool(
        name="delegate_research",
        description=(
            f"把几个互不依赖的子问题同时交给子 Agent 去查，每个子 Agent 只交回精简的结论和来源编号。一次最多 {options.max_tasks} 个。"
            "子 Agent 看不到你的对话，子问题要写得能独立理解，需要的背景写进 context。子问题之间有先后依赖时，分几次调用"
        ),
        schema=_delegate_schema(options.max_tasks),
        execute=delegate_research,
    )
    return DelegateTool(tool=tool, results=results)
