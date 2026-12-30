import re
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from ..core.checkpoint import Checkpoint
from ..core.context import format_question
from ..core.injection import (
    TaintGuard,
    guard_tools,
    resolve_guard,
    sanitize_answer,
)
from ..core.deadline import (
    Deadline,
    DeadlineExceededError,
    Signal,
    combine_signals,
    create_deadline,
    with_deadline,
)
from ..core.parallel import Rejected, map_limit
from ..core.prompts import date_section
from ..core.tool import Tool
from ..core.trace import ActiveSpan, Attributes, Tracer
from ..core.types import ChatOptions, ChatRequest, Model, SystemMessage, UserMessage
from ..core.usage import Usage, add_usage, empty_usage
from ..llm.trace import ensure_traced_model
from ..integrations.web import (
    CitationReport,
    ReviseResult,
    SourceRegistry,
    append_references,
    check_citations,
    revise_until_supported,
)
from ..tools.plan import parse_steps
from .research import ResearchSecurity, unique_tools
from ..tools.subagent import (
    SubagentOptions,
    SubagentResult,
    SubagentTask,
    run_subagent,
    subagent_tools,
    subagent_usage,
)

DEEP_PLAN_PROMPT = """你负责为一个深度研究问题制定调研计划：把它拆成几个可以同时、独立调研的子问题。
只输出 JSON，格式是 {"steps": ["子问题1", "子问题2"]}，不要别的文字。
- 2 到 5 个子问题，每个都写得具体、能独立理解：调研它的人看不到原来的问题，也看不到别的子问题
- 子问题之间不要重叠，合起来要能回答原来的问题
- 不要写「汇总」「写报告」这样的子问题，最后会统一写报告"""

REPORT_PROMPT = """你是研究助手，负责根据各个子问题的调研结论，写一份研究报告。用户消息里先是调研结论，最后是研究的问题。
报告用 Markdown，结构是：
# 标题（一句话概括问题）

## 结论
三到五句话，直接回答问题。

## 分析
按子问题分小节（### 小标题），写清楚依据。

## 没有查到的
哪些信息没有查到、哪些结论不确定。都查到了就写「无」。

要求：
- 只用调研结论里的信息。每个事实后面保留结论里的 [编号]，写在句子末尾；不要编造编号，不要列来源清单，程序会自动附上
- 不同来源说法不一致时，把两种说法都写出来，并说明各自的来源
- 用中文，不要客套话"""

MAX_SUBQUESTIONS = 5


@dataclass
class ResearchPlan:
    question: str
    subquestions: list[str]
    fallback: bool


@dataclass
class PlanReview:
    action: Literal["approve", "edit", "cancel"]
    subquestions: list[str] = field(default_factory=list)
    reason: str | None = None


@dataclass
class DeepResearchEvent:
    type: Literal["plan", "investigate", "subagent", "report", "verify"]
    plan: ResearchPlan | None = None
    subquestions: list[str] | None = None
    index: int | None = None
    result: SubagentResult | ReviseResult | None = None


@dataclass
class DeepResearchUsage:
    plan: Usage
    subagents: Usage
    report: Usage
    verify: Usage
    total: Usage


@dataclass
class DeepResearchResult:
    status: Literal["completed", "cancelled"]
    plan: ResearchPlan
    subquestions: list[str]
    findings: list[SubagentResult]
    report: str
    text: str
    citations: CitationReport
    usage: DeepResearchUsage
    verification: ReviseResult | None = None
    trace_id: str | None = None
    degraded: list[str] = field(default_factory=list)
    security: ResearchSecurity | None = None


def parse_plan(question: str, text: str) -> ResearchPlan:
    steps = parse_steps(text, MAX_SUBQUESTIONS)
    if not steps:
        return ResearchPlan(question=question, subquestions=[question], fallback=True)
    return ResearchPlan(question=question, subquestions=steps, fallback=False)


def apply_review(plan: ResearchPlan, review: PlanReview) -> list[str] | None:
    if review.action == "cancel":
        return None
    if review.action == "approve":
        return plan.subquestions
    edited = [
        item.strip() for item in review.subquestions if item.strip()
    ][:MAX_SUBQUESTIONS]
    return edited or None


def format_findings_for_report(findings: list[SubagentResult]) -> str:
    blocks: list[str] = []
    for index, finding in enumerate(findings, start=1):
        note = (
            ""
            if finding.status == "completed"
            else f"（这个子问题没有查完：{finding.status}）"
        )
        blocks.append(
            f"## 子问题 {index}：{finding.task.question}{note}\n"
            f"{finding.findings or '（没有结论）'}"
        )
    return "\n\n".join(blocks)


def make_research_plan(
    question: str,
    model: Model,
    *,
    signal: Signal | None = None,
) -> tuple[ResearchPlan, Usage]:
    response = model.chat(
        ChatRequest(
            messages=[
                SystemMessage(content=DEEP_PLAN_PROMPT),
                UserMessage(content=question),
            ]
        ),
        ChatOptions(signal=signal) if signal is not None else None,
    )
    return parse_plan(question, response.message.content or ""), response.usage


def write_report(
    question: str,
    findings: list[SubagentResult],
    model: Model,
    now: datetime,
    *,
    signal: Signal | None = None,
) -> tuple[str, Usage]:
    content = format_question(
        [date_section(now)],
        (
            f"调研结论：\n\n{format_findings_for_report(findings)}\n\n"
            f"研究的问题：{question}"
        ),
    )
    response = model.chat(
        ChatRequest(
            messages=[
                SystemMessage(content=REPORT_PROMPT),
                UserMessage(content=content),
            ]
        ),
        ChatOptions(signal=signal) if signal is not None else None,
    )
    return (response.message.content or "").strip(), response.usage


def _usage_to_dict(usage: Usage) -> dict[str, int]:
    return {
        "input_tokens": usage.input_tokens,
        "cached_tokens": usage.cached_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
    }


def _usage_from_dict(data: dict[str, Any]) -> Usage:
    return Usage(
        input_tokens=int(data.get("input_tokens", 0)),
        cached_tokens=int(data.get("cached_tokens", 0)),
        output_tokens=int(data.get("output_tokens", 0)),
        reasoning_tokens=int(data.get("reasoning_tokens", 0)),
    )


def _plan_to_dict(plan: ResearchPlan) -> dict[str, Any]:
    return {
        "question": plan.question,
        "subquestions": list(plan.subquestions),
        "fallback": plan.fallback,
    }


def _plan_from_dict(data: dict[str, Any]) -> ResearchPlan:
    return ResearchPlan(
        question=str(data.get("question", "")),
        subquestions=[str(item) for item in data.get("subquestions", [])],
        fallback=bool(data.get("fallback", False)),
    )


def _subagent_to_dict(result: SubagentResult) -> dict[str, Any]:
    return {
        "task": {
            "question": result.task.question,
            "context": result.task.context,
        },
        "status": result.status,
        "findings": result.findings,
        "usage": _usage_to_dict(result.usage),
        "steps": result.steps,
        "tool_calls": result.tool_calls,
        "trace_id": result.trace_id,
    }


def _subagent_from_dict(data: dict[str, Any]) -> SubagentResult:
    task_data = data.get("task") or {}
    return SubagentResult(
        task=SubagentTask(
            question=str(task_data.get("question", "")),
            context=task_data.get("context"),
        ),
        status=data.get("status", "error"),
        findings=str(data.get("findings", "")),
        usage=_usage_from_dict(data.get("usage") or {}),
        steps=int(data.get("steps", 0)),
        tool_calls=int(data.get("tool_calls", 0)),
        trace_id=data.get("trace_id"),
    )


@contextmanager
def _span(
    tracer: Tracer | None, name: str, attributes: Attributes
):
    if tracer is None:
        yield None
        return
    with tracer.span(name, attributes) as active:
        yield active


def _finish_deep_span(
    active: ActiveSpan, result: DeepResearchResult
) -> None:
    attributes: Attributes = {
        "delve.deep_research.status": result.status,
        "delve.deep_research.fallback_plan": result.plan.fallback,
        "delve.deep_research.subquestion_count": len(result.subquestions),
        "delve.deep_research.finding_count": len(result.findings),
        "delve.deep_research.report_chars": len(result.report),
        "delve.deep_research.citations_ok": result.citations.ok,
        "delve.deep_research.problem_count": len(result.citations.problems),
        "gen_ai.usage.input_tokens": result.usage.total.input_tokens,
        "gen_ai.usage.output_tokens": result.usage.total.output_tokens,
        "delve.usage.cached_tokens": result.usage.total.cached_tokens,
        "delve.usage.reasoning_tokens": result.usage.total.reasoning_tokens,
    }
    if result.verification is not None:
        attributes["delve.research.verification_stopped"] = (
            result.verification.stopped
        )
        attributes["delve.research.verification_rounds"] = (
            result.verification.rounds
        )
    attributes["delve.deep_research.degraded_count"] = len(result.degraded)
    active.set_attributes(attributes)
    if result.degraded:
        active.add_event(
            "degraded",
            {
                "count": len(result.degraded),
                "items": "；".join(result.degraded),
            },
        )
    active.add_event(
        "finished",
        {
            "status": result.status,
            "subquestions": len(result.subquestions),
        },
    )
    active.mark_ok()
    result.trace_id = active.span.trace_id


def deep_research(
    question: str,
    *,
    model: Model,
    tools: list[Tool],
    sources: SourceRegistry,
    sub_model: Model | None = None,
    review: Callable[[ResearchPlan], PlanReview] | None = None,
    concurrency: int = 3,
    subagent_steps: int = 8,
    verify_rounds: int = 1,
    on_event: Callable[[DeepResearchEvent], None] | None = None,
    now: Callable[[], datetime] | None = None,
    signal: Signal | None = None,
    tracer: Tracer | None = None,
    time_budget_ms: float | None = None,
    reserve_ms: float | None = None,
    checkpoint: Checkpoint | None = None,
    guard: TaintGuard | bool | None = None,
) -> DeepResearchResult:
    if tracer is None:
        return _deep_research(
            question,
            model=model,
            tools=tools,
            sources=sources,
            sub_model=sub_model,
            review=review,
            concurrency=concurrency,
            subagent_steps=subagent_steps,
            verify_rounds=verify_rounds,
            on_event=on_event,
            now=now,
            signal=signal,
            tracer=None,
            time_budget_ms=time_budget_ms,
            reserve_ms=reserve_ms,
            checkpoint=checkpoint,
            guard=guard,
        )
    attributes: Attributes = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "deep_research",
        "delve.deep_research.question_chars": len(question),
        "delve.deep_research.concurrency": concurrency,
        "delve.deep_research.subagent_steps": subagent_steps,
        "delve.deep_research.verify_rounds": verify_rounds,
    }
    with tracer.span(
        "invoke_agent deep_research", attributes
    ) as active:
        result = _deep_research(
            question,
            model=model,
            tools=tools,
            sources=sources,
            sub_model=sub_model,
            review=review,
            concurrency=concurrency,
            subagent_steps=subagent_steps,
            verify_rounds=verify_rounds,
            on_event=on_event,
            now=now,
            signal=signal,
            tracer=tracer,
            time_budget_ms=time_budget_ms,
            reserve_ms=reserve_ms,
            checkpoint=checkpoint,
            guard=guard,
        )
        _finish_deep_span(active, result)
        return result


def _deep_research(
    question: str,
    *,
    model: Model,
    tools: list[Tool],
    sources: SourceRegistry,
    sub_model: Model | None,
    review: Callable[[ResearchPlan], PlanReview] | None,
    concurrency: int,
    subagent_steps: int,
    verify_rounds: int,
    on_event: Callable[[DeepResearchEvent], None] | None,
    now: Callable[[], datetime] | None,
    signal: Signal | None,
    tracer: Tracer | None,
    time_budget_ms: float | None,
    reserve_ms: float | None,
    checkpoint: Checkpoint | None,
    guard: TaintGuard | bool | None,
) -> DeepResearchResult:
    clock = now or (lambda: datetime.now().astimezone())
    active_guard = resolve_guard(guard, sources)
    if active_guard is not None:
        active_guard.trust_text(question)
    deadline: Deadline | None = (
        create_deadline(time_budget_ms)
        if time_budget_ms is not None
        else None
    )
    reserve = (
        float(reserve_ms)
        if reserve_ms is not None
        else (time_budget_ms * 0.4 if time_budget_ms is not None else 0.0)
    )
    user_signal = signal
    overall_signal = (
        combine_signals(user_signal, deadline)
        if deadline is not None
        else user_signal
    )
    base_model = ensure_traced_model(model, tracer)
    resolved_sub_model = ensure_traced_model(sub_model or base_model, tracer)
    model_for_calls = (
        with_deadline(base_model, deadline)
        if deadline is not None
        else base_model
    )
    usage = DeepResearchUsage(
        plan=empty_usage(),
        subagents=empty_usage(),
        report=empty_usage(),
        verify=empty_usage(),
        total=empty_usage(),
    )
    degraded: list[str] = []

    def emit(event: DeepResearchEvent) -> None:
        if on_event is not None:
            on_event(event)

    def update_total() -> None:
        total = empty_usage()
        for part in (usage.plan, usage.subagents, usage.report, usage.verify):
            total = add_usage(total, part)
        usage.total = total

    def saved(key: str, fn: Callable[[], Any]) -> Any:
        if checkpoint is not None:
            return checkpoint.step(key, fn)
        return fn()

    def compute_plan() -> dict[str, Any]:
        with _span(
            tracer,
            "deep_research.plan",
            {"delve.deep_research.question_chars": len(question)},
        ) as active:
            plan_value, plan_usage = make_research_plan(
                question, model_for_calls, signal=overall_signal
            )
            if active is not None:
                active.set_attributes(
                    {
                        "delve.plan.fallback": plan_value.fallback,
                        "delve.plan.subquestion_count": len(
                            plan_value.subquestions
                        ),
                        "delve.plan.usage.input_tokens": plan_usage.input_tokens,
                        "delve.plan.usage.output_tokens": plan_usage.output_tokens,
                    }
                )
                active.mark_ok()
            return {
                "plan": _plan_to_dict(plan_value),
                "usage": _usage_to_dict(plan_usage),
            }

    plan_data = saved("plan", compute_plan)
    plan = _plan_from_dict(plan_data["plan"])
    usage.plan = _usage_from_dict(plan_data["usage"])
    emit(DeepResearchEvent(type="plan", plan=plan))

    cached_subquestions = (
        checkpoint.get("subquestions") if checkpoint is not None else None
    )
    if cached_subquestions is not None:
        subquestions = list(cached_subquestions)
    else:
        if review is not None:
            with _span(
                tracer,
                "deep_research.review",
                {
                    "delve.review.plan_subquestions": len(plan.subquestions),
                    "delve.review.fallback": plan.fallback,
                },
            ) as active:
                plan_review = review(plan)
                subquestions = apply_review(plan, plan_review)
                if active is not None:
                    active.set_attributes(
                        {
                            "delve.review.action": plan_review.action,
                            "delve.review.subquestion_count": (
                                len(subquestions)
                                if subquestions is not None
                                else 0
                            ),
                        }
                    )
                    active.add_event(
                        "reviewed", {"action": plan_review.action}
                    )
                    active.mark_ok()
        else:
            subquestions = plan.subquestions
        if subquestions is not None and checkpoint is not None:
            checkpoint.set("subquestions", subquestions)

    if subquestions is None:
        update_total()
        return DeepResearchResult(
            status="cancelled",
            plan=plan,
            subquestions=[],
            findings=[],
            report="",
            text="",
            citations=CitationReport(ok=True, cited=[], problems=[]),
            usage=usage,
            degraded=degraded,
        )
    emit(
        DeepResearchEvent(type="investigate", subquestions=subquestions)
    )

    context = f"这是研究「{question}」的一部分"
    guarded_tools = unique_tools(list(tools))
    if active_guard is not None:
        guarded_tools = guard_tools(guarded_tools, active_guard)
    allowed_tools = subagent_tools(guarded_tools)
    investigate_deadline = (
        deadline.within(deadline.remaining() - reserve)
        if deadline is not None
        else None
    )
    investigate_signal = combine_signals(
        overall_signal, investigate_deadline
    )
    investigate_model = (
        with_deadline(resolved_sub_model, investigate_deadline)
        if investigate_deadline is not None
        else resolved_sub_model
    )

    def investigate(subquestion: str, index: int) -> SubagentResult:
        key = f"subagent:{index}:{subquestion}"
        if checkpoint is not None:
            cached = checkpoint.get(key)
            if cached is not None:
                return _subagent_from_dict(cached)
        result = run_subagent(
            SubagentTask(question=subquestion, context=context),
            SubagentOptions(
                model=investigate_model,
                tools=allowed_tools,
                max_steps=subagent_steps,
                tracer=tracer,
                trace_attributes={
                    "delve.subagent.index": index + 1,
                    "delve.deep_research.subquestion_index": index + 1,
                },
                signal=investigate_signal,
            ),
        )
        if checkpoint is not None and result.status != "error":
            checkpoint.set(key, _subagent_to_dict(result))
        emit(
            DeepResearchEvent(
                type="subagent", index=index, result=result
            )
        )
        return result

    with _span(
        tracer,
        "deep_research.investigate",
        {
            "delve.investigate.subquestion_count": len(subquestions),
            "delve.investigate.concurrency": concurrency,
        },
    ) as active:
        settled = map_limit(
            subquestions, concurrency, investigate, investigate_signal
        )
        timed_out = (
            investigate_signal is not None
            and investigate_signal.is_set()
            and not (
                user_signal is not None and user_signal.is_set()
            )
        )
        findings: list[SubagentResult] = []
        for index, item in enumerate(settled):
            if isinstance(item, Rejected):
                result = SubagentResult(
                    task=SubagentTask(
                        question=subquestions[index], context=context
                    ),
                    status="error",
                    findings="（没有执行）",
                    usage=empty_usage(),
                    steps=0,
                    tool_calls=0,
                )
            else:
                result = item.value
            if timed_out and result.status == "error":
                result = SubagentResult(
                    task=result.task,
                    status=result.status,
                    findings="（时间预算用完了，没有查完）",
                    usage=result.usage,
                    steps=result.steps,
                    tool_calls=result.tool_calls,
                    trace_id=result.trace_id,
                )
                degraded.append(f"子问题 {index + 1} 超时，没有查完")
            findings.append(result)
        usage.subagents = subagent_usage(findings)
        if active is not None:
            completed = sum(
                1 for item in findings if item.status == "completed"
            )
            active.set_attributes(
                {
                    "delve.investigate.completed": completed,
                    "delve.investigate.failed": len(findings) - completed,
                    "gen_ai.usage.input_tokens": (
                        usage.subagents.input_tokens
                    ),
                    "gen_ai.usage.output_tokens": (
                        usage.subagents.output_tokens
                    ),
                }
            )
            active.mark_ok()

    emit(DeepResearchEvent(type="report"))

    def compute_report() -> dict[str, Any]:
        with _span(
            tracer,
            "deep_research.report",
            {
                "delve.report.finding_count": len(findings),
                "delve.report.findings_chars": sum(
                    len(item.findings) for item in findings
                ),
            },
        ) as active:
            report_value, report_usage = write_report(
                question,
                findings,
                model_for_calls,
                clock(),
                signal=overall_signal,
            )
            if active is not None:
                active.set_attributes(
                    {
                        "delve.report.report_chars": len(report_value),
                        "gen_ai.usage.input_tokens": (
                            report_usage.input_tokens
                        ),
                        "gen_ai.usage.output_tokens": (
                            report_usage.output_tokens
                        ),
                    }
                )
                active.mark_ok()
            return {
                "report": report_value,
                "usage": _usage_to_dict(report_usage),
            }

    report_data = saved("report", compute_report)
    report = str(report_data["report"])
    usage.report = _usage_from_dict(report_data["usage"])

    verification: ReviseResult | None = None
    time_for_verify = not (
        deadline is not None and deadline.remaining() < reserve / 2
    )
    if not time_for_verify:
        degraded.append("时间不够，跳过了核查")
    if time_for_verify and verify_rounds > 0:
        try:
            verification = revise_until_supported(
                question,
                report,
                sources,
                model=model_for_calls,
                max_rounds=verify_rounds,
                signal=overall_signal,
                tracer=tracer,
                trace_name="deep_research.verify",
            )
        except Exception as error:
            deadline_hit = deadline is not None and deadline.expired()
            user_cancelled = (
                user_signal is not None and user_signal.is_set()
            )
            if not deadline_hit or user_cancelled:
                raise
            verification = None
            degraded.append("核查超时，报告没有核查完")
        else:
            usage.verify = verification.usage
            report = verification.answer
            emit(DeepResearchEvent(type="verify", result=verification))

    sanitized = (
        sanitize_answer(report, sources)
        if active_guard is not None
        else None
    )
    if sanitized is not None:
        report = sanitized.text
    with _span(
        tracer,
        "deep_research.citations",
        {"delve.report.report_chars": len(report)},
    ) as active:
        citations = check_citations(report, sources, researched=True)
        if active is not None:
            active.set_attributes(
                {
                    "delve.citations.ok": citations.ok,
                    "delve.citations.cited": len(citations.cited),
                    "delve.citations.problems": len(citations.problems),
                }
            )
            active.mark_ok()
    update_total()
    return DeepResearchResult(
        status="completed",
        plan=plan,
        subquestions=subquestions,
        findings=findings,
        report=report,
        text=append_references(report, citations.cited),
        citations=citations,
        verification=verification,
        usage=usage,
        degraded=degraded,
        security=(
            ResearchSecurity(guard=active_guard, sanitized=sanitized)
            if active_guard is not None and sanitized is not None
            else None
        ),
    )

def save_report(
    workspace: str | Path,
    question: str,
    text: str,
    now: datetime | None = None,
) -> Path:
    current = now or datetime.now().astimezone()
    stamp = (
        f"{current.year:04d}{current.month:02d}{current.day:02d}-"
        f"{current.hour:02d}{current.minute:02d}"
    )
    slug = re.sub(r'[\\/:*?"<>|\s]+', "-", question)
    slug = re.sub(r"^-+|-+$", "", slug)[:30] or "report"
    directory = Path(workspace) / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stamp}-{slug}.md"
    path.write_text(f"{text}\n", encoding="utf-8")
    return path
