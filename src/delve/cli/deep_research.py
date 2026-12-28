import re
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from ..core.context import format_question
from ..core.parallel import Rejected, map_limit
from ..core.prompts import date_section
from ..core.tool import Tool
from ..core.trace import ActiveSpan, Attributes, Tracer
from ..core.types import ChatRequest, Model, SystemMessage, UserMessage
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
    question: str, model: Model
) -> tuple[ResearchPlan, Usage]:
    response = model.chat(
        ChatRequest(
            messages=[
                SystemMessage(content=DEEP_PLAN_PROMPT),
                UserMessage(content=question),
            ]
        )
    )
    return parse_plan(question, response.message.content or ""), response.usage


def write_report(
    question: str,
    findings: list[SubagentResult],
    model: Model,
    now: datetime,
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
        )
    )
    return (response.message.content or "").strip(), response.usage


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
    active.set_attributes(attributes)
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
    signal: threading.Event | None = None,
    tracer: Tracer | None = None,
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
    signal: threading.Event | None,
    tracer: Tracer | None,
) -> DeepResearchResult:
    clock = now or (lambda: datetime.now().astimezone())
    model = ensure_traced_model(model, tracer)
    resolved_sub_model = ensure_traced_model(sub_model or model, tracer)
    usage = DeepResearchUsage(
        plan=empty_usage(),
        subagents=empty_usage(),
        report=empty_usage(),
        verify=empty_usage(),
        total=empty_usage(),
    )

    def emit(event: DeepResearchEvent) -> None:
        if on_event is not None:
            on_event(event)

    def update_total() -> None:
        total = empty_usage()
        for part in (usage.plan, usage.subagents, usage.report, usage.verify):
            total = add_usage(total, part)
        usage.total = total

    with _span(
        tracer,
        "deep_research.plan",
        {"delve.deep_research.question_chars": len(question)},
    ) as active:
        plan, plan_usage = make_research_plan(question, model)
        usage.plan = plan_usage
        if active is not None:
            active.set_attributes(
                {
                    "delve.plan.fallback": plan.fallback,
                    "delve.plan.subquestion_count": len(plan.subquestions),
                    "delve.plan.usage.input_tokens": plan_usage.input_tokens,
                    "delve.plan.usage.output_tokens": plan_usage.output_tokens,
                }
            )
            active.mark_ok()
    emit(DeepResearchEvent(type="plan", plan=plan))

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
                            len(subquestions) if subquestions is not None else 0
                        ),
                    }
                )
                active.add_event(
                    "reviewed", {"action": plan_review.action}
                )
                active.mark_ok()
    else:
        subquestions = plan.subquestions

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
        )
    emit(
        DeepResearchEvent(type="investigate", subquestions=subquestions)
    )

    context = f"这是研究「{question}」的一部分"
    allowed_tools = subagent_tools(tools)

    def investigate(subquestion: str, index: int) -> SubagentResult:
        result = run_subagent(
            SubagentTask(question=subquestion, context=context),
            SubagentOptions(
                model=resolved_sub_model,
                tools=allowed_tools,
                max_steps=subagent_steps,
                tracer=tracer,
                trace_attributes={
                    "delve.subagent.index": index + 1,
                    "delve.deep_research.subquestion_index": index + 1,
                },
            ),
        )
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
        settled = map_limit(subquestions, concurrency, investigate, signal)
        findings: list[SubagentResult] = []
        for index, item in enumerate(settled):
            if isinstance(item, Rejected):
                findings.append(
                    SubagentResult(
                        task=SubagentTask(
                            question=subquestions[index], context=context
                        ),
                        status="error",
                        findings="（没有执行）",
                        usage=empty_usage(),
                        steps=0,
                        tool_calls=0,
                    )
                )
            else:
                findings.append(item.value)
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
        report, report_usage = write_report(
            question, findings, model, clock()
        )
        usage.report = report_usage
        if active is not None:
            active.set_attributes(
                {
                    "delve.report.report_chars": len(report),
                    "gen_ai.usage.input_tokens": (
                        report_usage.input_tokens
                    ),
                    "gen_ai.usage.output_tokens": (
                        report_usage.output_tokens
                    ),
                }
            )
            active.mark_ok()

    verification: ReviseResult | None = None
    if verify_rounds > 0:
        verification = revise_until_supported(
            question,
            report,
            sources,
            model=model,
            max_rounds=verify_rounds,
            signal=signal,
            tracer=tracer,
            trace_name="deep_research.verify",
        )
        usage.verify = verification.usage
        report = verification.answer
        emit(DeepResearchEvent(type="verify", result=verification))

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
