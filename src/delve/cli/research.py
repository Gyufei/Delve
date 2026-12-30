from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from ..core.agent import Agent, AgentResult
from ..core.context import format_question
from ..core.injection import (
    SanitizeResult,
    TaintGuard,
    guard_tools,
    resolve_guard,
    sanitize_answer,
)
from ..core.memory import MemoryStore, memory_section
from ..core.permissions import PermissionPolicy
from ..core.prompts import ORCHESTRATOR_PROMPT, RESEARCH_PROMPT, date_section
from ..core.tool import ApprovalRequest, Tool, ToolResult
from ..core.trace import ActiveSpan, Attributes, Tracer
from ..core.types import Model, ToolCall
from ..core.usage import Usage, add_usage, empty_usage
from ..llm.trace import ensure_traced_model
from ..integrations.web import (
    CitationReport,
    ReviseResult,
    SourceRegistry,
    VerifyConfig,
    append_references,
    check_citations,
    revise_until_supported,
    used_research_tools,
)
from ..tools.subagent import (
    DelegateOptions,
    DelegateTool,
    SubagentConfig,
    SubagentEvent,
    SubagentResult,
    create_delegate_tool,
    subagent_tools,
    subagent_usage,
)


@dataclass
class ResearchUsage:
    main: Usage
    subagents: Usage
    total: Usage


@dataclass
class ResearchSecurity:
    guard: TaintGuard
    sanitized: SanitizeResult


@dataclass
class ResearchResult:
    result: AgentResult
    answer: str
    text: str
    report: CitationReport
    researched: bool
    usage: ResearchUsage
    verification: ReviseResult | None = None
    subagents: list[SubagentResult] = field(default_factory=list)
    trace_id: str | None = None
    security: ResearchSecurity | None = None


def _verify_config(
    verify: bool | VerifyConfig | dict[str, object] | None,
) -> VerifyConfig | None:
    if verify is None or verify is False:
        return None
    if verify is True:
        return VerifyConfig()
    if isinstance(verify, VerifyConfig):
        return verify
    if isinstance(verify, dict):
        data = dict(verify)
        if "maxRounds" in data and "max_rounds" not in data:
            data["max_rounds"] = data.pop("maxRounds")
        if "maxChars" in data and "max_chars" not in data:
            data["max_chars"] = data.pop("maxChars")
        return VerifyConfig(**data)
    raise TypeError("verify 要是 bool、VerifyConfig 或字典")


def _subagent_config(
    subagents: bool | SubagentConfig | dict[str, object] | None,
) -> SubagentConfig | None:
    if subagents is None or subagents is False:
        return None
    if subagents is True:
        return SubagentConfig()
    if isinstance(subagents, SubagentConfig):
        return subagents
    if isinstance(subagents, dict):
        data = dict(subagents)
        aliases = {
            "maxSteps": "max_steps",
            "maxChars": "max_chars",
            "maxTasks": "max_tasks",
        }
        for alias, name in aliases.items():
            if alias in data and name not in data:
                data[name] = data.pop(alias)
        return SubagentConfig(**data)
    raise TypeError("subagents 要是 bool、SubagentConfig 或字典")


def unique_tools(tools: list[Tool]) -> list[Tool]:
    seen: set[str] = set()
    unique: list[Tool] = []
    for tool in tools:
        if tool.name in seen:
            continue
        seen.add(tool.name)
        unique.append(tool)
    return unique


def _finish_research_span(
    active: ActiveSpan, result: ResearchResult
) -> None:
    attributes: Attributes = {
        "delve.research.researched": result.researched,
        "delve.research.citations_ok": result.report.ok,
        "delve.research.problem_count": len(result.report.problems),
        "delve.research.subagent_count": len(result.subagents),
        "delve.agent.outcome": result.result.outcome,
        "delve.agent.steps": result.result.steps,
        "gen_ai.usage.input_tokens": result.usage.total.input_tokens,
        "gen_ai.usage.output_tokens": result.usage.total.output_tokens,
        "delve.usage.cached_tokens": result.usage.total.cached_tokens,
        "delve.usage.reasoning_tokens": result.usage.total.reasoning_tokens,
    }
    if result.result.code:
        attributes["delve.agent.code"] = result.result.code
    if result.verification is not None:
        attributes["delve.research.verification_stopped"] = (
            result.verification.stopped
        )
        attributes["delve.research.verification_rounds"] = (
            result.verification.rounds
        )
    active.set_attributes(attributes)
    if result.result.outcome == "ok":
        active.mark_ok()
    else:
        active.mark_error(
            result.result.code or result.result.outcome,
            error_type=result.result.code or result.result.outcome,
        )
    result.trace_id = active.span.trace_id
    result.result.trace_id = active.span.trace_id


def research(
    question: str,
    *,
    model: Model,
    tools: list[Tool],
    sources: SourceRegistry,
    memory: MemoryStore | None = None,
    now: Callable[[], datetime] | None = None,
    on_text: Callable[[str], None] | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    on_tool_call: Callable[[ToolCall, ToolResult], None] | None = None,
    confirm: Callable[[ApprovalRequest], bool] | None = None,
    policy: PermissionPolicy | None = None,
    grants: set[str] | None = None,
    ask: Callable[[str, list[str] | None], str] | None = None,
    max_steps: int = 15,
    verify: bool | VerifyConfig | dict[str, object] | None = None,
    subagents: bool | SubagentConfig | dict[str, object] | None = None,
    on_subagent: Callable[[SubagentEvent], None] | None = None,
    system_prompt: str | None = None,
    tracer: Tracer | None = None,
    guard: TaintGuard | bool | None = None,
) -> ResearchResult:
    if tracer is None:
        return _research(
            question,
            model=model,
            tools=tools,
            sources=sources,
            memory=memory,
            now=now,
            on_text=on_text,
            on_reasoning=on_reasoning,
            on_tool_call=on_tool_call,
            confirm=confirm,
            policy=policy,
            grants=grants,
            ask=ask,
            max_steps=max_steps,
            verify=verify,
            subagents=subagents,
            on_subagent=on_subagent,
            system_prompt=system_prompt,
            tracer=None,
            guard=guard,
        )
    attributes: Attributes = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "research",
        "delve.research.max_steps": max_steps,
        "delve.research.question_chars": len(question),
        "delve.research.verify": verify is not None and verify is not False,
        "delve.research.subagents": (
            subagents is not None and subagents is not False
        ),
    }
    with tracer.span("invoke_agent research", attributes) as active:
        result = _research(
            question,
            model=model,
            tools=tools,
            sources=sources,
            memory=memory,
            now=now,
            on_text=on_text,
            on_reasoning=on_reasoning,
            on_tool_call=on_tool_call,
            confirm=confirm,
            policy=policy,
            grants=grants,
            ask=ask,
            max_steps=max_steps,
            verify=verify,
            subagents=subagents,
            on_subagent=on_subagent,
            system_prompt=system_prompt,
            tracer=tracer,
            guard=guard,
        )
        _finish_research_span(active, result)
        return result


def _research(
    question: str,
    *,
    model: Model,
    tools: list[Tool],
    sources: SourceRegistry,
    memory: MemoryStore | None,
    now: Callable[[], datetime] | None,
    on_text: Callable[[str], None] | None,
    on_reasoning: Callable[[str], None] | None,
    on_tool_call: Callable[[ToolCall, ToolResult], None] | None,
    confirm: Callable[[ApprovalRequest], bool] | None,
    policy: PermissionPolicy | None,
    grants: set[str] | None,
    ask: Callable[[str, list[str] | None], str] | None,
    max_steps: int,
    verify: bool | VerifyConfig | dict[str, object] | None,
    subagents: bool | SubagentConfig | dict[str, object] | None,
    on_subagent: Callable[[SubagentEvent], None] | None,
    system_prompt: str | None,
    tracer: Tracer | None,
    guard: TaintGuard | bool | None,
) -> ResearchResult:
    clock = now or (lambda: datetime.now().astimezone())
    verify_config = _verify_config(verify)
    subagent_config = _subagent_config(subagents)
    model = ensure_traced_model(model, tracer)
    sub_model = (
        ensure_traced_model(subagent_config.model, tracer)
        if subagent_config is not None and subagent_config.model is not None
        else model
    )
    judge_model = (
        ensure_traced_model(verify_config.judge, tracer)
        if verify_config is not None and verify_config.judge is not None
        else model
    )
    active_guard = resolve_guard(guard, sources)
    if active_guard is not None:
        active_guard.trust_text(question)
    active_tools = unique_tools(list(tools))
    if active_guard is not None:
        active_tools = guard_tools(active_tools, active_guard)
    resolved_prompt = system_prompt or (
        ORCHESTRATOR_PROMPT
        if subagent_config is not None
        else RESEARCH_PROMPT
    )
    delegate: DelegateTool | None = None
    if subagent_config is not None:
        delegate = create_delegate_tool(
            DelegateOptions(
                model=sub_model,
                tools=subagent_tools(active_tools),
                max_steps=subagent_config.max_steps,
                max_chars=subagent_config.max_chars,
                concurrency=subagent_config.concurrency,
                max_tasks=subagent_config.max_tasks,
                on_subagent=on_subagent,
                tracer=tracer,
            )
        )
        active_tools.append(delegate.tool)
    dynamic = [date_section(clock())]
    if memory is not None:
        remembered = memory_section(memory)
        if remembered is not None:
            dynamic.append(remembered)
    result = Agent(
        model,
        active_tools,
        system_prompt=resolved_prompt,
        max_steps=max_steps,
        on_text=on_text,
        on_reasoning=on_reasoning,
        on_tool_call=on_tool_call,
        confirm=confirm,
        policy=policy,
        grants=grants,
        ask=ask,
        tracer=tracer,
        trace_name=None,
    ).run(format_question(dynamic, question))
    researched = used_research_tools(result.messages)
    verification = (
        revise_until_supported(
            question,
            result.answer,
            sources,
            model=model,
            judge=judge_model if verify_config.judge is not None else None,
            max_rounds=verify_config.max_rounds,
            concurrency=verify_config.concurrency,
            max_chars=verify_config.max_chars,
            tracer=tracer,
        )
        if verify_config is not None and researched and result.outcome == "ok"
        else None
    )
    raw_answer = verification.answer if verification is not None else result.answer
    sanitized = (
        sanitize_answer(raw_answer, sources)
        if active_guard is not None
        else None
    )
    answer = sanitized.text if sanitized is not None else raw_answer
    if tracer is None:
        report = check_citations(answer, sources, researched=researched)
    else:
        with tracer.span(
            "research.citations",
            {
                "delve.research.researched": researched,
                "delve.answer.chars": len(answer),
            },
        ) as active:
            report = check_citations(answer, sources, researched=researched)
            active.set_attributes(
                {
                    "delve.citations.ok": report.ok,
                    "delve.citations.cited": len(report.cited),
                    "delve.citations.problems": len(report.problems),
                }
            )
            active.mark_ok()
    delegated = list(delegate.results) if delegate is not None else []
    main_usage = add_usage(
        result.usage,
        verification.usage if verification is not None else empty_usage(),
    )
    subagents_usage = subagent_usage(delegated)
    return ResearchResult(
        result=result,
        answer=answer,
        text=append_references(answer, report.cited),
        report=report,
        researched=researched,
        usage=ResearchUsage(
            main=main_usage,
            subagents=subagents_usage,
            total=add_usage(main_usage, subagents_usage),
        ),
        verification=verification,
        subagents=delegated,
        security=(
            ResearchSecurity(guard=active_guard, sanitized=sanitized)
            if active_guard is not None and sanitized is not None
            else None
        ),
    )
