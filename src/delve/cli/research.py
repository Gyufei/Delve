from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from ..core.agent import Agent, AgentResult
from ..core.context import format_question
from ..core.memory import MemoryStore, memory_section
from ..core.permissions import PermissionPolicy
from ..core.prompts import ORCHESTRATOR_PROMPT, RESEARCH_PROMPT, date_section
from ..core.tool import ApprovalRequest, Tool, ToolResult
from ..core.types import Model, ToolCall
from ..core.usage import Usage, add_usage, empty_usage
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
class ResearchResult:
    result: AgentResult
    answer: str
    text: str
    report: CitationReport
    researched: bool
    usage: ResearchUsage
    verification: ReviseResult | None = None
    subagents: list[SubagentResult] = field(default_factory=list)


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
) -> ResearchResult:
    clock = now or (lambda: datetime.now().astimezone())
    verify_config = _verify_config(verify)
    subagent_config = _subagent_config(subagents)
    active_tools = list(tools)
    resolved_prompt = system_prompt or (
        ORCHESTRATOR_PROMPT
        if subagent_config is not None
        else RESEARCH_PROMPT
    )
    delegate: DelegateTool | None = None
    if subagent_config is not None:
        delegate = create_delegate_tool(
            DelegateOptions(
                model=subagent_config.model or model,
                tools=subagent_tools(active_tools),
                max_steps=subagent_config.max_steps,
                max_chars=subagent_config.max_chars,
                concurrency=subagent_config.concurrency,
                max_tasks=subagent_config.max_tasks,
                on_subagent=on_subagent,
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
    ).run(format_question(dynamic, question))
    researched = used_research_tools(result.messages)
    verification = (
        revise_until_supported(
            question,
            result.answer,
            sources,
            model=model,
            judge=verify_config.judge,
            max_rounds=verify_config.max_rounds,
            concurrency=verify_config.concurrency,
            max_chars=verify_config.max_chars,
        )
        if verify_config is not None and researched and result.outcome == "ok"
        else None
    )
    answer = verification.answer if verification is not None else result.answer
    report = check_citations(answer, sources, researched=researched)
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
    )
