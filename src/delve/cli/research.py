from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from ..core.agent import Agent, AgentResult
from ..core.context import format_question
from ..core.memory import MemoryStore, memory_section
from ..core.prompts import RESEARCH_PROMPT, date_section
from ..core.tool import ApprovalRequest, Tool, ToolResult
from ..core.types import Model, ToolCall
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


@dataclass
class ResearchResult:
    result: AgentResult
    answer: str
    text: str
    report: CitationReport
    researched: bool
    verification: ReviseResult | None = None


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
    max_steps: int = 15,
    verify: bool | VerifyConfig | dict[str, object] | None = None,
) -> ResearchResult:
    clock = now or (lambda: datetime.now().astimezone())
    verify_config = _verify_config(verify)
    dynamic = [date_section(clock())]
    if memory is not None:
        remembered = memory_section(memory)
        if remembered is not None:
            dynamic.append(remembered)
    result = Agent(
        model,
        tools,
        system_prompt=RESEARCH_PROMPT,
        max_steps=max_steps,
        on_text=on_text,
        on_reasoning=on_reasoning,
        on_tool_call=on_tool_call,
        confirm=confirm,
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
    return ResearchResult(
        result=result,
        answer=answer,
        text=append_references(answer, report.cited),
        report=report,
        researched=researched,
        verification=verification,
    )
