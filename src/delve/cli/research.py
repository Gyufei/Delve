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
    SourceRegistry,
    append_references,
    check_citations,
    used_research_tools,
)


@dataclass
class ResearchResult:
    result: AgentResult
    text: str
    report: CitationReport
    researched: bool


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
) -> ResearchResult:
    clock = now or (lambda: datetime.now().astimezone())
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
    report = check_citations(result.answer, sources, researched=researched)
    return ResearchResult(
        result=result,
        text=append_references(result.answer, report.cited),
        report=report,
        researched=researched,
    )
