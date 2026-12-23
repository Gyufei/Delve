from datetime import datetime

import pytest

from delve.core.context import (
    ContextBudget,
    ContextOverflowError,
    ContextParts,
    DynamicSection,
    build_context,
    estimate_tokens,
    split_turns,
)
from delve.core.diagnostics import cache_stats
from delve.core.prompts import RESEARCH_PROMPT, date_section
from delve.core.types import AssistantMessage, SystemMessage, ToolCall, ToolCallFunction, ToolMessage, UserMessage
from delve.core.usage import Usage


def tool_call(call_id):
    return ToolCall(id=call_id, function=ToolCallFunction(name="calculator", arguments='{"expression":"1+1"}'))


def turn(index, size=100):
    return [
        UserMessage(content=f"第 {index} 个问题：{'问' * size}"),
        AssistantMessage(tool_calls=[tool_call(f"call_{index}")]),
        ToolMessage(tool_call_id=f"call_{index}", content=f"结果 {index}"),
        AssistantMessage(content=f"第 {index} 个回答：{'答' * size}"),
    ]


TOOLS = [
    {
        "type": "function",
        "function": {"name": "calculator", "description": "计算", "parameters": {"type": "object"}},
    }
]


def test_estimate_tokens_cjk_and_other():
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好世界") == 4
    assert estimate_tokens("hello world!") == 3
    assert estimate_tokens("MCP 服务器") == 4
    assert estimate_tokens("a") == 1
    assert estimate_tokens("你好，世界。") == 6


def test_split_turns_groups_from_user_and_skips_system():
    history = [SystemMessage(content="系统"), *turn(1), *turn(2)]
    turns = split_turns(history)
    assert len(turns) == 2
    assert [message.role for message in turns[0]] == ["user", "assistant", "tool", "assistant"]
    assert "第 2 个问题" in turns[1][0].content


def test_build_context_full_and_budget_dropping():
    history = [SystemMessage(content="旧的系统提示"), *turn(1), *turn(2), *turn(3)]
    parts = ContextParts(system="你是助手", tools=TOOLS, history=history, question="新问题")
    built = build_context(parts, ContextBudget(context_window=100_000))
    assert built.history[0] == SystemMessage(content="你是助手")
    assert built.history[1:] == history[1:]
    assert built.question == "新问题"
    assert built.report.dropped_turns == 0
    assert built.report.total <= built.report.limit

    built = build_context(parts, ContextBudget(context_window=600, reserve_output=0))
    assert built.report.dropped_turns == 1
    assert built.history[1:] == [*turn(2), *turn(3)]
    assert built.report.total <= 600

    tight = build_context(parts, ContextBudget(context_window=100, reserve_output=0))
    assert tight.history == [SystemMessage(content="你是助手")]
    with pytest.raises(ContextOverflowError):
        build_context(
            ContextParts(system="长" * 500, tools=TOOLS, history=history, question="问"),
            ContextBudget(context_window=400, reserve_output=0),
        )

    built = build_context(
        ContextParts(system="你是助手", tools=TOOLS, history=[], question="问"),
        ContextBudget(context_window=10_000),
    )
    assert built.report.limit == 6000


def test_build_context_dynamic_sections_priority_and_order():
    parts = ContextParts(
        system="你是助手",
        tools=TOOLS,
        history=[],
        dynamic=[
            DynamicSection(label="retrieved", content="资料" * 300, priority=1),
            DynamicSection(label="date", content="今天是 2026-11-02", priority=10),
            DynamicSection(label="memory", content="用户喜欢简短的回答", priority=5),
        ],
        question="新问题",
    )
    built = build_context(parts, ContextBudget(context_window=10_000, max_dynamic=100))
    assert built.question == (
        "<date>\n今天是 2026-11-02\n</date>\n"
        "<memory>\n用户喜欢简短的回答\n</memory>\n\n新问题"
    )
    assert built.report.dropped_sections == ["retrieved"]
    assert built.report.dynamic > 0


def test_cache_stats_and_date_section_and_prompt_stability():
    usage = Usage(input_tokens=1000)
    more = [Usage(input_tokens=1200, cached_tokens=900), Usage(input_tokens=1400, cached_tokens=1100)]
    stats = cache_stats([usage, *more])
    assert stats.input_tokens == 3600
    assert stats.cached_tokens == 2000
    assert stats.hit_rate == pytest.approx(2000 / 3600)
    assert cache_stats([]).hit_rate == 0

    section = date_section(datetime(2026, 11, 2))
    assert section.label == "date"
    assert section.content == "今天是 2026-11-02，星期一"
    assert section.priority == 10
    assert "今天是" not in RESEARCH_PROMPT
    assert "2026" not in RESEARCH_PROMPT
