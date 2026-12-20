import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from .types import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolDefinition,
    to_api_dict,
)
from .usage import Usage

CJK_PATTERN = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]"
)
MESSAGE_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    """粗略估算 token：中日韩字符每个算 1 个，其他字符每 4 个算 1 个，向上取整"""
    if not text:
        return 0
    cjk = len(CJK_PATTERN.findall(text))
    return cjk + math.ceil((len(text) - cjk) / 4)


def message_tokens(message: Message) -> int:
    total = MESSAGE_OVERHEAD + estimate_tokens(message.content or "")
    if isinstance(message, AssistantMessage):
        total += estimate_tokens(message.reasoning_content or "")
        for call in message.tool_calls:
            total += estimate_tokens(call.function.name)
            total += estimate_tokens(call.function.arguments)
    return total


def tool_tokens(tools: list[ToolDefinition]) -> int:
    return sum(
        estimate_tokens(json.dumps(tool, ensure_ascii=False, separators=(",", ":")))
        for tool in tools
    )


def split_turns(history: list[Message]) -> list[list[Message]]:
    """按轮分组，每轮从一条 user 消息开始；删历史时整轮删，避免拆开工具调用和结果"""
    turns: list[list[Message]] = []
    for message in history:
        if message.role == "system":
            continue
        if message.role == "user" or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns


@dataclass
class DynamicSection:
    label: str
    content: str
    priority: int = 0


@dataclass
class ContextBudget:
    context_window: int
    reserve_output: int = 4000
    max_dynamic: int | None = None


@dataclass
class ContextParts:
    system: str
    tools: list[ToolDefinition]
    history: list[Message]
    question: str
    dynamic: list[DynamicSection] | None = None


@dataclass
class ContextReport:
    system: int
    tools: int
    history: int
    dynamic: int
    question: int
    total: int
    limit: int
    dropped_turns: int
    dropped_sections: list[str] = field(default_factory=list)


@dataclass
class BuiltContext:
    history: list[Message]
    question: str
    report: ContextReport


class ContextOverflowError(Exception):
    pass


def format_question(sections: list[DynamicSection], question: str) -> str:
    if not sections:
        return question
    blocks = "\n".join(
        f"<{section.label}>\n{section.content}\n</{section.label}>"
        for section in sections
    )
    return f"{blocks}\n\n{question}"


def build_context(parts: ContextParts, budget: ContextBudget) -> BuiltContext:
    limit = budget.context_window - budget.reserve_output
    max_dynamic = (
        budget.max_dynamic
        if budget.max_dynamic is not None
        else math.floor(budget.context_window * 0.2)
    )

    system = message_tokens(SystemMessage(content=parts.system))
    tools = tool_tokens(parts.tools)
    fixed = system + tools + MESSAGE_OVERHEAD + estimate_tokens(parts.question)
    if fixed > limit:
        raise ContextOverflowError(
            f"system prompt、工具定义和问题一共约 {fixed} tokens，超过了输入的上限 {limit}"
        )

    dynamic_items = parts.dynamic or []
    ranked = sorted(
        enumerate(dynamic_items),
        key=lambda item: item[1].priority,
        reverse=True,
    )
    kept: set[int] = set()
    dropped_sections: list[str] = []
    dynamic = 0
    for index, section in ranked:
        cost = estimate_tokens(
            f"<{section.label}>\n{section.content}\n</{section.label}>\n"
        )
        if dynamic + cost <= max_dynamic and fixed + dynamic + cost <= limit:
            kept.add(index)
            dynamic += cost
        else:
            dropped_sections.append(section.label)
    # 放进去的动态信息保持调用方给的顺序
    sections = [section for index, section in enumerate(dynamic_items) if index in kept]
    question = format_question(sections, parts.question)

    # 历史从最新的一轮往前放，整轮保留：动态信息只出现在最后，上一轮请求才构成这一轮的前缀
    turns = split_turns(parts.history)
    remaining = limit - fixed - dynamic
    history_tokens = 0
    start = len(turns)
    while start > 0:
        cost = sum(message_tokens(message) for message in turns[start - 1])
        if cost > remaining:
            break
        remaining -= cost
        history_tokens += cost
        start -= 1

    question_tokens = MESSAGE_OVERHEAD + estimate_tokens(question) - dynamic
    history_messages: list[Message] = [SystemMessage(content=parts.system)]
    for turn in turns[start:]:
        history_messages.extend(turn)
    return BuiltContext(
        history=history_messages,
        question=question,
        report=ContextReport(
            system=system,
            tools=tools,
            history=history_tokens,
            dynamic=dynamic,
            question=question_tokens,
            total=system + tools + history_tokens + dynamic + question_tokens,
            limit=limit,
            dropped_turns=start,
            dropped_sections=dropped_sections,
        ),
    )


@dataclass
class CacheStats:
    input_tokens: int
    cached_tokens: int
    hit_rate: float


def cache_stats(usages: Iterable[Usage]) -> CacheStats:
    input_tokens = 0
    cached_tokens = 0
    for usage in usages:
        input_tokens += usage.input_tokens
        cached_tokens += usage.cached_tokens
    return CacheStats(
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        hit_rate=cached_tokens / input_tokens if input_tokens else 0.0,
    )


class RequestSnapshot(Protocol):
    messages: list[Message]


def _encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def first_difference(
    previous: RequestSnapshot, next: RequestSnapshot
) -> int | Literal["tools"]:
    """比较相邻两次请求从哪里开始不一样；后者以前者全部消息开头时返回 -1"""
    if _encode(getattr(previous, "tools", None) or []) != _encode(
        getattr(next, "tools", None) or []
    ):
        return "tools"
    for index, message in enumerate(previous.messages):
        if index >= len(next.messages):
            return index
        if _encode(to_api_dict(message)) != _encode(
            to_api_dict(next.messages[index])
        ):
            return index
    return -1
