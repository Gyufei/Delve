import itertools
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from .context import message_tokens, split_turns, tool_tokens
from .tool import Tool, ToolContext, to_tool_definition
from .types import (
    AssistantMessage,
    ChatRequest,
    Message,
    Model,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from .usage import Usage


@dataclass
class PruneOptions:
    keep_recent_turns: int = 2
    min_chars: int = 500


@dataclass
class PruneResult:
    messages: list[Message]
    pruned: int


def prune_tool_outputs(
    messages: list[Message], options: PruneOptions | None = None
) -> PruneResult:
    """把较早几轮里的长工具输出换成一行说明，不改动工具调用本身，也不修改传入的消息"""
    options = options or PruneOptions()
    system = [message for message in messages if message.role == "system"]
    turns = split_turns(messages)
    cutoff = len(turns) - options.keep_recent_turns
    pruned = 0
    kept: list[list[Message]] = []
    for index, turn in enumerate(turns):
        if index >= cutoff:
            kept.append(turn)
            continue
        updated: list[Message] = []
        for message in turn:
            if (
                isinstance(message, ToolMessage)
                and len(message.content) > options.min_chars
            ):
                pruned += 1
                updated.append(
                    ToolMessage(
                        tool_call_id=message.tool_call_id,
                        content=(
                            f"[已清理的旧工具输出：原来有 {len(message.content)} 个字符。"
                            "需要的话重新调用工具]"
                        ),
                    )
                )
            else:
                updated.append(message)
        kept.append(updated)
    flat: list[Message] = [*system]
    for turn in kept:
        flat.extend(turn)
    return PruneResult(messages=flat, pruned=pruned)


_OFFLOAD_COUNTER = itertools.count(1)


def offload_large_results(
    tools: list[Tool], workspace: str, *, max_chars: int = 4000, preview_chars: int = 800
) -> list[Tool]:
    """结果太长时写进工作目录的 .context/results/，上下文里只保留开头和文件位置"""

    def wrap(tool: Tool) -> Tool:
        original = tool.execute

        def execute(input: Any, context: ToolContext) -> Any:
            output = original(input, context)
            if output is None:
                return None
            if isinstance(output, str):
                text = output
            else:
                text = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
            if len(text) <= max_chars:
                return output
            relative = (
                f".context/results/{tool.name}-{int(time.time() * 1000)}-"
                f"{next(_OFFLOAD_COUNTER)}.md"
            )
            full = os.path.join(workspace, relative)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as file:
                file.write(text)
            return (
                f"{text[:preview_chars]}\n……\n"
                f"（结果太长，共 {len(text)} 个字符，完整内容已保存到 {relative}。"
                "需要后面的内容时，用 read_file 读这个文件）"
            )

        return Tool(
            name=tool.name,
            description=tool.description,
            schema=tool.schema,
            execute=execute,
            requires_approval=tool.requires_approval,
            parameters=tool.parameters,
        )

    return [wrap(tool) for tool in tools]


SUMMARY_PROMPT = """你负责把一段 Agent 和用户的对话压缩成摘要。压缩以后，原来的对话会被删掉，之后的工作只能依靠这份摘要，所以不能丢掉以后可能用到的信息。

按下面的格式写，没有的部分写「无」：

## 用户的目标
用户最终想要什么，有哪些要求和偏好。

## 已经确认的事实
查到的、用户告诉你的具体信息。数字、日期、名字、网址、文件路径要原样保留，不要概括成「一些数据」。注明来源编号，比如 [2]。

## 做过的事和决定
用过哪些工具、得出了什么结论、为什么这么决定。失败过的尝试也要写，免得重复。

## 还没完成的事
接下来要做什么，还有哪些问题没有答案。

只输出摘要本身，不要寒暄。"""

TRANSCRIPT_TOOL_CHARS = 1500
SUMMARY_ACK = "好的，我已经了解之前的进展，接着往下做。"


def format_transcript(turns: list[list[Message]]) -> str:
    lines: list[str] = []
    for turn in turns:
        for message in turn:
            if isinstance(message, UserMessage):
                lines.append(f"用户：{message.content}")
            elif isinstance(message, AssistantMessage):
                if message.content:
                    lines.append(f"助手：{message.content}")
                for call in message.tool_calls:
                    lines.append(
                        f"助手调用了工具 {call.function.name}，参数 {call.function.arguments}"
                    )
            elif isinstance(message, ToolMessage):
                content = message.content
                if len(content) > TRANSCRIPT_TOOL_CHARS:
                    content = f"{content[:TRANSCRIPT_TOOL_CHARS]}……（后面省略）"
                lines.append(f"工具结果：{content}")
    return "\n".join(lines)


@dataclass
class CompactResult:
    messages: list[Message]
    summary: str
    compacted_turns: int
    usage: Usage | None = None


def compact_history(
    messages: list[Message],
    model: Model,
    *,
    keep_recent_turns: int = 2,
) -> CompactResult:
    system = [message for message in messages if message.role == "system"]
    turns = split_turns(messages)
    cutoff = max(0, len(turns) - keep_recent_turns)
    if cutoff == 0:
        return CompactResult(messages=messages, summary="", compacted_turns=0)

    result = model.chat(
        ChatRequest(
            messages=[
                SystemMessage(content=SUMMARY_PROMPT),
                UserMessage(
                    content=(
                        "下面是要压缩的对话：\n\n"
                        f"{format_transcript(turns[:cutoff])}"
                    )
                ),
            ]
        )
    )
    summary = (result.message.content or "").strip()
    if not summary:
        raise RuntimeError("生成摘要失败：模型没有返回内容。原来的对话保持不变")
    compacted: list[Message] = [
        *system,
        UserMessage(
            content=(
                "<summary>\n这是之前对话的摘要，原来的对话已经删掉了：\n\n"
                f"{summary}\n</summary>"
            )
        ),
        AssistantMessage(content=SUMMARY_ACK),
    ]
    for turn in turns[cutoff:]:
        compacted.extend(turn)
    return CompactResult(
        messages=compacted,
        summary=summary,
        compacted_turns=cutoff,
        usage=result.usage,
    )


def history_tokens(messages: list[Message], tools: list[Tool]) -> int:
    return sum(message_tokens(message) for message in messages) + tool_tokens(
        [to_tool_definition(tool) for tool in tools]
    )


@dataclass
class Retention:
    ratio: float
    kept: list[str]
    lost: list[str]


def fact_retention(text: str, facts: list[str]) -> Retention:
    """检查关键事实还在不在；比较时去掉空白、不区分大小写"""
    def normalize(value: str) -> str:
        return re.sub(r"\s+", "", value).lower()

    haystack = normalize(text)
    kept = [fact for fact in facts if normalize(fact) in haystack]
    lost = [fact for fact in facts if fact not in kept]
    return Retention(
        ratio=len(kept) / len(facts) if facts else 1.0,
        kept=kept,
        lost=lost,
    )
