from dataclasses import dataclass

from ..context import message_tokens, split_turns, tool_tokens
from ..tool import Tool, to_tool_definition
from ..types import Message, ToolMessage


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


def history_tokens(messages: list[Message], tools: list[Tool]) -> int:
    return sum(message_tokens(message) for message in messages) + tool_tokens(
        [to_tool_definition(tool) for tool in tools]
    )
