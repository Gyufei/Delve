from dataclasses import dataclass

from ..context import split_turns
from ..types import (
    AssistantMessage,
    ChatRequest,
    Message,
    Model,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from ..usage import Usage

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
