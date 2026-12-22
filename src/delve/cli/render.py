import json
from collections.abc import Callable
from typing import Any

from ..core.diagnostics import cache_stats
from ..core.session import CompactInfo
from ..core.tool import ToolResult
from ..core.types import ToolCall
from ..core.usage import Usage, format_usage
from ..llm.retry import ErrorKind, RetryInfo

RETRY_REASONS: dict[ErrorKind, str] = {
    "rate_limit": "请求太快被限流了",
    "server": "模型服务出错了",
    "timeout": "请求超时了",
    "network": "网络出错了",
    "quota": "额度不足",
    "context_length": "输入太长",
    "auth": "API Key 不对",
    "bad_request": "请求有问题",
    "aborted": "已取消",
    "unknown": "出错了",
}

ERROR_HINTS: dict[ErrorKind, str] = {
    "context_length": "对话太长了，超出了模型的上下文窗口。用 /clear 开始新的对话",
    "auth": "检查 .env 里的 API Key",
    "quota": "检查模型服务的账户余额",
}


def summarize(input: Any) -> str:
    value = input.model_dump() if hasattr(input, "model_dump") else input
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return f"{text[:200]}……" if len(text) > 200 else text


def retry_notice(info: RetryInfo) -> str:
    restart = "，回答会从头重新生成" if info.partial else ""
    return (
        f"\n（{RETRY_REASONS[info.kind]}，{info.delay_ms / 1000:.1f} 秒后"
        f"第 {info.attempt} 次重试{restart}）\n"
    )


def describe_compact(info: CompactInfo) -> str:
    if info.kind == "summary":
        return (
            f"（把较早的 {info.compacted_turns} 轮对话压缩成了摘要，"
            f"历史从约 {info.before} 减少到 {info.after} tokens）"
        )
    return (
        f"（清理了 {info.pruned} 个旧的工具输出，"
        f"历史从约 {info.before} 减少到 {info.after} tokens）"
    )


def format_totals(turns: int, usage: Usage, cost: float, priced_all: bool) -> str:
    money = ""
    if cost > 0:
        extra = "" if priced_all else "（有的调用没填单价，没算进去）"
        money = f" · 约 {cost:.4f} 元{extra}"
    hit_rate = cache_stats([usage]).hit_rate
    percent = int(hit_rate * 100 + 0.5)
    return f"{turns} 轮 · {format_usage(usage)} · 缓存命中率 {percent}%{money}"


def format_tool_call(call: ToolCall, tool_result: ToolResult) -> str:
    status = "✓" if tool_result.outcome == "ok" else "✗"
    first_line = tool_result.content.split("\n")[0]
    return f"{status} {call.function.name} {call.function.arguments}\n  {first_line}"


def create_printer(write: Callable[[str], None]) -> Callable[[str, str], None]:
    last_kind = ""

    def print_piece(kind: str, text: str) -> None:
        nonlocal last_kind
        if last_kind and last_kind != kind:
            write("\n\n")
        elif kind == "tool" and last_kind == "tool":
            write("\n")
        last_kind = kind
        write(f"\x1b[2m{text}\x1b[0m" if kind == "thinking" else text)

    return print_piece
