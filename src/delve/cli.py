import json
import math
import os
import sys
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO, cast

from dotenv import load_dotenv

from .agent import describe_status
from .compact import offload_large_results
from .context import ContextBudget, cache_stats
from .mcp import McpHost, connect_mcp_servers, load_mcp_config
from .prompts import RESEARCH_PROMPT, date_section
from .providers import PROVIDERS, Provider, create_model, provider_from_env
from .retry import ErrorKind, RetryInfo, RetryOptions, classify_error, with_retry
from .session import CompactConfig, CompactInfo, Session, TurnOptions
from .search import SearchProvider, search_provider_from_env
from .tool import ApprovalRequest
from .tools import create_tools
from .types import Model
from .usage import Price, Usage, calc_cost, format_usage, parse_price
from .web import create_source_registry, format_references

_UNSET = object()
DEFAULT_CONTEXT_WINDOW = 64_000

HELP = """命令：
  /model [openai|anthropic]  查看或切换协议，对话历史保留
  /cost                      查看这次会话的用量和花费
  /sources                   列出这次会话里搜到、读过的网页
  /mcp                       列出 MCP 服务器和它们的工具
  /context                   查看上一轮的上下文由哪些部分组成
  /compact                   把较早的对话压缩成摘要
  /clear                     清空对话历史，开始新的话题
  /help                      显示这段说明
  /exit                      退出（也可以按 Ctrl+D）
其他输入都会发给 Agent。回答的过程中按 Ctrl+C，可以中断这一轮。"""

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


def price_of(provider: Provider) -> Price | None:
    return parse_price(
        os.environ.get("ANTHROPIC_PRICE" if provider == "anthropic" else "OPENAI_PRICE")
    )


def context_window_from_env() -> int:
    raw = os.environ.get("CONTEXT_WINDOW", "").strip()
    if not raw:
        return DEFAULT_CONTEXT_WINDOW
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise ValueError(f"CONTEXT_WINDOW 要是正整数，现在填的是：{raw}")
    return value


def summarize(input: Any) -> str:
    value = input.model_dump() if hasattr(input, "model_dump") else input
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return f"{text[:200]}……" if len(text) > 200 else text


def run_cli(
    input_stream: TextIO,
    output_stream: TextIO,
    workspace: str,
    provider: Provider | None = None,
    search: SearchProvider | None | object = _UNSET,
    mcp: McpHost | None = None,
    context_window: int | None = None,
    now: Callable[[], datetime] | None = None,
) -> Session:
    def write(text: str) -> None:
        output_stream.write(text)
        output_stream.flush()

    terminal = bool(getattr(input_stream, "isatty", lambda: False)())
    current_provider = provider or provider_from_env()
    resolved_search = (
        search_provider_from_env()
        if search is _UNSET
        else cast(SearchProvider | None, search)
    )
    sources = create_source_registry()
    cost = 0.0
    priced_all = True

    def ask(prompt: str) -> str | None:
        write(prompt)
        line = input_stream.readline()
        if line == "":
            return None
        text = line.removesuffix("\n").removesuffix("\r")
        if not terminal:
            write(f"{text}\n")
        return text

    def make_model(name: Provider) -> Model:
        def on_retry(info: RetryInfo) -> None:
            restart = "，回答会从头重新生成" if info.partial else ""
            write(
                f"\n（{RETRY_REASONS[info.kind]}，{info.delay_ms / 1000:.1f} 秒后第 {info.attempt} 次重试{restart}）\n"
            )

        return with_retry(create_model(name), RetryOptions(on_retry=on_retry))

    window = (
        context_window
        if context_window is not None
        else context_window_from_env()
    )
    # 太长的工具结果写进工作目录的 .context/results/，上下文里只放开头和文件的位置
    tools = offload_large_results(
        [
            *create_tools(workspace, search=resolved_search, sources=sources),
            *(mcp.tools if mcp is not None else []),
        ],
        workspace,
    )
    session = Session(
        make_model(current_provider),
        tools,
        system_prompt=RESEARCH_PROMPT,
        budget=ContextBudget(context_window=window),
        compact=CompactConfig(threshold_tokens=math.floor(window * 0.6)),
    )
    clock = now or datetime.now

    def count_cost(usage: Usage) -> None:
        nonlocal cost, priced_all
        price = price_of(current_provider)
        if price:
            cost += calc_cost(usage, price)
        else:
            priced_all = False

    def totals() -> str:
        money = ""
        if cost > 0:
            extra = "" if priced_all else "（有的调用没填单价，没算进去）"
            money = f" · 约 {cost:.4f} 元{extra}"
        hit_rate = cache_stats([session.usage]).hit_rate
        percent = int(hit_rate * 100 + 0.5)
        return f"{session.turns} 轮 · {format_usage(session.usage)} · 缓存命中率 {percent}%{money}"

    approval_lock = threading.Lock()

    def confirm(request: ApprovalRequest) -> bool:
        with approval_lock:
            write(f"\n要执行 {request.tool} {summarize(request.input)}\n")
            answer = ask("允许吗？(y/N) ")
            return answer is not None and answer.strip().lower() in ("y", "yes")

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

    def handle_command(text: str) -> str | None:
        nonlocal current_provider
        parts = text.split()
        command = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        if command in ("/exit", "/quit"):
            return "exit"
        if command == "/help":
            write(f"{HELP}\n")
            return None
        if command == "/cost":
            write(f"{totals()}\n")
            return None
        if command == "/sources":
            items = sources.list()
            if items:
                lines = "\n".join(
                    f"[{item.id}] {item.title or '（无标题）'} {item.url}"
                    for item in items
                )
                write(f"{lines}\n")
            else:
                write("还没有搜到或读过网页\n")
            return None
        if command == "/mcp":
            if mcp is None or not mcp.servers:
                write(
                    "没有配置 MCP 服务器。在 mcp.json 里配置，或者用环境变量 MCP_CONFIG 指定配置文件\n"
                )
                return None
            for server in mcp.servers:
                if server.status == "failed":
                    write(
                        f"✗ {server.name}：连接失败，{server.error or '未知原因'}\n"
                    )
                    continue
                info = server.server_info or "未知"
                version = server.protocol_version or "未知"
                names = "、".join(server.tools) or "没有工具"
                write(f"✓ {server.name}（{info}，协议 {version}）：{names}\n")
                if server.error:
                    write(f"  {server.error}\n")
            return None
        if command == "/context":
            report = session.last_context
            if report is None:
                write("还没有对话\n")
                return None
            rows = [
                ("system prompt", report.system),
                ("工具定义", report.tools),
                ("对话历史", report.history),
                ("动态信息", report.dynamic),
                ("问题", report.question),
            ]
            for name, tokens in rows:
                write(f"{name:<14}{tokens:>7} tokens\n")
            write(f"{'合计（估算）':<12}{report.total:>7} / {report.limit} tokens\n")
            if report.dropped_turns:
                write(f"为了放进预算，删掉了最早的 {report.dropped_turns} 轮对话\n")
            if report.dropped_sections:
                write(f"放不下的动态信息：{'、'.join(report.dropped_sections)}\n")
            return None
        if command == "/compact":
            return "compact"
        if command == "/clear":
            session.clear()
            write("已清空对话历史，开始新的对话\n")
            return None
        if command == "/model":
            if not arg:
                write(
                    f"当前模型：{session.model.name}。可以切换的协议：{'、'.join(PROVIDERS)}\n"
                )
                return None
            if arg not in PROVIDERS:
                write(
                    f"不认识的协议：{arg}。可以切换的协议：{'、'.join(PROVIDERS)}\n"
                )
                return None
            try:
                session.model = make_model(arg)  # type: ignore[arg-type]
                current_provider = arg  # type: ignore[assignment]
                write(f"已切换到 {session.model.name}，对话历史保留\n")
            except Exception as error:
                write(f"切换失败：{error}\n")
            return None
        write(f"不认识的命令：{command}。输入 /help 查看可用的命令\n")
        return None

    def create_printer():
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

    def on_tool_call(call, tool_result, print_piece) -> None:
        status = "✗" if tool_result.is_error else "✓"
        first_line = tool_result.content.split("\n")[0]
        print_piece(
            "tool",
            f"{status} {call.function.name} {call.function.arguments}\n  {first_line}",
        )

    def run_turn(text: str) -> None:
        print_piece = create_printer()
        try:
            result = session.send(
                text,
                TurnOptions(
                    on_reasoning=lambda piece: print_piece("thinking", piece),
                    on_text=lambda piece: print_piece("text", piece),
                    on_tool_call=lambda call, tool_result: on_tool_call(
                        call, tool_result, print_piece
                    ),
                    on_usage=count_cost,
                    confirm=confirm,
                    dynamic=[date_section(clock())],
                    on_compact=lambda info: write(f"{describe_compact(info)}\n\n"),
                ),
            )
            references = format_references(result.answer, sources)
            if references.cited:
                lines = "\n".join(
                    f"[{source.id}] {source.title or '（无标题）'} {source.url}"
                    for source in references.cited
                )
                write(f"\n\n来源：\n{lines}")
            if references.unknown:
                ids = "".join(f"[{source_id}]" for source_id in references.unknown)
                write(f"\n\n（注意：回答里的 {ids} 不是查到过的来源）")
            if result.status != "completed":
                write(f"\n\n（{describe_status(result)}）")
            write(f"\n\n本轮：{format_usage(result.usage, price_of(current_provider))}\n")
        except KeyboardInterrupt:
            write("\n（已中断，这一轮不会记进对话历史）\n")
        except Exception as error:
            hint = ERROR_HINTS.get(classify_error(error).kind)
            suffix = f"。{hint}" if hint else ""
            write(f"\n（出错了：{error}{suffix}）\n")

    search_info = (
        f"搜索 {resolved_search.name}"
        if resolved_search
        else "没有配置搜索（见 .env.example 的 SEARCH_PROVIDER）"
    )
    write(
        f"delve · {session.model.name} · {search_info} · 工作目录 {workspace}\n"
        "输入 /help 查看命令\n"
    )
    if mcp is not None and mcp.servers:
        ok = sum(1 for server in mcp.servers if server.status == "connected")
        hint = "（用 /mcp 查看原因）" if ok < len(mcp.servers) else ""
        write(
            f"MCP 服务器：连上了 {ok}/{len(mcp.servers)} 个，共 {len(mcp.tools)} 个工具{hint}\n"
        )
    while True:
        try:
            line = ask("\n你 > ")
        except KeyboardInterrupt:
            break
        if line is None:
            break
        text = line.strip()
        if not text:
            continue
        if text.startswith("/"):
            action = handle_command(text)
            if action == "exit":
                break
            if action == "compact":
                try:
                    info = session.compact(force=True)
                    write(
                        f"{describe_compact(info)}\n"
                        if info is not None
                        else "对话还很短，不用压缩\n"
                    )
                except KeyboardInterrupt:
                    write("\n（已中断）\n")
                except Exception as error:
                    write(f"压缩失败：{error}\n")
            continue
        run_turn(text)
    write(f"\n再见！{totals()}\n")
    return session


def main() -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    workspace = Path(os.environ.get("AGENT_WORKSPACE") or "workspace").resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    config_path = os.environ.get("MCP_CONFIG") or "mcp.json"
    config = load_mcp_config(config_path)
    mcp = connect_mcp_servers(config) if config is not None else None
    try:
        run_cli(sys.stdin, sys.stdout, str(workspace), mcp=mcp)
    finally:
        if mcp is not None:
            mcp.close()
