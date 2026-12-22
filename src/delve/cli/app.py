import math
import sys
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TextIO, cast

from dotenv import load_dotenv

from ..core.agent import describe_status
from ..core.context import ContextBudget
from ..core.prompts import RESEARCH_PROMPT, date_section
from ..core.session import CompactConfig, Session, TurnOptions
from ..core.tool import ApprovalRequest, Tool, offload_large_results
from ..core.types import Model
from ..core.usage import Usage, calc_cost, format_usage
from ..integrations.mcp import McpHost, connect_mcp_servers, load_mcp_config
from ..integrations.search import SearchProvider, search_provider_from_env
from ..integrations.web import SourceRegistry, create_source_registry, format_references
from ..llm.providers import Provider, create_model, provider_from_env
from ..llm.retry import RetryInfo, RetryOptions, classify_error, with_retry
from ..tools import create_tools
from .commands import CommandHandler
from .config import (
    context_window_from_env,
    docs_dir_from_env,
    mcp_config_from_env,
    price_of,
    workspace_dir_from_env,
)
from .render import (
    ERROR_HINTS,
    create_printer,
    describe_compact,
    format_tool_call,
    format_totals,
    retry_notice,
    summarize,
)

_UNSET = object()


def _create_docs_tools(docs_dir: Path, sources: SourceRegistry) -> list[Tool]:
    from ..rag.embeddings import create_openai_embedder, embedding_config_from_env
    from ..rag.hybrid import create_retriever
    from ..rag.indexer import index_directory
    from ..rag.vector_store import load_vector_store
    from ..tools.docs import DocsToolsOptions
    from ..tools.docs import create_docs_tools as make_docs_tools

    if not docs_dir.is_dir():
        raise RuntimeError(f"DOCS_DIR 指向的目录不存在：{docs_dir}")
    embedder = create_openai_embedder(embedding_config_from_env())
    index_file = docs_dir / ".rag" / "index.json"
    store = load_vector_store(index_file, embedder.name)
    stats = index_directory(docs_dir, store, embedder)
    if stats.added or stats.updated or stats.removed:
        store.save(index_file)
    return make_docs_tools(
        DocsToolsOptions(
            root=docs_dir,
            retriever=create_retriever(store, embedder),
            sources=sources,
        )
    )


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
    docs_dir = docs_dir_from_env()
    sources = create_source_registry()
    docs_tools = _create_docs_tools(docs_dir, sources) if docs_dir is not None else []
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
            write(retry_notice(info))

        return with_retry(create_model(name), RetryOptions(on_retry=on_retry))

    window = context_window if context_window is not None else context_window_from_env()
    # 太长的工具结果写进工作目录的 .context/results/，上下文里只放开头和文件的位置
    tools = offload_large_results(
        [
            *create_tools(workspace, search=resolved_search, sources=sources),
            *docs_tools,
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

    def totals() -> str:
        return format_totals(session.turns, session.usage, cost, priced_all)

    def count_cost(usage: Usage) -> None:
        nonlocal cost, priced_all
        price = price_of(commands.provider)
        if price:
            cost += calc_cost(usage, price)
        else:
            priced_all = False

    commands = CommandHandler(
        session=session,
        sources=sources,
        mcp=mcp,
        provider=current_provider,
        write=write,
        make_model=make_model,
        totals=totals,
    )

    approval_lock = threading.Lock()

    def confirm(request: ApprovalRequest) -> bool:
        with approval_lock:
            write(f"\n要执行 {request.tool} {summarize(request.input)}\n")
            answer = ask("允许吗？(y/N) ")
            return answer is not None and answer.strip().lower() in ("y", "yes")

    def run_turn(text: str) -> None:
        print_piece = create_printer(write)

        def on_tool_call(call, tool_result) -> None:
            print_piece("tool", format_tool_call(call, tool_result))

        try:
            result = session.send(
                text,
                TurnOptions(
                    on_reasoning=lambda piece: print_piece("thinking", piece),
                    on_text=lambda piece: print_piece("text", piece),
                    on_tool_call=on_tool_call,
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
            if result.outcome != "ok":
                write(f"\n\n（{describe_status(result)}）")
            write(
                f"\n\n本轮：{format_usage(result.usage, price_of(commands.provider))}\n"
            )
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
    docs_info = f" · 文档 {docs_dir}" if docs_dir is not None else ""
    write(
        f"delve · {session.model.name} · {search_info}{docs_info} · 工作目录 {workspace}\n"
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
            action = commands.handle(text)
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
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    workspace = workspace_dir_from_env()
    workspace.mkdir(parents=True, exist_ok=True)
    config = load_mcp_config(mcp_config_from_env())
    connection = connect_mcp_servers(config) if config is not None else None
    mcp = connection.value if connection is not None else None
    try:
        run_cli(sys.stdin, sys.stdout, str(workspace), mcp=mcp)
    finally:
        if mcp is not None:
            mcp.close()
