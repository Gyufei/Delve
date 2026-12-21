import asyncio
import os
import sys
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from mcp import Client, Implementation, types as mcp_types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from ...core.tool import Tool
from .config import McpServerConfig, McpServerStatus
from .tools import wrap_mcp_tool

DEFAULT_TIMEOUT_MS = 30_000
MAX_TOOL_PAGES = 64


class _Runtime:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._started = threading.Event()
        self._thread = threading.Thread(target=self._thread_main, daemon=True)
        self._thread.start()

    def _thread_main(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._started.set()
        self._loop.run_forever()

    def run(self, coro: Any) -> Any:
        self._started.wait()
        if self._loop.is_closed():
            raise RuntimeError("MCP 事件循环已经关闭")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def stop(self) -> None:
        self._started.wait()
        if not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except RuntimeError:
                pass
        self._thread.join(timeout=2)
        if not self._thread.is_alive() and not self._loop.is_closed():
            try:
                self._loop.close()
            except RuntimeError:
                pass


class _SyncClient:
    def __init__(self, runtime: _Runtime, client: Client) -> None:
        self._runtime = runtime
        self._client = client

    def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> mcp_types.CallToolResult:
        return self._runtime.run(self._client.call_tool(name, arguments))


@dataclass
class _Started:
    tools: list[Tool]
    status: McpServerStatus


@dataclass
class _Failed:
    error: str


def _describe_error(error: BaseException) -> str:
    current: BaseException = error
    while isinstance(current, BaseExceptionGroup) and current.exceptions:
        current = current.exceptions[0]
    text = str(current).strip()
    if isinstance(current, OSError):
        return f"启动 MCP 服务器失败：{current}"
    return text or type(current).__name__


def _format_server_info(info: Implementation | None) -> str | None:
    if info is None:
        return None
    name = getattr(info, "name", None)
    version = getattr(info, "version", None)
    if isinstance(name, str) and isinstance(version, str):
        return f"{name} {version}"
    return None


async def _list_tools(client: Client) -> list[mcp_types.Tool]:
    if client.server_capabilities.tools is None:
        return []
    tools: list[mcp_types.Tool] = []
    cursor: str | None = None
    for _ in range(MAX_TOOL_PAGES):
        result = (
            await client.list_tools(cursor=cursor)
            if cursor
            else await client.list_tools()
        )
        tools.extend(result.tools)
        cursor = result.next_cursor
        if not cursor:
            break
    return tools


async def _run_server(
    runtime: _Runtime,
    name: str,
    config: McpServerConfig,
    timeout_ms: int,
    show_logs: bool,
    ready: asyncio.Future[_Started | _Failed],
    stop: asyncio.Event,
) -> None:
    try:
        async with AsyncExitStack() as stack:
            if config.command is not None:
                if show_logs:
                    errlog = sys.stderr
                else:
                    errlog = stack.enter_context(
                        open(os.devnull, "w", encoding="utf-8")
                    )
                transport = stdio_client(
                    StdioServerParameters(
                        command=config.command,
                        args=config.args,
                        env=dict(config.env) if config.env else None,
                        cwd=config.cwd,
                    ),
                    errlog=errlog,
                )
            elif config.url is not None:
                http_client = create_mcp_http_client(
                    headers=dict(config.headers) if config.headers else None
                )
                await stack.enter_async_context(http_client)
                transport = streamable_http_client(
                    config.url, http_client=http_client
                )
            else:
                raise ValueError(f"MCP 服务器 {name} 没有配置 command 或 url")
            client = Client(
                transport,
                mode=config.protocol,
                client_info=Implementation(name="delve", version="0.1.0"),
                read_timeout_seconds=timeout_ms / 1000,
            )
            await stack.enter_async_context(client)
            definitions = await _list_tools(client)
            sync_client = _SyncClient(runtime, client)
            tools = [
                wrap_mcp_tool(sync_client, name, definition, config.trust)
                for definition in definitions
            ]
            status = McpServerStatus(
                name=name,
                status="connected",
                protocol_version=client.protocol_version,
                server_info=_format_server_info(client.server_info),
                tools=[item.name for item in definitions],
            )
            if not ready.done():
                ready.set_result(_Started(tools=tools, status=status))
            await stop.wait()
    except Exception as error:
        if not ready.done():
            ready.set_result(_Failed(_describe_error(error)))
    except BaseException as error:
        if not ready.done():
            ready.set_result(_Failed(_describe_error(error)))
        raise


async def _start_all(
    runtime: _Runtime,
    entries: list[tuple[str, McpServerConfig]],
    timeout_ms: int,
    show_logs: bool,
) -> tuple[list[_Started | _Failed], list[tuple[asyncio.Task[None], asyncio.Event]]]:
    loop = asyncio.get_running_loop()
    tasks: list[tuple[asyncio.Task[None], asyncio.Event]] = []
    readies: list[asyncio.Future[_Started | _Failed]] = []
    for name, config in entries:
        ready: asyncio.Future[_Started | _Failed] = loop.create_future()
        stop = asyncio.Event()
        task = loop.create_task(
            _run_server(runtime, name, config, timeout_ms, show_logs, ready, stop)
        )
        tasks.append((task, stop))
        readies.append(ready)
    results = await asyncio.gather(*readies)
    return list(results), tasks
