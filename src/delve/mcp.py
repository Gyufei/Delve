import asyncio
import json
import os
import re
import sys
import threading
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

from mcp import Client, Implementation, types as mcp_types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from pydantic import RootModel

from .tool import Tool

DEFAULT_TIMEOUT_MS = 30_000
MAX_TOOL_NAME = 64
MAX_TOOL_PAGES = 64

_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
_ENV_PATTERN = re.compile(r"\$\{(\w+)\}")
_INVALID_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_-]")


@dataclass
class McpServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    trust: bool = False
    protocol: str = "auto"


@dataclass
class McpConfig:
    mcp_servers: dict[str, McpServerConfig]


@dataclass
class McpServerStatus:
    name: str
    status: str
    protocol_version: str | None = None
    server_info: str | None = None
    tools: list[str] = field(default_factory=list)
    error: str | None = None


def expand_env(value: str, env: Mapping[str, str] | None = None) -> str:
    values = os.environ if env is None else env

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            raise ValueError(f"配置里用到了环境变量 {name}，但是没有设置")
        return values[name]

    return _ENV_PATTERN.sub(replace, value)


def _expand_all(value: Any, env: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return expand_env(value, env)
    if isinstance(value, list):
        return [_expand_all(item, env) for item in value]
    if isinstance(value, dict):
        return {key: _expand_all(item, env) for key, item in value.items()}
    return value


def _invalid(detail: str) -> ValueError:
    return ValueError(f"MCP 配置的格式不对：\n{detail}")


def _check_string_field(server: dict[str, Any], key: str, label: str) -> None:
    if key in server and not isinstance(server[key], str):
        raise _invalid(f"{label}.{key} 必须是字符串")


def _check_string_map(server: dict[str, Any], key: str, label: str) -> None:
    if key not in server:
        return
    value = server[key]
    if not isinstance(value, dict) or any(
        not isinstance(item, str) for item in value.values()
    ):
        raise _invalid(f"{label}.{key} 必须是字符串到字符串的对象")


def parse_mcp_config(
    data: Any, env: Mapping[str, str] | None = None
) -> McpConfig:
    values = os.environ if env is None else env
    if not isinstance(data, dict):
        raise _invalid("顶层必须是一个对象")
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        raise _invalid("缺少 mcpServers 字段，或者它不是对象")

    normalized: dict[str, dict[str, Any]] = {}
    for name, server in servers.items():
        label = f"mcpServers.{name}"
        if not isinstance(server, dict):
            raise _invalid(f"{label} 必须是一个对象")
        is_stdio = "command" in server
        is_http = "url" in server
        if not is_stdio and not is_http:
            raise _invalid(
                f"{label} 必须有 command（本地服务器）或者 url（远程服务器）"
            )
        item: dict[str, Any] = {}
        if is_stdio:
            if not isinstance(server.get("command"), str):
                raise _invalid(f"{label}.command 必须是字符串")
            item["command"] = server["command"]
            args = server.get("args")
            if args is not None:
                if not isinstance(args, list) or any(
                    not isinstance(arg, str) for arg in args
                ):
                    raise _invalid(f"{label}.args 必须是字符串数组")
                item["args"] = args
            _check_string_map(server, "env", label)
            if "env" in server:
                item["env"] = server["env"]
            _check_string_field(server, "cwd", label)
            if "cwd" in server:
                item["cwd"] = server["cwd"]
        else:
            if not isinstance(server.get("url"), str):
                raise _invalid(f"{label}.url 必须是字符串")
            item["url"] = server["url"]
            _check_string_map(server, "headers", label)
            if "headers" in server:
                item["headers"] = server["headers"]
        trust = server.get("trust", False)
        if not isinstance(trust, bool):
            raise _invalid(f"{label}.trust 必须是布尔值")
        item["trust"] = trust
        protocol = server.get("protocol", "auto")
        if protocol not in ("auto", "legacy"):
            raise _invalid(f"{label}.protocol 只能是 auto 或 legacy")
        item["protocol"] = protocol
        normalized[name] = item

    for name in normalized:
        if not _NAME_PATTERN.fullmatch(name):
            raise ValueError(
                f"MCP 服务器的名字「{name}」不行：只能用字母、数字、下划线和连字符"
            )

    expanded = _expand_all(normalized, values)
    configs: dict[str, McpServerConfig] = {}
    for name, item in expanded.items():
        if "url" in item:
            parsed = urlparse(item["url"])
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise _invalid(f"mcpServers.{name}.url 不是合法的网址：{item['url']}")
        configs[name] = McpServerConfig(
            name=name,
            command=item.get("command"),
            args=list(item.get("args") or []),
            env=dict(item.get("env") or {}),
            cwd=item.get("cwd"),
            url=item.get("url"),
            headers=dict(item.get("headers") or {}),
            trust=item["trust"],
            protocol=item["protocol"],
        )
    return McpConfig(mcp_servers=configs)


def load_mcp_config(
    path: str | Path, env: Mapping[str, str] | None = None
) -> McpConfig | None:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} 不是合法的 JSON：{error}") from None
    return parse_mcp_config(data, env)


def tool_name(server: str, tool: str) -> str:
    return _INVALID_NAME_CHARS.sub("_", f"{server}__{tool}")[:MAX_TOOL_NAME]


def format_tool_result(result: mcp_types.CallToolResult) -> str:
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, mcp_types.TextContent):
            parts.append(block.text)
        elif isinstance(block, (mcp_types.ImageContent, mcp_types.AudioContent)):
            label = "图片" if isinstance(block, mcp_types.ImageContent) else "音频"
            parts.append(f"[{label}：{block.mime_type}，没有显示]")
        elif isinstance(block, mcp_types.ResourceLink):
            parts.append(f"[资源链接：{block.name} {block.uri}]")
        elif isinstance(block, mcp_types.EmbeddedResource):
            resource = block.resource
            if isinstance(resource, mcp_types.TextResourceContents):
                parts.append(resource.text)
            elif isinstance(resource, mcp_types.BlobResourceContents):
                parts.append(f"[二进制资源：{resource.uri}，没有显示]")
            else:
                parts.append("[不认识的内容：resource]")
        else:
            kind = getattr(block, "type", "未知")
            parts.append(f"[不认识的内容：{kind}]")
    if not parts and result.structured_content is not None:
        return json.dumps(
            result.structured_content, ensure_ascii=False, separators=(",", ":")
        )
    return "\n".join(parts)


class _McpArguments(RootModel[dict[str, Any]]):
    pass


class McpClientProtocol(Protocol):
    def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> mcp_types.CallToolResult: ...


def wrap_mcp_tool(
    client: McpClientProtocol,
    server: str,
    definition: mcp_types.Tool,
    trust: bool = False,
) -> Tool:
    annotations = definition.annotations
    read_only = annotations is not None and annotations.read_only_hint is True
    description = definition.description or definition.title or definition.name
    input_schema = definition.input_schema
    if not isinstance(input_schema, dict):
        input_schema = {"type": "object"}

    def execute(input: Any, context: Any) -> str:
        arguments = input.root if isinstance(input, _McpArguments) else input
        result = client.call_tool(definition.name, arguments)
        text = format_tool_result(result)
        if result.is_error:
            raise ValueError(text or "MCP 服务器返回了错误，但没有说明原因")
        return text

    return Tool(
        name=tool_name(server, definition.name),
        description=f"[来自 MCP 服务器 {server}] {description}",
        schema=_McpArguments,
        execute=execute,
        requires_approval=not trust and not read_only,
        parameters=input_schema,
    )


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


@dataclass
class McpHost:
    tools: list[Tool]
    servers: list[McpServerStatus]
    _runtime: _Runtime | None = field(default=None, repr=False)
    _tasks: list[tuple[asyncio.Task[None], asyncio.Event]] = field(
        default_factory=list, repr=False
    )
    _closed: bool = field(default=False, repr=False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._runtime is not None and self._tasks:
                tasks = self._tasks

                async def shutdown() -> None:
                    for _, stop in tasks:
                        stop.set()
                    await asyncio.gather(
                        *(task for task, _ in tasks), return_exceptions=True
                    )

                self._runtime.run(shutdown())
        finally:
            if self._runtime is not None:
                self._runtime.stop()


def connect_mcp_servers(
    config: McpConfig,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    show_server_logs: bool = False,
) -> McpHost:
    entries = list(config.mcp_servers.items())
    if not entries:
        return McpHost(tools=[], servers=[])

    runtime = _Runtime()
    try:
        results, tasks = runtime.run(
            _start_all(runtime, entries, timeout_ms, show_server_logs)
        )
    except Exception:
        runtime.stop()
        raise

    tools: list[Tool] = []
    servers: list[McpServerStatus] = []
    for (name, _), result in zip(entries, results):
        if isinstance(result, _Failed):
            servers.append(
                McpServerStatus(
                    name=name,
                    status="failed",
                    tools=[],
                    error=result.error,
                )
            )
            continue
        started = result
        status = McpServerStatus(
            name=started.status.name,
            status=started.status.status,
            protocol_version=started.status.protocol_version,
            server_info=started.status.server_info,
            tools=list(started.status.tools),
            error=started.status.error,
        )
        for tool in started.tools:
            if any(existing.name == tool.name for existing in tools):
                status.error = f"工具名 {tool.name} 和别的工具重复了，没有加载"
                continue
            tools.append(tool)
        servers.append(status)
    return McpHost(
        tools=tools, servers=servers, _runtime=runtime, _tasks=tasks
    )
