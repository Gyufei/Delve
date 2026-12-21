import asyncio
from dataclasses import dataclass, field

from ...core.tool import Tool
from .client import (
    DEFAULT_TIMEOUT_MS,
    _Failed,
    _Runtime,
    _Started,
    _start_all,
)
from .config import McpConfig, McpServerStatus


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
