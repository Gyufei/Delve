import itertools
import json
import os
import re
import subprocess
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import RootModel

from .sse import parse_sse
from .tool import Tool

MODERN_PROTOCOL_VERSION = "2026-07-28"
LEGACY_PROTOCOL_VERSION = "2025-11-25"
CLIENT_INFO = {"name": "delve", "version": "0.1.0"}

PROTOCOL_VERSION_META_KEY = "io.modelcontextprotocol/protocolVersion"
CLIENT_INFO_META_KEY = "io.modelcontextprotocol/clientInfo"
CLIENT_CAPABILITIES_META_KEY = "io.modelcontextprotocol/clientCapabilities"
SERVER_INFO_META_KEY = "io.modelcontextprotocol/serverInfo"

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


def format_tool_result(result: Mapping[str, Any]) -> str:
    parts: list[str] = []
    content = result.get("content") or []
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind in ("image", "audio"):
            label = "图片" if kind == "image" else "音频"
            parts.append(f"[{label}：{block.get('mimeType', '')}，没有显示]")
        elif kind == "resource_link":
            parts.append(f"[资源链接：{block.get('name', '')} {block.get('uri', '')}]")
        elif kind == "resource":
            resource = block.get("resource")
            if isinstance(resource, dict) and "text" in resource:
                parts.append(str(resource.get("text", "")))
            elif isinstance(resource, dict):
                parts.append(f"[二进制资源：{resource.get('uri', '')}，没有显示]")
            else:
                parts.append("[不认识的内容：resource]")
        else:
            parts.append(f"[不认识的内容：{kind}]")
    if not parts and "structuredContent" in result:
        return json.dumps(
            result["structuredContent"], ensure_ascii=False, separators=(",", ":")
        )
    return "\n".join(parts)


class _McpArguments(RootModel[dict[str, Any]]):
    pass


class McpClientProtocol(Protocol):
    def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]: ...


def wrap_mcp_tool(
    client: McpClientProtocol,
    server: str,
    definition: Mapping[str, Any],
    trust: bool = False,
) -> Tool:
    annotations = definition.get("annotations")
    read_only = isinstance(annotations, dict) and annotations.get("readOnlyHint") is True
    description = definition.get("description")
    if description is None:
        description = definition.get("title")
    if description is None:
        description = definition.get("name", "")
    input_schema = definition.get("inputSchema")
    if not isinstance(input_schema, dict):
        input_schema = {"type": "object"}
    raw_name = str(definition.get("name", ""))

    def execute(input: Any, context: Any) -> str:
        arguments = input.root if isinstance(input, _McpArguments) else input
        result = client.call_tool(raw_name, arguments)
        text = format_tool_result(result)
        if result.get("isError"):
            raise ValueError(text or "MCP 服务器返回了错误，但没有说明原因")
        return text

    return Tool(
        name=tool_name(server, raw_name),
        description=f"[来自 MCP 服务器 {server}] {description}",
        schema=_McpArguments,
        execute=execute,
        requires_approval=not trust and not read_only,
        parameters=input_schema,
    )


class _Transport(Protocol):
    def set_protocol_version(self, version: str) -> None: ...

    def request(self, message: dict[str, Any], timeout_ms: int) -> dict[str, Any]: ...

    def notify(self, message: dict[str, Any], timeout_ms: int) -> None: ...

    def close(self) -> None: ...


def _default_env() -> dict[str, str]:
    keys = (
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "APPDATA",
        "HOMEDRIVE",
        "HOMEPATH",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "COMSPEC",
        "PATHEXT",
    )
    return {key: os.environ[key] for key in keys if key in os.environ}


class _Waiter:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.response: dict[str, Any] | None = None
        self.error: Exception | None = None


class _StdioTransport:
    def __init__(
        self,
        command: str,
        args: list[str],
        env: Mapping[str, str],
        cwd: str | None,
        show_logs: bool,
    ) -> None:
        child_env = _default_env()
        child_env.update(env)
        try:
            self._proc = subprocess.Popen(
                [command, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None if show_logs else subprocess.DEVNULL,
                cwd=cwd,
                env=child_env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            raise ValueError(f"启动 MCP 服务器失败：{error}") from None
        self._write_lock = threading.Lock()
        self._lock = threading.Lock()
        self._waiters: dict[Any, _Waiter] = {}
        self._closed_error: Exception | None = None
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def set_protocol_version(self, version: str) -> None:
        pass

    def _write_raw(self, message: dict[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._write_lock:
            try:
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                raise ValueError("MCP 服务器已退出") from None

    def _read_loop(self) -> None:
        error: Exception | None = None
        try:
            for line in self._proc.stdout:
                text = line.strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(message, dict):
                    continue
                if "method" in message:
                    if "id" in message:
                        try:
                            self._write_raw(
                                {
                                    "jsonrpc": "2.0",
                                    "id": message["id"],
                                    "error": {
                                        "code": -32601,
                                        "message": "Method not found",
                                    },
                                }
                            )
                        except ValueError:
                            pass
                    continue
                if "id" in message:
                    with self._lock:
                        waiter = self._waiters.pop(message["id"], None)
                    if waiter is not None:
                        waiter.response = message
                        waiter.event.set()
        except Exception as exc:
            error = exc
        finally:
            with self._lock:
                closed = ValueError("MCP 服务器已退出")
                if error is not None:
                    closed = ValueError(f"MCP 服务器读取出错：{error}")
                self._closed_error = closed
                for waiter in self._waiters.values():
                    waiter.error = closed
                    waiter.event.set()
                self._waiters.clear()

    def request(self, message: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        waiter = _Waiter()
        with self._lock:
            if self._closed_error is not None:
                raise self._closed_error
            self._waiters[message["id"]] = waiter
        try:
            self._write_raw(message)
        except Exception:
            with self._lock:
                self._waiters.pop(message["id"], None)
            raise
        if not waiter.event.wait(timeout_ms / 1000):
            with self._lock:
                self._waiters.pop(message["id"], None)
            raise ValueError(f"MCP 请求超时（{timeout_ms / 1000:g} 秒）")
        if waiter.error is not None:
            raise waiter.error
        if waiter.response is None:
            raise ValueError("MCP 服务器没有返回结果")
        return waiter.response

    def notify(self, message: dict[str, Any], timeout_ms: int) -> None:
        with self._lock:
            if self._closed_error is not None:
                raise self._closed_error
        self._write_raw(message)

    def close(self) -> None:
        with self._lock:
            closed = ValueError("MCP 连接已关闭")
            self._closed_error = closed
            for waiter in self._waiters.values():
                waiter.error = closed
                waiter.event.set()
            self._waiters.clear()
        proc = self._proc
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        self._reader.join(timeout=0.5)


def _is_modern_enveloped(message: Mapping[str, Any]) -> bool:
    if "method" not in message or "id" not in message:
        return False
    params = message.get("params")
    if not isinstance(params, dict):
        return False
    meta = params.get("_meta")
    return isinstance(meta, dict) and isinstance(
        meta.get(PROTOCOL_VERSION_META_KEY), str
    )


def _mcp_name_source(method: str, params: Mapping[str, Any]) -> str | None:
    if method in ("tools/call", "prompts/get"):
        name = params.get("name")
        return str(name) if name is not None else None
    if method == "resources/read":
        uri = params.get("uri")
        return str(uri) if uri is not None else None
    return None


class _HttpTransport:
    def __init__(self, url: str, headers: Mapping[str, str]) -> None:
        self._url = url
        self._headers = dict(headers)
        self._protocol_version: str | None = None
        self._session_id: str | None = None
        self._client = httpx.Client()

    def set_protocol_version(self, version: str) -> None:
        self._protocol_version = version

    def _build_headers(self, message: Mapping[str, Any]) -> httpx.Headers:
        headers = httpx.Headers(self._headers)
        if self._session_id:
            headers["mcp-session-id"] = self._session_id
        if self._protocol_version:
            headers["mcp-protocol-version"] = self._protocol_version
        method = message.get("method")
        if (
            isinstance(method, str)
            and message.get("id") is not None
            and _is_modern_enveloped(message)
        ):
            params = message.get("params") or {}
            meta = params.get("_meta") or {}
            headers["mcp-protocol-version"] = meta[PROTOCOL_VERSION_META_KEY]
            headers["mcp-method"] = method
            name = _mcp_name_source(method, params)
            if name is not None:
                headers["mcp-name"] = name
        headers["content-type"] = "application/json"
        existing = [
            part.strip()
            for part in (headers.get("accept") or "").split(",")
            if part.strip()
        ]
        for value in ("application/json", "text/event-stream"):
            if value not in existing:
                existing.append(value)
        headers["accept"] = ", ".join(existing)
        return headers

    def _exchange(
        self, message: dict[str, Any], timeout_ms: int
    ) -> dict[str, Any] | None:
        timeout = timeout_ms / 1000
        headers = self._build_headers(message)
        body = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        is_request = "id" in message and message.get("id") is not None
        try:
            with self._client.stream(
                "POST", self._url, headers=headers, content=body, timeout=timeout
            ) as response:
                status = response.status_code
                if (
                    message.get("method") == "initialize"
                    and 200 <= status < 300
                ):
                    session_id = response.headers.get("mcp-session-id")
                    if session_id:
                        self._session_id = session_id
                if status == 202:
                    response.read()
                    return None
                if not 200 <= status < 300:
                    raw = response.read().decode("utf-8", errors="replace")
                    if status == 400 and _is_modern_enveloped(message):
                        try:
                            parsed = json.loads(raw)
                        except json.JSONDecodeError:
                            parsed = None
                        if (
                            isinstance(parsed, dict)
                            and parsed.get("id") == message.get("id")
                            and ("result" in parsed or "error" in parsed)
                        ):
                            return parsed
                    snippet = raw[:200]
                    raise ValueError(
                        f"MCP 服务器出错：HTTP {status} {snippet}".strip()
                    )
                if not is_request:
                    response.read()
                    return None
                content_type = response.headers.get("content-type", "")
                media_type = content_type.split(";", 1)[0].strip().lower()
                if media_type == "text/event-stream":
                    for event in parse_sse(response.iter_bytes()):
                        if event.event not in (None, "", "message"):
                            continue
                        if not event.data:
                            continue
                        try:
                            parsed = json.loads(event.data)
                        except json.JSONDecodeError:
                            continue
                        if (
                            isinstance(parsed, dict)
                            and parsed.get("id") == message.get("id")
                            and ("result" in parsed or "error" in parsed)
                        ):
                            return parsed
                    raise ValueError("MCP 服务器没有返回对应的结果")
                if media_type == "application/json":
                    raw = response.read()
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        raise ValueError("MCP 服务器返回的不是合法的 JSON") from None
                    items = data if isinstance(data, list) else [data]
                    for parsed in items:
                        if (
                            isinstance(parsed, dict)
                            and parsed.get("id") == message.get("id")
                            and ("result" in parsed or "error" in parsed)
                        ):
                            return parsed
                    raise ValueError("MCP 服务器没有返回对应的结果")
                response.read()
                raise ValueError(f"MCP 服务器返回了不认识的内容类型：{content_type}")
        except httpx.TimeoutException:
            raise ValueError(f"MCP 服务器请求超时（{timeout:g} 秒）") from None
        except httpx.HTTPError as error:
            raise ValueError(f"MCP 服务器网络出错：{error}") from None

    def request(self, message: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        response = self._exchange(message, timeout_ms)
        if response is None:
            raise ValueError("MCP 服务器没有返回结果")
        return response

    def notify(self, message: dict[str, Any], timeout_ms: int) -> None:
        self._exchange(message, timeout_ms)

    def close(self) -> None:
        self._client.close()


def _rpc_error(error: Any) -> ValueError:
    if isinstance(error, dict):
        message = error.get("message") or json.dumps(
            error, ensure_ascii=False, separators=(",", ":")
        )
    else:
        message = str(error)
    return ValueError(f"MCP 服务器返回错误：{message}")


class McpClient:
    def __init__(
        self,
        transport: _Transport,
        *,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        protocol: str = "auto",
        client_info: Mapping[str, str] | None = None,
    ) -> None:
        self._transport = transport
        self._timeout_ms = timeout_ms
        self._protocol = protocol
        self._client_info = dict(client_info or CLIENT_INFO)
        self._ids = itertools.count(0)
        self._era: str | None = None
        self._protocol_version: str | None = None
        self._server_capabilities: dict[str, Any] = {}
        self._server_version: dict[str, Any] | None = None

    @property
    def era(self) -> str | None:
        return self._era

    @property
    def protocol_version(self) -> str | None:
        return self._protocol_version

    @property
    def server_version(self) -> dict[str, Any] | None:
        return self._server_version

    def _envelope(self) -> dict[str, Any]:
        return {
            PROTOCOL_VERSION_META_KEY: self._protocol_version,
            CLIENT_INFO_META_KEY: self._client_info,
            CLIENT_CAPABILITIES_META_KEY: {},
        }

    def connect(self) -> None:
        if self._protocol == "legacy" or not self._try_modern():
            self._connect_legacy()

    def _try_modern(self) -> bool:
        message = {
            "jsonrpc": "2.0",
            "id": "server-discover-probe-1",
            "method": "server/discover",
            "params": {
                "_meta": {
                    PROTOCOL_VERSION_META_KEY: MODERN_PROTOCOL_VERSION,
                    CLIENT_INFO_META_KEY: self._client_info,
                    CLIENT_CAPABILITIES_META_KEY: {},
                }
            },
        }
        try:
            response = self._transport.request(message, self._timeout_ms)
        except Exception:
            return False
        if "error" in response:
            return False
        result = response.get("result")
        if not isinstance(result, dict):
            return False
        supported = result.get("supportedVersions")
        if not isinstance(supported, list) or MODERN_PROTOCOL_VERSION not in supported:
            return False
        self._era = "modern"
        self._protocol_version = MODERN_PROTOCOL_VERSION
        capabilities = result.get("capabilities")
        self._server_capabilities = (
            capabilities if isinstance(capabilities, dict) else {}
        )
        meta = result.get("_meta")
        if isinstance(meta, dict):
            info = meta.get(SERVER_INFO_META_KEY)
            if (
                isinstance(info, dict)
                and isinstance(info.get("name"), str)
                and isinstance(info.get("version"), str)
            ):
                self._server_version = info
        self._transport.set_protocol_version(MODERN_PROTOCOL_VERSION)
        return True

    def _connect_legacy(self) -> None:
        message = {
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": "initialize",
            "params": {
                "protocolVersion": LEGACY_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": self._client_info,
            },
        }
        response = self._transport.request(message, self._timeout_ms)
        if "error" in response:
            raise _rpc_error(response["error"])
        result = response.get("result")
        if not isinstance(result, dict):
            raise ValueError("MCP 服务器返回的 initialize 结果不对")
        version = result.get("protocolVersion")
        if not isinstance(version, str) or not version:
            raise ValueError("MCP 服务器没有返回协议版本")
        capabilities = result.get("capabilities")
        self._server_capabilities = (
            capabilities if isinstance(capabilities, dict) else {}
        )
        info = result.get("serverInfo")
        self._server_version = info if isinstance(info, dict) else None
        self._protocol_version = version
        self._era = "legacy"
        self._transport.set_protocol_version(version)
        self._transport.notify(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            self._timeout_ms,
        )

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._era == "modern":
            effective = dict(params or {})
            meta = dict(effective.get("_meta") or {})
            envelope = self._envelope()
            envelope.update(meta)
            effective["_meta"] = envelope
        else:
            effective = params
        message: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": method,
        }
        if effective:
            message["params"] = effective
        response = self._transport.request(message, self._timeout_ms)
        if "error" in response:
            raise _rpc_error(response["error"])
        result = response.get("result")
        return result if isinstance(result, dict) else {}

    def list_tools(self) -> list[dict[str, Any]]:
        if not self._server_capabilities.get("tools"):
            return []
        tools: list[dict[str, Any]] = []
        cursor: Any = None
        for _ in range(MAX_TOOL_PAGES):
            params = {"cursor": cursor} if cursor else None
            result = self._request("tools/list", params)
            items = result.get("tools")
            if isinstance(items, list):
                tools.extend(item for item in items if isinstance(item, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._request(
            "tools/call", {"name": name, "arguments": arguments}
        )

    def close(self) -> None:
        self._transport.close()


def _create_transport(config: McpServerConfig, show_logs: bool) -> _Transport:
    if config.command is not None:
        return _StdioTransport(
            config.command,
            config.args,
            config.env,
            config.cwd,
            show_logs,
        )
    if config.url is None:
        raise ValueError(f"MCP 服务器 {config.name} 没有配置 command 或 url")
    return _HttpTransport(config.url, config.headers)


def _format_server_info(info: Any) -> str | None:
    if not isinstance(info, dict):
        return None
    name = info.get("name")
    version = info.get("version")
    if isinstance(name, str) and isinstance(version, str):
        return f"{name} {version}"
    return None


@dataclass
class _ConnectedServer:
    client: McpClient
    tools: list[Tool]
    status: McpServerStatus


def _connect_one(
    name: str,
    config: McpServerConfig,
    timeout_ms: int,
    show_logs: bool,
) -> _ConnectedServer:
    transport = _create_transport(config, show_logs)
    client = McpClient(transport, timeout_ms=timeout_ms, protocol=config.protocol)
    try:
        client.connect()
        definitions = client.list_tools()
        tools = [
            wrap_mcp_tool(client, name, definition, config.trust)
            for definition in definitions
        ]
        status = McpServerStatus(
            name=name,
            status="connected",
            protocol_version=client.protocol_version,
            server_info=_format_server_info(client.server_version),
            tools=[str(item.get("name", "")) for item in definitions],
        )
        return _ConnectedServer(client=client, tools=tools, status=status)
    except Exception:
        try:
            client.close()
        except Exception:
            pass
        raise


@dataclass
class McpHost:
    tools: list[Tool]
    servers: list[McpServerStatus]
    _clients: list[McpClient] = field(default_factory=list, repr=False)

    def close(self) -> None:
        for client in self._clients:
            try:
                client.close()
            except Exception:
                pass


def connect_mcp_servers(
    config: McpConfig,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    show_server_logs: bool = False,
) -> McpHost:
    entries = list(config.mcp_servers.items())
    outcomes: list[tuple[str, Any]] = []
    if entries:
        with ThreadPoolExecutor(max_workers=len(entries)) as pool:
            futures = [
                pool.submit(_connect_one, name, server, timeout_ms, show_server_logs)
                for name, server in entries
            ]
            for future in futures:
                try:
                    outcomes.append(("ok", future.result()))
                except Exception as error:
                    outcomes.append(("error", error))
    else:
        outcomes = []

    clients: list[McpClient] = []
    tools: list[Tool] = []
    servers: list[McpServerStatus] = []
    for (name, _), (kind, value) in zip(entries, outcomes):
        if kind == "error":
            error = value if isinstance(value, Exception) else Exception(str(value))
            servers.append(
                McpServerStatus(
                    name=name,
                    status="failed",
                    tools=[],
                    error=str(error) or type(error).__name__,
                )
            )
            continue
        connected: _ConnectedServer = value
        clients.append(connected.client)
        status = McpServerStatus(
            name=connected.status.name,
            status=connected.status.status,
            protocol_version=connected.status.protocol_version,
            server_info=connected.status.server_info,
            tools=list(connected.status.tools),
            error=connected.status.error,
        )
        for tool in connected.tools:
            if any(existing.name == tool.name for existing in tools):
                status.error = f"工具名 {tool.name} 和别的工具重复了，没有加载"
                continue
            tools.append(tool)
        servers.append(status)
    return McpHost(tools=tools, servers=servers, _clients=clients)
