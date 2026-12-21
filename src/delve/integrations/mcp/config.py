import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
_ENV_PATTERN = re.compile(r"\$\{(\w+)\}")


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
