import json
import re
from typing import Any, Protocol

from mcp import types as mcp_types
from pydantic import RootModel

from ...core.tool import Tool, ToolFailure

MAX_TOOL_NAME = 64

_INVALID_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_-]")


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
            raise ToolFailure(
                text or "MCP 服务器返回了错误，但没有说明原因",
                metadata={"server": server, "remote_tool": definition.name},
            )
        return text

    return Tool(
        name=tool_name(server, definition.name),
        description=f"[来自 MCP 服务器 {server}] {description}",
        schema=_McpArguments,
        execute=execute,
        requires_approval=not trust and not read_only,
        parameters=input_schema,
    )
