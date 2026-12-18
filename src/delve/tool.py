import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


@dataclass
class ToolContext:
    pass


@dataclass
class Tool:
    name: str
    description: str
    schema: type[BaseModel]
    execute: Callable[[Any, ToolContext], Any]


@dataclass
class ToolResult:
    content: str
    is_error: bool


def define_tool(
    *,
    name: str,
    description: str,
    schema: type[BaseModel],
    execute: Callable[[Any, ToolContext], Any],
) -> Tool:
    return Tool(name=name, description=description, schema=schema, execute=execute)


def to_tool_definition(tool: Tool) -> dict[str, Any]:
    parameters = tool.schema.model_json_schema()
    parameters.pop("$schema", None)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        },
    }


def _failure(content: str) -> ToolResult:
    return ToolResult(content=content, is_error=True)


def _format_validation_error(error: ValidationError) -> str:
    lines = []
    for issue in error.errors():
        location = ".".join(str(part) for part in issue["loc"])
        lines.append(f"- {location}: {issue['msg']}")
    return "\n".join(lines)


def run_tool_call(tools: list[Tool], call: Any, context: ToolContext | None = None) -> ToolResult:
    context = context or ToolContext()
    tool = next((item for item in tools if item.name == call.function.name), None)
    if tool is None:
        available = "、".join(item.name for item in tools)
        return _failure(f"没有名为 {call.function.name} 的工具。可用的工具：{available}")
    try:
        raw_input = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        return _failure(f"参数不是合法的 JSON：{call.function.arguments}")
    try:
        parsed = tool.schema.model_validate(raw_input)
    except ValidationError as exc:
        return _failure(f"参数不符合要求：\n{_format_validation_error(exc)}")
    try:
        output = tool.execute(parsed, context)
        if output is None:
            return ToolResult(content="执行完成，没有返回内容", is_error=False)
        if isinstance(output, str):
            return ToolResult(content=output, is_error=False)
        content = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
        return ToolResult(content=content, is_error=False)
    except Exception as exc:
        return _failure(f"工具执行出错：{exc}")


def run_tool_calls(
    tools: list[Tool],
    calls: list[Any],
    context: ToolContext | None = None,
) -> list[ToolResult]:
    if not calls:
        return []
    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        return list(pool.map(lambda call: run_tool_call(tools, call, context), calls))


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n……（内容太长，只保留了前 {max_chars} 个字符，共 {len(text)} 个字符）"
