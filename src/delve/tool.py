import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError


@dataclass
class ApprovalRequest:
    tool: str
    input: Any
    call: Any


@dataclass
class ToolContext:
    # 没有提供时，需要确认的工具一律当作不同意
    confirm: Callable[[ApprovalRequest], bool] | None = None


@dataclass
class Tool:
    name: str
    description: str
    schema: type[BaseModel]
    execute: Callable[[Any, ToolContext], Any]
    requires_approval: bool | Callable[[Any], bool] = False
    parameters: dict[str, Any] | None = None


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
    requires_approval: bool | Callable[[Any], bool] = False,
) -> Tool:
    return Tool(
        name=name,
        description=description,
        schema=schema,
        execute=execute,
        requires_approval=requires_approval,
    )


def to_tool_definition(tool: Tool) -> dict[str, Any]:
    if tool.parameters is not None:
        parameters = tool.parameters
    else:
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


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        diagonal = row[0]
        row[0] = i
        for j in range(1, len(b) + 1):
            above = row[j]
            row[j] = min(
                row[j] + 1,
                row[j - 1] + 1,
                diagonal + (0 if a[i - 1] == b[j - 1] else 1),
            )
            diagonal = above
    return row[len(b)]


def closest(name: str, candidates: list[str]) -> str | None:
    def normalize(text: str) -> str:
        return text.lower().replace("-", "_")

    best: str | None = None
    best_distance = float("inf")
    for candidate in candidates:
        distance = edit_distance(normalize(name), normalize(candidate))
        if distance < best_distance:
            best = candidate
            best_distance = distance
    limit = max(1, len(name) // 2)
    return best if best_distance <= limit else None


def _type_name(property_schema: dict[str, Any]) -> str:
    if "enum" in property_schema:
        return " 或 ".join(
            json.dumps(value, ensure_ascii=False) for value in property_schema["enum"]
        )
    if "anyOf" in property_schema:
        return " 或 ".join(_type_name(item) for item in property_schema["anyOf"])
    names = {
        "string": "字符串",
        "number": "数字",
        "integer": "整数",
        "boolean": "布尔值",
        "array": "数组",
        "object": "对象",
        "null": "null",
    }
    raw = property_schema.get("type", "任意")
    types = raw if isinstance(raw, list) else [raw]
    return " 或 ".join(names.get(item, item) for item in types)


def describe_parameters(tool: Tool) -> str:
    function = to_tool_definition(tool)["function"]
    parameters = function.get("parameters") or {}
    properties = parameters.get("properties") or {}
    required = set(parameters.get("required") or [])
    lines = []
    for name, property_schema in properties.items():
        description = (
            f"：{property_schema['description']}"
            if property_schema.get("description")
            else ""
        )
        flag = "必填" if name in required else "可选"
        lines.append(f"- {name}（{_type_name(property_schema)}，{flag}）{description}")
    return "\n".join(lines)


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
        guess = closest(call.function.name, [item.name for item in tools])
        hint = f"你是不是想用 {guess}？" if guess else ""
        available = "、".join(item.name for item in tools)
        return _failure(
            f"没有名为 {call.function.name} 的工具。{hint}可用的工具：{available}"
        )
    try:
        raw_input = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        return _failure(f"参数不是合法的 JSON：{call.function.arguments}")
    try:
        parsed = tool.schema.model_validate(raw_input)
    except ValidationError as exc:
        return _failure(
            f"参数不符合要求：\n{_format_validation_error(exc)}\n\n"
            f"{tool.name} 的参数：\n{describe_parameters(tool)}"
        )
    needs_approval = (
        tool.requires_approval(parsed)
        if callable(tool.requires_approval)
        else tool.requires_approval is True
    )
    if needs_approval:
        approved = (
            context.confirm(ApprovalRequest(tool=tool.name, input=parsed, call=call))
            if context.confirm is not None
            else False
        )
        if not approved:
            return _failure(
                "用户没有同意执行这个操作。不要换个参数再试同样的操作，可以换个办法，或者问问用户"
            )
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


@dataclass
class Page:
    content: str
    body: str
    footer: str
    page: int
    pages: int


def paginate(text: str, page: int, page_size: int) -> Page:
    starts = [0]
    while len(text) - starts[-1] > page_size:
        start = starts[-1]
        newline = text.rfind("\n", start, start + page_size + 1)
        if newline > start + page_size / 2:
            starts.append(newline + 1)
        else:
            starts.append(start + page_size)
    pages = len(starts)
    if not isinstance(page, int) or isinstance(page, bool) or page < 1 or page > pages:
        raise ValueError(f"没有第 {page} 页，一共只有 {pages} 页")
    end = starts[page] if page < pages else len(text)
    body = text[starts[page - 1] : end].rstrip()
    if pages == 1:
        return Page(content=body, body=body, footer="", page=page, pages=pages)
    if page < pages:
        footer = f"（第 {page}/{pages} 页。用 page={page + 1} 读下一页）"
    else:
        footer = f"（第 {page}/{pages} 页，已经是最后一页）"
    return Page(
        content=f"{body}\n\n{footer}",
        body=body,
        footer=footer,
        page=page,
        pages=pages,
    )


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n……（内容太长，只保留了前 {max_chars} 个字符，共 {len(text)} 个字符）"
