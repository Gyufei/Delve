import itertools
import json
import os
import time
from collections.abc import Callable, Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationError

from .permissions import (
    PermissionPolicy,
    Risk,
    decide,
    risk_of,
)
from .trace import ActiveSpan, Attributes, Tracer
from .types import Outcome


class ToolFailure(ValueError):
    def __init__(
        self,
        message: str,
        *,
        outcome: Outcome = "error",
        code: str = "execution_error",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.code = code
        self.metadata = metadata or {}


class ToolBlockedError(ToolFailure):
    def __init__(self, message: str) -> None:
        super().__init__(message, outcome="blocked", code="guardrail_rejected")


class ApprovalInterrupt(BaseModel):
    kind: Literal["approval"] = "approval"
    tool: str
    input: Any
    risk: Risk


class AskInterrupt(BaseModel):
    kind: Literal["input"] = "input"
    question: str
    options: list[str] | None = None


Interrupt = Annotated[
    ApprovalInterrupt | AskInterrupt, Field(discriminator="kind")
]


class InterruptSignal(Exception):
    def __init__(self, interrupt: Interrupt) -> None:
        super().__init__("要等用户")
        self.interrupt = interrupt


@dataclass
class ApprovalRequest:
    tool: str
    input: Any
    call: Any
    risk: Risk = "read"


@dataclass
class ToolContext:
    # 没有提供时，需要确认的工具一律当作不同意
    confirm: Callable[[ApprovalRequest], bool] | None = None
    policy: PermissionPolicy | None = None
    grants: AbstractSet[str] | None = None
    pausable: bool = False
    ask: Callable[[str, list[str] | None], str] | None = None
    tracer: Tracer | None = None
    call: Any = None


@dataclass
class Tool:
    name: str
    description: str
    schema: type[BaseModel]
    execute: Callable[[Any, ToolContext], Any]
    requires_approval: bool | Callable[[Any], bool] = False
    parameters: dict[str, Any] | None = None
    risk: Risk | Callable[[Any], Risk] | None = None


@dataclass
class ToolResult:
    content: str
    outcome: Outcome = "ok"
    code: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    interrupt: Interrupt | None = None

    @property
    def is_error(self) -> bool:
        # 兼容旧调用方：非 ok 都视为未成功；判断执行故障应使用 outcome == "error"
        return self.outcome != "ok"


def define_tool(
    *,
    name: str,
    description: str,
    schema: type[BaseModel],
    execute: Callable[[Any, ToolContext], Any],
    requires_approval: bool | Callable[[Any], bool] = False,
    risk: Risk | Callable[[Any], Risk] | None = None,
) -> Tool:
    return Tool(
        name=name,
        description=description,
        schema=schema,
        execute=execute,
        requires_approval=requires_approval,
        risk=risk,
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


def _failure(
    content: str,
    *,
    code: str,
    outcome: Outcome = "error",
    metadata: dict[str, Any] | None = None,
) -> ToolResult:
    return ToolResult(
        content=content,
        outcome=outcome,
        code=code,
        metadata=metadata or {},
    )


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


def _short_message(text: str, limit: int = 500) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}…"


def _finish_tool_span(active: ActiveSpan, result: ToolResult) -> None:
    attributes: Attributes = {
        "delve.tool.outcome": result.outcome,
        "delve.tool.result_chars": len(result.content),
    }
    if result.code:
        attributes["delve.tool.code"] = result.code
    if result.metadata.get("risk"):
        attributes["delve.tool.risk"] = str(result.metadata["risk"])
    if result.interrupt is not None:
        attributes["delve.tool.interrupt"] = result.interrupt.kind
    active.set_attributes(attributes)
    if result.outcome == "error":
        active.mark_error(
            _short_message(result.content or result.code or "工具出错"),
            error_type=result.code or "execution_error",
        )
    elif result.outcome == "ok":
        active.mark_ok()


def _run_in_span(
    tracer: Tracer | None,
    tool_name: str,
    call_id: str | None,
    fn: Callable[[ActiveSpan | None], ToolResult],
) -> ToolResult:
    if tracer is None:
        return fn(None)
    attributes: Attributes = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": tool_name,
        "gen_ai.tool.type": "function",
    }
    if call_id:
        attributes["gen_ai.tool.call.id"] = call_id
    with tracer.span(f"execute_tool {tool_name}", attributes) as active:
        result = fn(active)
        _finish_tool_span(active, result)
        return result


def _run_tool_call(
    tools: list[Tool],
    call: Any,
    context: ToolContext,
    active: ActiveSpan | None,
) -> ToolResult:
    tool = next((item for item in tools if item.name == call.function.name), None)
    if tool is None:
        if active is not None:
            active.set_attributes({"delve.tool.found": False})
        guess = closest(call.function.name, [item.name for item in tools])
        hint = f"你是不是想用 {guess}？" if guess else ""
        available = "、".join(item.name for item in tools)
        return _failure(
            f"没有名为 {call.function.name} 的工具。{hint}可用的工具：{available}",
            code="tool_not_found",
            metadata={"tool": call.function.name},
        )
    if active is not None:
        active.set_attributes({"delve.tool.found": True})
    try:
        raw_input = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        if active is not None:
            active.add_event("invalid_arguments", {"stage": "json"})
        return _failure(
            f"参数不是合法的 JSON：{call.function.arguments}",
            code="invalid_arguments",
            metadata={"tool": tool.name},
        )
    try:
        parsed = tool.schema.model_validate(raw_input)
    except ValidationError as exc:
        if active is not None:
            active.add_event("invalid_arguments", {"stage": "schema"})
        return _failure(
            f"参数不符合要求：\n{_format_validation_error(exc)}\n\n"
            f"{tool.name} 的参数：\n{describe_parameters(tool)}",
            code="invalid_arguments",
            metadata={"tool": tool.name},
        )
    risk = risk_of(tool, parsed)
    if active is not None:
        active.set_attributes({"delve.tool.risk": risk})
    decision = (
        decide(context.policy, tool, parsed, context.grants)
        if context.policy is not None
        else ("allow" if risk == "read" else "ask")
    )
    if active is not None:
        active.add_event("permission", {"decision": decision, "risk": risk})
    if decision == "deny":
        return _failure(
            "权限策略不允许执行这个操作。不要换个参数再试，换个办法，或者告诉用户需要他自己来做",
            outcome="blocked",
            code="permission_denied",
            metadata={"tool": tool.name, "risk": risk},
        )
    if decision == "ask":
        if context.confirm is None and context.pausable:
            if active is not None:
                active.add_event("interrupt", {"kind": "approval", "risk": risk})
            return ToolResult(
                content="",
                interrupt=ApprovalInterrupt(
                    tool=tool.name,
                    input=parsed.model_dump(),
                    risk=risk,
                ),
                metadata={"tool": tool.name},
            )
        approved = (
            context.confirm(
                ApprovalRequest(
                    tool=tool.name, input=parsed, call=call, risk=risk
                )
            )
            if context.confirm is not None
            else False
        )
        if active is not None:
            active.add_event("approval", {"approved": approved, "risk": risk})
        if not approved:
            return _failure(
                "用户没有同意执行这个操作。不要换个参数再试同样的操作，可以换个办法，或者问问用户",
                outcome="blocked",
                code="permission_denied",
                metadata={"tool": tool.name, "risk": risk},
            )
    return execute_tool(tool, parsed, replace(context, call=call))


def run_tool_call(tools: list[Tool], call: Any, context: ToolContext | None = None) -> ToolResult:
    context = context or ToolContext()
    call_id = getattr(call, "id", None)
    return _run_in_span(
        context.tracer,
        call.function.name,
        call_id,
        lambda active: _run_tool_call(tools, call, context, active),
    )


def execute_traced_tool(
    tool: Tool,
    input: Any,
    call: Any,
    context: ToolContext | None = None,
) -> ToolResult:
    context = replace(context or ToolContext(), call=call)
    call_id = getattr(call, "id", None)
    risk = risk_of(tool, input)

    def run(active: ActiveSpan | None) -> ToolResult:
        if active is not None:
            active.set_attributes({"delve.tool.risk": risk})
            active.add_event("approval", {"approved": True, "risk": risk})
        return execute_tool(tool, input, context)

    return _run_in_span(context.tracer, tool.name, call_id, run)


def execute_tool(
    tool: Tool, input: Any, context: ToolContext | None = None
) -> ToolResult:
    """执行工具，不再检查权限。恢复暂停的运行时，用户已经批准过的调用直接用它执行"""
    context = context or ToolContext()
    try:
        output = tool.execute(input, context)
        if output is None:
            return ToolResult(content="执行完成，没有返回内容")
        if isinstance(output, str):
            return ToolResult(content=output)
        content = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
        return ToolResult(content=content)
    except InterruptSignal as exc:
        return ToolResult(content="", interrupt=exc.interrupt)
    except ToolFailure as exc:
        return _failure(
            f"工具执行出错：{exc}",
            outcome=exc.outcome,
            code=exc.code,
            metadata={
                "tool": tool.name,
                "error_type": type(exc).__name__,
                **exc.metadata,
            },
        )
    except Exception as exc:
        return _failure(
            f"工具执行出错：{exc}",
            code="execution_error",
            metadata={"tool": tool.name, "error_type": type(exc).__name__},
        )


def run_tool_calls(
    tools: list[Tool],
    calls: list[Any],
    context: ToolContext | None = None,
) -> list[ToolResult]:
    if not calls:
        return []
    contexts = [copy_context() for _ in calls]
    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        futures = [
            pool.submit(ctx.run, run_tool_call, tools, call, context)
            for call, ctx in zip(calls, contexts)
        ]
        return [future.result() for future in futures]


_OFFLOAD_COUNTER = itertools.count(1)


def offload_large_results(
    tools: list[Tool], workspace: str, *, max_chars: int = 4000, preview_chars: int = 800
) -> list[Tool]:
    """结果太长时写进工作目录的 .context/results/，上下文里只保留开头和文件位置"""

    def wrap(tool: Tool) -> Tool:
        original = tool.execute

        def execute(input: Any, context: ToolContext) -> Any:
            output = original(input, context)
            if output is None:
                return None
            if isinstance(output, str):
                text = output
            else:
                text = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
            if len(text) <= max_chars:
                return output
            relative = (
                f".context/results/{tool.name}-{int(time.time() * 1000)}-"
                f"{next(_OFFLOAD_COUNTER)}.md"
            )
            full = os.path.join(workspace, relative)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as file:
                file.write(text)
            return (
                f"{text[:preview_chars]}\n……\n"
                f"（结果太长，共 {len(text)} 个字符，完整内容已保存到 {relative}。"
                "需要后面的内容时，用 read_file 读这个文件）"
            )

        wrapped = Tool(
            name=tool.name,
            description=tool.description,
            schema=tool.schema,
            execute=execute,
            requires_approval=tool.requires_approval,
            parameters=tool.parameters,
            risk=tool.risk,
        )
        wrapped._taint_guard = getattr(tool, "_taint_guard", None)  # type: ignore[attr-defined]
        return wrapped

    return [wrap(tool) for tool in tools]
