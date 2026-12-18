import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from .job import JobPosting
from .providers import create_model, provider_from_env
from .samples import samples
from .types import AssistantMessage, ChatRequest, Message, Model, SystemMessage, ToolMessage, UserMessage
from .usage import Usage, add_usage, empty_usage, format_usage, parse_price

T = TypeVar("T", bound=BaseModel)

Mode = Literal["json_object", "tool", "json_schema"]
MODES: list[Mode] = ["json_object", "tool", "json_schema"]


@dataclass
class ExtractOptions:
    mode: Mode
    max_attempts: int = 3


@dataclass
class ExtractResult(Generic[T]):
    data: T
    attempts: int
    usage: Usage


class ExtractError(Exception):
    def __init__(self, message: str, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


TOOL_NAME = "save_result"

TASK = "从用户给出的文本里提取信息。文本里没有提到、并且允许为 null 的字段填 null，不要编造。"

_FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def to_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    json_schema = schema.model_json_schema()
    json_schema.pop("$schema", None)
    return json_schema


def build_request(schema: type[BaseModel], text: str, mode: Mode) -> ChatRequest:
    json_schema = to_json_schema(schema)
    if mode == "json_object":
        system = (
            f"{TASK}\n只输出一个 JSON 对象，不要输出别的内容。JSON 要符合这个 JSON Schema：\n"
            f"{json.dumps(json_schema, ensure_ascii=False)}"
        )
        return ChatRequest(
            messages=[
                SystemMessage(content=system),
                UserMessage(content=text),
            ],
            response_format={"type": "json_object"},
        )
    if mode == "json_schema":
        return ChatRequest(
            messages=[
                SystemMessage(content=TASK),
                UserMessage(content=text),
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "extraction", "schema": json_schema, "strict": True},
            },
        )
    return ChatRequest(
        messages=[
            SystemMessage(content=f"{TASK}\n提取完成后，调用 {TOOL_NAME} 工具提交结果。"),
            UserMessage(content=text),
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": TOOL_NAME,
                    "description": "提交提取出的信息",
                    "parameters": json_schema,
                },
            }
        ],
    )


def read_output(message: AssistantMessage, mode: Mode) -> str | None:
    if mode == "tool":
        for call in message.tool_calls:
            if call.function.name == TOOL_NAME:
                return call.function.arguments
        return None
    return message.content


def parse_json(text: str) -> Any:
    match = _FENCED_JSON.match(text)
    return json.loads(match.group(1) if match else text)


def format_validation_error(error: ValidationError) -> str:
    lines = []
    for issue in error.errors():
        location = ".".join(str(part) for part in issue["loc"])
        lines.append(f"- {location}: {issue['msg']}")
    return "\n".join(lines)


def check(schema: type[T], output: str | None, mode: Mode) -> tuple[T | None, str | None]:
    if output is None or output.strip() == "":
        problem = (
            f"没有调用 {TOOL_NAME} 工具。请调用它提交结果。"
            if mode == "tool"
            else "回复是空的。请输出 JSON。"
        )
        return None, problem
    try:
        value = parse_json(output)
    except json.JSONDecodeError as exc:
        return None, f"输出不是合法的 JSON（{exc}）。请只输出一个完整的 JSON 对象。"
    try:
        return schema.model_validate(value), None
    except ValidationError as exc:
        return None, f"输出没有通过校验，请修正后重新输出：\n{format_validation_error(exc)}"


def feedback(reply: AssistantMessage, problem: str) -> list[Message]:
    if not reply.tool_calls:
        return [UserMessage(content=problem)]
    return [
        ToolMessage(
            tool_call_id=call.id,
            content=(
                problem
                if call.function.name == TOOL_NAME
                else f"没有 {call.function.name} 这个工具，请调用 {TOOL_NAME}。"
            ),
        )
        for call in reply.tool_calls
    ]


def extract(
    schema: type[T],
    text: str,
    options: ExtractOptions,
    *,
    model: Model | None = None,
) -> ExtractResult[T]:
    model = model or create_model(provider_from_env())
    request = build_request(schema, text, options.mode)
    usage = empty_usage()
    problem = ""
    for attempt in range(1, options.max_attempts + 1):
        result = model.chat(request)
        usage = add_usage(usage, result.usage)
        data, problem = check(schema, read_output(result.message, options.mode), options.mode)
        if problem is None:
            return ExtractResult(data=data, attempts=attempt, usage=usage)
        request.messages.append(result.message)
        request.messages.extend(feedback(result.message, problem))
    raise ExtractError(
        f"调用了 {options.max_attempts} 次模型，输出还是不符合要求：\n{problem}",
        options.max_attempts,
    )


def main() -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    mode = sys.argv[1] if len(sys.argv) > 1 else "json_object"
    sample_index = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].lstrip("-").isdigit() else 0
    sample = samples[sample_index] if 0 <= sample_index < len(samples) else None
    if mode not in MODES or sample is None:
        print(
            f"用法：python -m delve.extract [{'|'.join(MODES)}] [样例编号 0-{len(samples) - 1}]",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"原文：\n{sample}\n")
    result = extract(
        JobPosting,
        sample,
        ExtractOptions(mode=mode),
        model=create_model(provider_from_env()),
    )
    print(json.dumps(result.data.model_dump(by_alias=True), ensure_ascii=False, indent=2))
    price = parse_price(os.environ.get("OPENAI_PRICE"))
    print(f"\n调用 {result.attempts} 次模型 · {format_usage(result.usage, price)}")


if __name__ == "__main__":
    main()
