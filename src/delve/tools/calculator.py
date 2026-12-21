from pydantic import BaseModel, ConfigDict, Field

from ..core.tool import ToolContext, define_tool
from .math import evaluate


class CalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str = Field(description="要计算的算式，比如 (1234 + 56) * 7.8")


def _format_number(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return repr(value)


def _run(input: CalculatorInput, context: ToolContext) -> str:
    return _format_number(evaluate(input.expression))


calculator = define_tool(
    name="calculator",
    description="计算一个数学算式，支持 + - * / % ^ 和括号。需要精确计算时一定要用它，不要心算",
    schema=CalculatorInput,
    execute=_run,
)
