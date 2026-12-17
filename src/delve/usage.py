import os
from dataclasses import dataclass
from typing import Any


@dataclass
class Usage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass
class Price:
    input: float
    output: float
    cached_input: float | None = None


def empty_usage() -> Usage:
    return Usage()


def add_usage(a: Usage, b: Usage) -> Usage:
    return Usage(
        input_tokens=a.input_tokens + b.input_tokens,
        cached_tokens=a.cached_tokens + b.cached_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        reasoning_tokens=a.reasoning_tokens + b.reasoning_tokens,
    )


def _first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return 0


def parse_usage(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return empty_usage()
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    return Usage(
        input_tokens=raw.get("prompt_tokens") or 0,
        cached_tokens=_first_not_none(
            prompt_details.get("cached_tokens"),
            raw.get("prompt_cache_hit_tokens"),
            raw.get("cached_tokens"),
        ),
        output_tokens=raw.get("completion_tokens") or 0,
        reasoning_tokens=completion_details.get("reasoning_tokens") or 0,
    )


def calc_cost(usage: Usage, price: Price) -> float:
    uncached = usage.input_tokens - usage.cached_tokens
    cached_price = price.cached_input if price.cached_input is not None else price.input
    return (
        uncached * price.input
        + usage.cached_tokens * cached_price
        + usage.output_tokens * price.output
    ) / 1_000_000


def parse_price(text: str | None) -> Price | None:
    if not text or not text.strip():
        return None
    try:
        numbers = [float(part.strip()) for part in text.split(",")]
    except ValueError:
        numbers = []
    if len(numbers) not in (2, 3) or any(n < 0 or n != n or n == float("inf") for n in numbers):
        raise ValueError(
            f"单价的格式是「输入,缓存命中的输入,输出」（元/百万 token），比如 2,0.2,8。现在填的是：{text}"
        )
    if len(numbers) == 2:
        return Price(input=numbers[0], output=numbers[1])
    return Price(input=numbers[0], cached_input=numbers[1], output=numbers[2])


def format_usage(usage: Usage, price: Price | None = None) -> str:
    input_text = f"输入 {usage.input_tokens} tokens"
    if usage.cached_tokens:
        input_text += f"（缓存命中 {usage.cached_tokens}）"
    output_text = f"输出 {usage.output_tokens} tokens"
    if usage.reasoning_tokens:
        output_text += f"（思考 {usage.reasoning_tokens}）"
    parts = [input_text, output_text]
    if price:
        parts.append(_format_cost(calc_cost(usage, price)))
    return " · ".join(parts)


def _format_cost(cost: float) -> str:
    if cost == 0:
        return "0 元"
    if cost < 0.0001:
        return "不到 0.0001 元"
    return f"{cost:.4f} 元"


def parse_price_from_env() -> Price | None:
    return parse_price(os.environ.get("OPENAI_PRICE"))
