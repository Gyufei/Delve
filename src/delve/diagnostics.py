import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from .types import Message, to_api_dict
from .usage import Usage


@dataclass
class CacheStats:
    input_tokens: int
    cached_tokens: int
    hit_rate: float


def cache_stats(usages: Iterable[Usage]) -> CacheStats:
    input_tokens = 0
    cached_tokens = 0
    for usage in usages:
        input_tokens += usage.input_tokens
        cached_tokens += usage.cached_tokens
    return CacheStats(
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        hit_rate=cached_tokens / input_tokens if input_tokens else 0.0,
    )


class RequestSnapshot(Protocol):
    messages: list[Message]


def _encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def first_difference(
    previous: RequestSnapshot, next: RequestSnapshot
) -> int | Literal["tools"]:
    """比较相邻两次请求从哪里开始不一样；后者以前者全部消息开头时返回 -1"""
    if _encode(getattr(previous, "tools", None) or []) != _encode(
        getattr(next, "tools", None) or []
    ):
        return "tools"
    for index, message in enumerate(previous.messages):
        if index >= len(next.messages):
            return index
        if _encode(to_api_dict(message)) != _encode(
            to_api_dict(next.messages[index])
        ):
            return index
    return -1
