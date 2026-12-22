from collections.abc import Iterable
from dataclasses import dataclass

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
