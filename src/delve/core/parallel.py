import threading
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class Fulfilled(Generic[R]):
    value: R
    status: Literal["fulfilled"] = field(default="fulfilled", init=False)


@dataclass(frozen=True)
class Rejected:
    reason: BaseException
    status: Literal["rejected"] = field(default="rejected", init=False)


def map_limit(
    items: Sequence[T],
    limit: int,
    fn: Callable[[T, int], R],
    signal: threading.Event | None = None,
) -> list[Fulfilled[R] | Rejected]:
    """对每一项执行 fn，同时最多 limit 个；结果顺序与输入一致，单项失败不影响其他项。

    signal 触发后，尚未开始的项不再执行，以 CancelledError 记为 rejected。
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"并发上限要是正整数，现在是 {limit}")
    if not items:
        return []

    def run(index: int, item: T) -> Fulfilled[R] | Rejected:
        if signal is not None and signal.is_set():
            return Rejected(CancelledError("并行任务已取消"))
        try:
            return Fulfilled(fn(item, index))
        except Exception as exc:
            return Rejected(exc)

    with ThreadPoolExecutor(max_workers=min(limit, len(items))) as pool:
        futures = [
            pool.submit(run, index, item) for index, item in enumerate(items)
        ]
        return [future.result() for future in futures]


def fulfilled(results: Sequence[Fulfilled[R] | Rejected]) -> list[R]:
    """只保留成功的结果，顺序与输入一致"""
    return [result.value for result in results if isinstance(result, Fulfilled)]
