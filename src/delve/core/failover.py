from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .deadline import Signal


def _default_now() -> float:
    return time.monotonic() * 1000


class Cooldowns:
    def __init__(
        self,
        *,
        base_ms: float = 30_000,
        max_ms: float = 600_000,
        now: Callable[[], float] = _default_now,
    ) -> None:
        self._base_ms = base_ms
        self._max_ms = max_ms
        self._now = now
        self._lock = threading.RLock()
        self._failures: dict[str, int] = {}
        self._until: dict[str, float] = {}

    def fail(self, name: str) -> float:
        with self._lock:
            count = self._failures.get(name, 0) + 1
            self._failures[name] = count
            delay = min(self._max_ms, self._base_ms * (2 ** (count - 1)))
            self._until[name] = self._now() + delay
            return delay

    def succeed(self, name: str) -> None:
        with self._lock:
            self._failures[name] = 0
            self._until[name] = 0.0

    def available(self, name: str) -> bool:
        with self._lock:
            return self._until.get(name, 0.0) <= self._now()

    def remaining(self, name: str) -> float:
        with self._lock:
            return max(0.0, self._until.get(name, 0.0) - self._now())

    def failures(self, name: str) -> int:
        with self._lock:
            return self._failures.get(name, 0)


@dataclass
class Attempt:
    name: str
    error: BaseException
    kind: str


class AllFailedError(Exception):
    def __init__(self, attempts: list[Attempt]) -> None:
        self.attempts = attempts
        details = "；".join(
            f"{item.name}（{item.kind}：{item.error}）" for item in attempts
        )
        super().__init__(f"都失败了：{details}" if details else "都失败了")


@dataclass
class FailoverInfo:
    from_name: str
    to_name: str | None
    error: BaseException
    kind: str
    cooldown_ms: float


def _name_of(candidate: Any) -> str:
    return str(getattr(candidate, "name", type(candidate).__name__))


def run_with_failover(
    candidates: Sequence[Any],
    fn: Callable[[Any], Any],
    *,
    cooldowns: Cooldowns | None = None,
    should_failover: Callable[[BaseException, str], bool] | None = None,
    error_kind: Callable[[BaseException], str] | None = None,
    on_failover: Callable[[FailoverInfo], None] | None = None,
    signal: Signal | None = None,
) -> Any:
    if not candidates:
        raise ValueError("至少要有一个模型")
    pool = cooldowns or Cooldowns()
    ready = [item for item in candidates if pool.available(_name_of(item))]
    if ready:
        ordered = ready
    else:
        ordered = sorted(candidates, key=lambda item: pool.remaining(_name_of(item)))
    attempts: list[Attempt] = []
    kind_of = error_kind or (lambda error: type(error).__name__)
    for index, candidate in enumerate(ordered):
        if signal is not None and signal.is_set():
            raise RuntimeError("调用已取消")
        name = _name_of(candidate)
        try:
            result = fn(candidate)
            pool.succeed(name)
            return result
        except Exception as error:
            if signal is not None and signal.is_set():
                raise
            kind = kind_of(error)
            if should_failover is not None and not should_failover(error, kind):
                raise
            cooldown_ms = pool.fail(name)
            attempts.append(Attempt(name=name, error=error, kind=kind))
            following = ordered[index + 1:]
            if on_failover is not None:
                on_failover(
                    FailoverInfo(
                        from_name=name,
                        to_name=(
                            _name_of(following[0]) if following else None
                        ),
                        error=error,
                        kind=kind,
                        cooldown_ms=cooldown_ms,
                    )
                )
    raise AllFailedError(attempts)
