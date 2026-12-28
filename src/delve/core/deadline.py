from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol


class Signal(Protocol):
    def is_set(self) -> bool: ...

    def wait(self, timeout: float | None = None) -> bool: ...


class DeadlineExceededError(Exception):
    def __init__(self, message: str = "时间预算用完了") -> None:
        super().__init__(message)


def _default_now() -> float:
    return time.monotonic() * 1000


class Deadline:
    def __init__(
        self,
        total_ms: float,
        *,
        now: Callable[[], float] = _default_now,
        parent: Deadline | None = None,
    ) -> None:
        self._now = now
        self._parent = parent
        self._start = now()
        self._total_ms = max(0.0, float(total_ms))
        self._event = threading.Event()
        if self._total_ms <= 0:
            self._event.set()
        else:
            timer = threading.Timer(self._total_ms / 1000, self._event.set)
            timer.daemon = True
            timer.start()

    def remaining(self) -> float:
        elapsed = self._now() - self._start
        left = max(0.0, self._total_ms - elapsed)
        if self._parent is not None:
            left = min(left, self._parent.remaining())
        return left

    def expired(self) -> bool:
        if self._parent is not None and self._parent.expired():
            return True
        if self._event.is_set():
            return True
        return self.remaining() <= 0

    def is_set(self) -> bool:
        return self.expired()

    def wait(self, timeout: float | None = None) -> bool:
        if self.expired():
            return True
        if timeout is None:
            # The timer will wake us even without an explicit timeout.
            while True:
                if self._event.wait(0.05):
                    return True
                if self.expired():
                    return True
        end = time.monotonic() + timeout
        while True:
            if self.expired():
                return True
            left = end - time.monotonic()
            if left <= 0:
                return self.expired()
            if self._event.wait(min(left, 0.05)):
                return True

    def within(self, ms: float) -> Deadline:
        child_ms = max(0.0, min(float(ms), self.remaining()))
        return Deadline(child_ms, now=self._now, parent=self)


class CombinedSignal:
    def __init__(self, *signals: Signal | None) -> None:
        self._signals = [signal for signal in signals if signal is not None]

    def is_set(self) -> bool:
        return any(signal.is_set() for signal in self._signals)

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            if self.is_set():
                return True
            if end is None:
                time.sleep(0.02)
            else:
                left = end - time.monotonic()
                if left <= 0:
                    return self.is_set()
                time.sleep(min(left, 0.02))


def create_deadline(
    total_ms: float,
    *,
    now: Callable[[], float] | None = None,
) -> Deadline:
    return Deadline(total_ms, now=now or _default_now)


def combine_signals(*signals: Signal | None) -> Signal | None:
    present = [signal for signal in signals if signal is not None]
    if not present:
        return None
    if len(present) == 1:
        return present[0]
    return CombinedSignal(*present)


class DeadlineModel:
    def __init__(self, model, deadline: Deadline) -> None:
        self.name = model.name
        self._model = model
        self._deadline = deadline

    def chat(self, request, options=None):
        from .types import ChatOptions

        options = options or ChatOptions()
        if self._deadline.expired():
            raise DeadlineExceededError()
        remaining = self._deadline.remaining()
        if remaining <= 0:
            raise DeadlineExceededError()
        timeout_ms = max(1, int(remaining))
        if options.timeout_ms is not None:
            timeout_ms = max(1, min(timeout_ms, int(options.timeout_ms)))
        call_options = ChatOptions(
            on_text=options.on_text,
            on_reasoning=options.on_reasoning,
            timeout_ms=timeout_ms,
            signal=combine_signals(options.signal, self._deadline),
        )
        return self._model.chat(request, call_options)


def with_deadline(model, deadline: Deadline):
    return DeadlineModel(model, deadline)
