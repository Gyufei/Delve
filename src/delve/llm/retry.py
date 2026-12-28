import math
import random as _random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Literal

import httpx

from .errors import ModelError, NetworkError
from ..core.deadline import DeadlineExceededError, Signal
from ..core.types import ChatOptions, ChatRequest, ChatResult, Model

ErrorKind = Literal[
    "rate_limit",
    "server",
    "timeout",
    "network",
    "quota",
    "context_length",
    "auth",
    "bad_request",
    "aborted",
    "deadline",
    "unknown",
]

QUOTA_PATTERN = re.compile(
    r"insufficient_quota|exceeded_current_quota|quota|billing|balance|credit|余额|欠费|额度",
    re.IGNORECASE,
)
CONTEXT_PATTERN = re.compile(
    r"context_length|context length|context window|maximum context|too long|token length|超长|超出.*(上下文|长度)",
    re.IGNORECASE,
)
GLM_QUOTA_CODES = {"1113"}
GLM_CONTEXT_CODES = {"1261"}


@dataclass
class ErrorInfo:
    kind: ErrorKind
    retryable: bool
    retry_after_ms: float | None = None


def parse_retry_after(headers: Any, now: float | None = None) -> float | None:
    raw_ms = headers.get("retry-after-ms")
    if raw_ms is not None:
        try:
            ms = float(raw_ms)
        except ValueError:
            ms = float("nan")
        if math.isfinite(ms) and ms >= 0:
            return ms
    value = headers.get("retry-after")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        seconds = None
    if seconds is not None and math.isfinite(seconds) and seconds >= 0:
        return seconds * 1000
    try:
        date = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if date is None:
        return None
    date_ms = date.timestamp() * 1000
    if now is None:
        now = time.time() * 1000
    return max(0.0, date_ms - now)


def classify_error(error: BaseException) -> ErrorInfo:
    if isinstance(error, KeyboardInterrupt):
        return ErrorInfo(kind="aborted", retryable=False)
    if isinstance(error, DeadlineExceededError):
        return ErrorInfo(kind="deadline", retryable=False)
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return ErrorInfo(kind="timeout", retryable=True)
    if isinstance(error, (NetworkError, httpx.TransportError)):
        return ErrorInfo(kind="network", retryable=True)
    if not isinstance(error, ModelError):
        return ErrorInfo(kind="unknown", retryable=False)

    status = error.status
    code = error.code or ""
    type_ = error.type or ""
    text = f"{code} {type_} {error}"
    if status == 402 or code in GLM_QUOTA_CODES or (status == 429 and QUOTA_PATTERN.search(text)):
        return ErrorInfo(kind="quota", retryable=False)
    if status == 429:
        return ErrorInfo(kind="rate_limit", retryable=True, retry_after_ms=parse_retry_after(error.headers))
    if status == 408:
        return ErrorInfo(kind="timeout", retryable=True)
    if status == 409 or status >= 500:
        return ErrorInfo(kind="server", retryable=True, retry_after_ms=parse_retry_after(error.headers))
    if status in (401, 403):
        return ErrorInfo(kind="auth", retryable=False)
    if code in GLM_CONTEXT_CODES or status == 413 or CONTEXT_PATTERN.search(text):
        return ErrorInfo(kind="context_length", retryable=False)
    return ErrorInfo(kind="bad_request", retryable=False)


def backoff_delay(
    attempt: int,
    base_delay_ms: float,
    max_delay_ms: float,
    random: Callable[[], float] = _random.random,
) -> int:
    cap = min(max_delay_ms, base_delay_ms * 2**attempt)
    return int(math.floor(random() * cap + 0.5))


@dataclass
class RetryInfo:
    attempt: int
    delay_ms: float
    kind: ErrorKind
    error: Exception
    partial: bool


@dataclass
class RetryOptions:
    max_retries: int = 3
    base_delay_ms: int = 500
    max_delay_ms: int = 20_000
    timeout_ms: int = 120_000
    max_retry_after_ms: int = 60_000
    on_retry: Callable[[RetryInfo], None] | None = None
    sleep: Callable[[float], None] | None = None
    random: Callable[[], float] = _random.random


class RetryingModel:
    def __init__(self, model: Model, options: RetryOptions) -> None:
        self.name = model.name
        self._model = model
        self._options = options

    def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult:
        options = options or ChatOptions()
        opts = self._options
        signal: Signal | None = options.signal
        timeout_ms = opts.timeout_ms
        if options.timeout_ms is not None:
            timeout_ms = min(timeout_ms, options.timeout_ms)
        for attempt in range(opts.max_retries + 1):
            if signal is not None and signal.is_set():
                raise DeadlineExceededError()
            partial = False

            def track(callback: Callable[[str], None] | None) -> Callable[[str], None] | None:
                if callback is None:
                    return None

                def wrapper(text: str) -> None:
                    nonlocal partial
                    partial = True
                    callback(text)

                return wrapper

            call_options = ChatOptions(
                on_text=track(options.on_text),
                on_reasoning=track(options.on_reasoning),
                timeout_ms=timeout_ms,
                signal=signal,
            )
            try:
                return self._model.chat(request, call_options)
            except Exception as error:
                info = classify_error(error)
                if signal is not None and signal.is_set():
                    raise
                if not info.retryable or attempt >= opts.max_retries:
                    raise
                delay_ms = backoff_delay(
                    attempt, opts.base_delay_ms, opts.max_delay_ms, opts.random
                )
                if info.retry_after_ms is not None:
                    if info.retry_after_ms > opts.max_retry_after_ms:
                        raise
                    delay_ms = info.retry_after_ms
                if opts.on_retry is not None:
                    opts.on_retry(
                        RetryInfo(
                            attempt=attempt + 1,
                            delay_ms=delay_ms,
                            kind=info.kind,
                            error=error,
                            partial=partial,
                        )
                    )
                if opts.sleep is not None:
                    opts.sleep(delay_ms)
                elif signal is not None:
                    if signal.wait(delay_ms / 1000):
                        raise DeadlineExceededError() from error
                else:
                    time.sleep(delay_ms / 1000)
                if signal is not None and signal.is_set():
                    raise DeadlineExceededError() from error
        raise AssertionError("unreachable")


def with_retry(model: Model, options: RetryOptions | None = None) -> Model:
    return RetryingModel(model, options or RetryOptions())
