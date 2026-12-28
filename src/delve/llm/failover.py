from __future__ import annotations

from collections.abc import Callable, Sequence

from ..core.deadline import DeadlineExceededError, Signal
from ..core.failover import Cooldowns, FailoverInfo, run_with_failover
from ..core.types import ChatOptions, ChatRequest, ChatResult, Model
from .retry import classify_error

FAILOVER_KINDS = frozenset(
    {"rate_limit", "server", "timeout", "network", "quota", "auth"}
)


def _should_failover(error: BaseException, kind: str) -> bool:
    return kind in FAILOVER_KINDS


class FailoverModel:
    def __init__(
        self,
        models: Sequence[Model],
        *,
        cooldowns: Cooldowns | None = None,
        on_failover: Callable[[FailoverInfo], None] | None = None,
        should_failover: Callable[[BaseException, str], bool] | None = None,
    ) -> None:
        if not models:
            raise ValueError("至少要有一个模型")
        self._models = list(models)
        self.name = "failover(" + ", ".join(model.name for model in self._models) + ")"
        self._cooldowns = cooldowns or Cooldowns()
        self._on_failover = on_failover
        self._custom_should = should_failover

    def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult:
        options = options or ChatOptions()
        partial = False

        def track(callback):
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
            timeout_ms=options.timeout_ms,
            signal=options.signal,
        )

        def should(error: BaseException, kind: str) -> bool:
            if partial:
                return False
            if self._custom_should is not None:
                return self._custom_should(error, kind)
            return _should_failover(error, kind)

        return run_with_failover(
            self._models,
            lambda model: model.chat(request, call_options),
            cooldowns=self._cooldowns,
            should_failover=should,
            error_kind=lambda error: classify_error(error).kind,
            on_failover=self._on_failover,
            signal=options.signal,
        )


def with_failover(
    models: Sequence[Model],
    *,
    cooldowns: Cooldowns | None = None,
    on_failover: Callable[[FailoverInfo], None] | None = None,
    should_failover: Callable[[BaseException, str], bool] | None = None,
) -> Model:
    return FailoverModel(
        models,
        cooldowns=cooldowns,
        on_failover=on_failover,
        should_failover=should_failover,
    )
