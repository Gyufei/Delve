from __future__ import annotations

import random as _random
import time
from collections.abc import Callable
from typing import Any

from ..core.deadline import DeadlineExceededError, Signal
from ..core.types import ChatOptions, ChatRequest, ChatResult, Model
from .errors import ModelError, NetworkError


class Faults:
    def rate_limit(self) -> ModelError:
        return ModelError(429, "请求太频繁，触发了限流", headers={"retry-after": "1"})

    def overloaded(self) -> ModelError:
        return ModelError(503, "服务暂时不可用")

    def quota(self) -> ModelError:
        return ModelError(402, "余额不足")

    def bad_request(self) -> ModelError:
        return ModelError(400, "请求不合法")

    def network(self) -> Exception:
        return NetworkError("连接中断了")

    def timeout(self) -> Exception:
        return TimeoutError("请求超时了")


faults = Faults()

FaultPlan = Callable[[int, ChatRequest], BaseException | None]


class FaultyModel:
    def __init__(self, model: Model, plan: FaultPlan, name: str | None = None) -> None:
        self._model = model
        self._plan = plan
        self.name = name or model.name
        self.calls = 0

    def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult:
        self.calls += 1
        error = self._plan(self.calls, request)
        if error is not None:
            raise error
        return self._model.chat(request, options)


def faulty_model(model: Model, plan: FaultPlan, name: str | None = None) -> FaultyModel:
    return FaultyModel(model, plan, name)


def fail_on(
    calls: int | set[int],
    make: Callable[[], BaseException] = faults.overloaded,
) -> FaultPlan:
    targets = {calls} if isinstance(calls, int) else set(calls)

    def plan(call: int, _request: ChatRequest) -> BaseException | None:
        return make() if call in targets else None

    return plan


def fail_always(make: Callable[[], BaseException] = faults.overloaded) -> FaultPlan:
    return lambda _call, _request: make()


def fail_rate(
    rate: float,
    make: Callable[[], BaseException] = faults.overloaded,
    random: Callable[[], float] | None = None,
) -> FaultPlan:
    source = random or _random.random

    def plan(_call: int, _request: ChatRequest) -> BaseException | None:
        return make() if source() < rate else None

    return plan


def slow_model(model: Model, delay_ms: float, name: str | None = None) -> Model:
    class SlowModel:
        def __init__(self) -> None:
            self.name = name or model.name

        def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult:
            signal: Signal | None = options.signal if options is not None else None
            if signal is not None:
                if signal.wait(delay_ms / 1000):
                    raise DeadlineExceededError()
            else:
                time.sleep(delay_ms / 1000)
            return model.chat(request, options)

    return SlowModel()
