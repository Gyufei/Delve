from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from .context import message_tokens, tool_tokens
from .types import ChatOptions, ChatRequest, ChatResult, Model
from .usage import Price, Usage, calc_cost


class BudgetExceededError(Exception):
    def __init__(
        self,
        budget: str,
        spent: float,
        limit: float,
        estimate: float = 0.0,
    ) -> None:
        tail = f"，这次调用估计还要 {estimate:.4f} 元" if estimate else ""
        super().__init__(
            f"{budget}的预算不够了：已经花了 {spent:.4f} 元，"
            f"上限 {limit:.4f} 元{tail}"
        )
        self.budget = budget
        self.spent = spent
        self.limit = limit


class Budget:
    def __init__(
        self,
        name: str,
        limit: float,
        price: Price,
        parent: Budget | None = None,
    ) -> None:
        self.name = name
        self.limit = float(limit)
        self.price = price
        self.parent = parent
        self._spent = 0.0
        self._lock = threading.RLock()

    def spent(self) -> float:
        with self._lock:
            return self._spent

    def remaining(self) -> float:
        return max(0.0, self.limit - self.spent())

    def charge(self, usage: Usage) -> None:
        cost = calc_cost(usage, self.price)
        with self._lock:
            self._spent += cost
        if self.parent is not None:
            self.parent.charge(usage)

    def check(self, estimate: float = 0.0) -> None:
        current: Budget | None = self
        while current is not None:
            spent = current.spent()
            if spent + estimate > current.limit:
                raise BudgetExceededError(
                    current.name, spent, current.limit, estimate
                )
            current = current.parent


def create_budget(
    name: str,
    limit: float,
    price: Price,
    parent: Budget | None = None,
) -> Budget:
    return Budget(name, limit, price, parent)


def estimate_request(
    request: ChatRequest, expected_output: int = 500
) -> Usage:
    input_tokens = sum(
        message_tokens(message) for message in request.messages
    ) + tool_tokens(request.tools or [])
    return Usage(
        input_tokens=input_tokens,
        output_tokens=expected_output,
    )


class BudgetedModel:
    def __init__(
        self,
        model: Model,
        budget: Budget,
        expected_output: int = 500,
    ) -> None:
        self.name = model.name
        self._model = model
        self._budget = budget
        self._expected_output = expected_output

    def chat(
        self,
        request: ChatRequest,
        options: ChatOptions | None = None,
    ) -> ChatResult:
        estimated = estimate_request(request, self._expected_output)
        self._budget.check(
            calc_cost(estimated, self._budget.price)
        )
        result = self._model.chat(request, options)
        self._budget.charge(result.usage)
        return result


def with_budget(
    model: Model,
    budget: Budget,
    expected_output: int = 500,
) -> Model:
    return BudgetedModel(model, budget, expected_output)


class Ledger:
    def __init__(
        self,
        price: Price,
        per_user_daily: float,
        per_task: float,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.price = price
        self.per_user_daily = float(per_user_daily)
        self.per_task = float(per_task)
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._users: dict[str, Budget] = {}
        self._lock = threading.RLock()

    def _day(self) -> str:
        value = self._now()
        if value.tzinfo is None:
            day = value.date()
        else:
            day = value.astimezone(timezone.utc).date()
        return day.isoformat()

    def task_budget(self, user_id: str) -> Budget:
        key = f"{user_id}:{self._day()}"
        with self._lock:
            user = self._users.get(key)
            if user is None:
                user = create_budget(
                    f"用户 {user_id} 今天",
                    self.per_user_daily,
                    self.price,
                )
                self._users[key] = user
            return create_budget(
                "这个任务",
                self.per_task,
                self.price,
                parent=user,
            )

    def spent_today(self, user_id: str) -> float:
        key = f"{user_id}:{self._day()}"
        with self._lock:
            user = self._users.get(key)
        return user.spent() if user is not None else 0.0


def create_ledger(
    price: Price,
    per_user_daily: float,
    per_task: float,
    now: Callable[[], datetime] | None = None,
) -> Ledger:
    return Ledger(price, per_user_daily, per_task, now)


@dataclass
class CostRow:
    step: str
    input_tokens: int
    output_tokens: int
    cost: float
    share: float


def cost_breakdown(
    steps: Mapping[str, Usage] | Iterable[tuple[str, Usage]],
    price: Price,
) -> list[CostRow]:
    items = (
        list(steps.items())
        if isinstance(steps, Mapping)
        else list(steps)
    )
    total = sum(calc_cost(usage, price) for _, usage in items)
    rows = [
        CostRow(
            step=name,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost=calc_cost(usage, price),
            share=(
                0.0
                if total == 0
                else calc_cost(usage, price) / total
            ),
        )
        for name, usage in items
    ]
    rows.sort(key=lambda row: row.cost, reverse=True)
    return rows


def _round_percent(value: float) -> int:
    return int(math.floor(value * 100 + 0.5))


def format_cost_breakdown(rows: Iterable[CostRow]) -> str:
    lines = [
        "| 步骤 | 输入 tokens | 输出 tokens | 花费 | 占比 |",
        "|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {row.step} | {row.input_tokens} | {row.output_tokens} | "
        f"{row.cost:.4f} 元 | {_round_percent(row.share)}% |"
        for row in rows
    )
    return "\n".join(lines)


@dataclass
class CacheSavings:
    actual: float
    without_cache: float
    saved: float
    hit_rate: float


def cache_savings(
    usages: Iterable[Usage], price: Price
) -> CacheSavings:
    actual = 0.0
    without_cache = 0.0
    total_input = 0
    cached_input = 0
    for usage in usages:
        actual += calc_cost(usage, price)
        without_cache += calc_cost(
            Usage(
                input_tokens=usage.input_tokens,
                cached_tokens=0,
                output_tokens=usage.output_tokens,
                reasoning_tokens=usage.reasoning_tokens,
            ),
            price,
        )
        total_input += usage.input_tokens
        cached_input += usage.cached_tokens
    return CacheSavings(
        actual=actual,
        without_cache=without_cache,
        saved=without_cache - actual,
        hit_rate=(
            0.0 if total_input == 0 else cached_input / total_input
        ),
    )


@dataclass
class LatencyRecord:
    ms: float
    ttft_ms: float | None = None


class LatencyModel:
    def __init__(
        self,
        model: Model,
        clock: Callable[[], float],
    ) -> None:
        self.name = model.name
        self._model = model
        self._clock = clock
        self.records: list[LatencyRecord] = []

    def chat(
        self,
        request: ChatRequest,
        options: ChatOptions | None = None,
    ) -> ChatResult:
        options = options or ChatOptions()
        start = self._clock()
        ttft_ms: float | None = None

        def wrap(
            callback: Callable[[str], None] | None,
        ) -> Callable[[str], None]:
            def wrapper(text: str) -> None:
                nonlocal ttft_ms
                if ttft_ms is None:
                    ttft_ms = self._clock() - start
                if callback is not None:
                    callback(text)

            return wrapper

        call_options = ChatOptions(
            on_text=wrap(options.on_text),
            on_reasoning=wrap(options.on_reasoning),
            timeout_ms=options.timeout_ms,
            signal=options.signal,
        )
        result = self._model.chat(request, call_options)
        self.records.append(
            LatencyRecord(
                ms=self._clock() - start,
                ttft_ms=ttft_ms,
            )
        )
        return result


def _default_clock() -> float:
    return time.perf_counter() * 1000


def measure_latency(
    model: Model,
    clock: Callable[[], float] | None = None,
) -> LatencyModel:
    return LatencyModel(model, clock or _default_clock)


@dataclass
class LatencyStats:
    calls: int
    p50: float
    p90: float
    ttft_p50: float | None = None
    ttft_p90: float | None = None


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((p / 100) * len(ordered)))
    return float(ordered[rank - 1])


def latency_stats(
    records: Iterable[LatencyRecord],
) -> LatencyStats:
    items = list(records)
    ttft = [
        record.ttft_ms
        for record in items
        if record.ttft_ms is not None
    ]
    durations = [record.ms for record in items]
    return LatencyStats(
        calls=len(items),
        p50=_percentile(durations, 50),
        p90=_percentile(durations, 90),
        ttft_p50=_percentile(ttft, 50) if ttft else None,
        ttft_p90=_percentile(ttft, 90) if ttft else None,
    )
