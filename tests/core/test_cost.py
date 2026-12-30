from datetime import datetime, timezone

import pytest

from delve.core.cost import (
    BudgetExceededError,
    LatencyRecord,
    cache_savings,
    cost_breakdown,
    create_budget,
    create_ledger,
    estimate_request,
    format_cost_breakdown,
    latency_stats,
    measure_latency,
    with_budget,
)
from delve.core.types import (
    ChatOptions,
    ChatRequest,
    UserMessage,
)
from delve.core.usage import Price, Usage
from delve.llm.failover import with_failover
from delve.llm.retry import RetryOptions, with_retry
from tests.helpers.fake_model import (
    ScriptedModel,
    make_reply,
    make_tool_call,
)

PRICE = Price(input=2, cached_input=0.2, output=8)


def usage(input_tokens: int, output_tokens: int, cached: int = 0) -> Usage:
    return Usage(
        input_tokens=input_tokens,
        cached_tokens=cached,
        output_tokens=output_tokens,
    )


def request(content: str = "你好") -> ChatRequest:
    return ChatRequest(messages=[UserMessage(content=content)])


def test_budget_charge_check_and_parent_budget():
    user = create_budget("用户 u1 今天", 0.01, PRICE)
    task = create_budget("这个任务", 0.008, PRICE, parent=user)
    task.charge(usage(1000, 500))
    assert task.spent() == pytest.approx(0.006)
    assert user.spent() == pytest.approx(0.006)
    assert task.remaining() == pytest.approx(0.002)
    task.check(0.001)
    with pytest.raises(BudgetExceededError):
        task.check(0.003)

    other = create_budget("另一个任务", 1, PRICE, parent=user)
    with pytest.raises(BudgetExceededError) as caught:
        other.check(0.005)
    assert str(caught.value) == (
        "用户 u1 今天的预算不够了：已经花了 0.0060 元，"
        "上限 0.0100 元，这次调用估计还要 0.0050 元"
    )
    assert caught.value.budget == "用户 u1 今天"
    assert caught.value.spent == pytest.approx(0.006)
    assert caught.value.limit == pytest.approx(0.01)


def test_ledger_shares_user_daily_budget_and_resets_next_day():
    now = [datetime(2026, 11, 7, 10, 0, tzinfo=timezone.utc)]
    ledger = create_ledger(
        PRICE,
        per_user_daily=1,
        per_task=0.5,
        now=lambda: now[0],
    )
    ledger.task_budget("u1").charge(usage(100_000, 0))
    ledger.task_budget("u1").charge(usage(100_000, 0))
    ledger.task_budget("u2").charge(usage(100_000, 0))
    assert ledger.spent_today("u1") == pytest.approx(0.4)
    assert ledger.spent_today("u2") == pytest.approx(0.2)
    now[0] = datetime(2026, 11, 8, 10, 0, tzinfo=timezone.utc)
    assert ledger.spent_today("u1") == 0
    assert ledger.spent_today("nobody") == 0


def test_with_budget_charges_actual_usage_and_skips_when_estimate_exceeds():
    inner = ScriptedModel(name="inner").queue(
        make_reply(
            "好",
            usage=Usage(input_tokens=500, output_tokens=50),
        )
    )
    budget = create_budget("这次研究", 0.002, PRICE)
    model = with_budget(inner, budget, expected_output=100)
    assert model.chat(request()).message.content == "好"
    assert budget.spent() == pytest.approx((500 * 2 + 50 * 8) / 1e6)

    with pytest.raises(BudgetExceededError):
        model.chat(request("长" * 2000))
    assert len(inner.requests) == 1


def test_estimate_request_includes_messages_and_tools():
    plain = estimate_request(request(), expected_output=10)
    with_tools = estimate_request(
        ChatRequest(
            messages=[UserMessage(content="你好")],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "搜索" * 50,
                        "parameters": {},
                    },
                }
            ],
        ),
        expected_output=10,
    )
    assert plain.output_tokens == 10
    assert with_tools.input_tokens > plain.input_tokens


def test_budget_exceeded_is_not_retried_or_failed_over():
    budget = create_budget("这次研究", 0, PRICE)
    primary = ScriptedModel(name="primary").queue(make_reply("不该调用"))
    backup = ScriptedModel(name="backup").queue(make_reply("也不该调用"))
    slept: list[float] = []
    retried = with_retry(
        with_budget(primary, budget),
        RetryOptions(
            max_retries=3,
            sleep=slept.append,
            random=lambda: 1,
        ),
    )
    model = with_failover([retried, backup])
    with pytest.raises(BudgetExceededError):
        model.chat(request())
    assert primary.requests == []
    assert backup.requests == []
    assert slept == []


def test_cost_breakdown_sorts_and_formats():
    rows = cost_breakdown(
        {
            "plan": usage(500, 50),
            "subagents": usage(40_000, 2000),
            "report": usage(6000, 800),
            "verify": usage(0, 0),
        },
        PRICE,
    )
    assert [row.step for row in rows] == [
        "subagents",
        "report",
        "plan",
        "verify",
    ]
    assert rows[0].cost == pytest.approx((40_000 * 2 + 2000 * 8) / 1e6)
    assert sum(row.share for row in rows) == pytest.approx(1)
    assert rows[3].share == 0
    text = format_cost_breakdown(rows)
    assert "| subagents | 40000 | 2000 | 0.0960 元 |" in text
    assert "| 步骤 | 输入 tokens | 输出 tokens | 花费 | 占比 |" in text
    zero = cost_breakdown({"a": usage(0, 0)}, PRICE)
    assert zero[0].share == 0


def test_cache_savings_and_hit_rate():
    savings = cache_savings(
        [usage(10_000, 100, 8000), usage(10_000, 100, 0)],
        PRICE,
    )
    assert savings.without_cache == pytest.approx(
        (20_000 * 2 + 200 * 8) / 1e6
    )
    assert savings.actual == pytest.approx(
        (2000 * 2 + 8000 * 0.2 + 10_000 * 2 + 200 * 8) / 1e6
    )
    assert savings.saved == pytest.approx(8000 * 1.8 / 1e6)
    assert savings.hit_rate == 0.4
    assert cache_savings([], PRICE).hit_rate == 0


def test_measure_latency_records_ttft_and_forwards_callbacks():
    ticks = [0]

    def clock() -> float:
        ticks[0] += 100
        return float(ticks[0])

    inner = ScriptedModel(name="inner").queue(
        make_reply("你好呀"),
        make_reply(tool_calls=[make_tool_call("web_search", {"query": "x"})]),
        make_reply("只有思考", reasoning_content="想一想"),
    )
    model = measure_latency(inner, clock)
    seen: list[str] = []
    model.chat(request(), ChatOptions(on_text=seen.append))
    model.chat(request())
    reasoning: list[str] = []
    model.chat(request(), ChatOptions(on_reasoning=reasoning.append))

    assert "".join(seen) == "你好呀"
    assert reasoning == ["想一想"]
    assert model.records[0].ttft_ms == 100
    assert model.records[0].ms > model.records[0].ttft_ms
    assert model.records[1].ttft_ms is None
    assert model.records[2].ttft_ms == 100
    stats = latency_stats(model.records)
    assert stats.calls == 3


def test_latency_stats_percentiles_and_missing_ttft():
    stats = latency_stats(
        [
            LatencyRecord(ms=1000, ttft_ms=200),
            LatencyRecord(ms=3000, ttft_ms=400),
            LatencyRecord(ms=2000),
        ]
    )
    assert stats.calls == 3
    assert stats.p50 == 2000
    assert stats.p90 == 3000
    assert stats.ttft_p50 == 200
    assert stats.ttft_p90 == 400
    only_ms = latency_stats([LatencyRecord(ms=5)])
    assert only_ms.calls == 1
    assert only_ms.p50 == 5
    assert only_ms.p90 == 5
    assert only_ms.ttft_p50 is None
    assert only_ms.ttft_p90 is None
