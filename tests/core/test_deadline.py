import threading
import time

import pytest

from delve.core.deadline import (
    DeadlineExceededError,
    combine_signals,
    create_deadline,
    with_deadline,
)
from delve.core.types import ChatOptions, ChatRequest, UserMessage
from delve.llm.faults import fail_always, faults, faulty_model, slow_model
from delve.llm.retry import RetryOptions, with_retry
from tests.helpers.fake_model import ScriptedModel, make_reply


REQUEST = ChatRequest(messages=[UserMessage(content="你好")])


def test_deadline_remaining_expired_and_fake_clock():
    now = [0.0]
    deadline = create_deadline(1000, now=lambda: now[0])
    assert deadline.remaining() == 1000
    assert not deadline.expired()
    now[0] = 400
    assert deadline.remaining() == 600
    now[0] = 1000
    assert deadline.remaining() == 0
    assert deadline.expired()
    assert deadline.is_set()


def test_deadline_within_triggers_at_shorter_timeout():
    deadline = create_deadline(1000)
    child = deadline.within(20)
    started = time.monotonic()
    assert child.wait(0.5)
    assert child.is_set()
    assert time.monotonic() - started < 0.3


def test_with_deadline_cancels_slow_model_and_skips_expired_calls():
    slow = slow_model(ScriptedModel(name="slow").queue(make_reply("太慢了")), 1000)
    started = time.monotonic()
    with pytest.raises(DeadlineExceededError):
        with_deadline(slow, create_deadline(50)).chat(REQUEST)
    assert time.monotonic() - started < 0.5

    deadline = create_deadline(50)
    time.sleep(0.08)
    inner = ScriptedModel(name="counted").queue(make_reply("不应该调用"))
    with pytest.raises(DeadlineExceededError):
        with_deadline(inner, deadline).chat(REQUEST)
    assert inner.requests == []


def test_retry_stops_after_deadline_and_does_not_retry_deadline_errors():
    calls = []

    class CountingModel:
        name = "flaky"

        def chat(self, request, options=None):
            calls.append(options)
            raise faults.overloaded()

    flaky = faulty_model(CountingModel(), fail_always(faults.overloaded))
    retried = with_retry(
        flaky,
        RetryOptions(max_retries=10, base_delay_ms=30, max_delay_ms=30, random=lambda: 1.0),
    )
    deadline = create_deadline(80)
    started = time.monotonic()
    with pytest.raises(DeadlineExceededError):
        with_deadline(retried, deadline).chat(REQUEST)
    assert time.monotonic() - started < 0.5
    assert flaky.calls < 5


def test_combine_signals_uses_any_triggered():
    a = threading.Event()
    b = threading.Event()
    combined = combine_signals(a, b)
    assert combined is not None
    assert not combined.is_set()
    b.set()
    assert combined.is_set()
