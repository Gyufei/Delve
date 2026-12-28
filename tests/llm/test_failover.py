import pytest

from delve.core.failover import AllFailedError, Cooldowns
from delve.core.types import ChatOptions, ChatRequest, UserMessage
from delve.llm.errors import ModelError
from delve.llm.failover import FAILOVER_KINDS, with_failover
from delve.llm.faults import (
    fail_always,
    fail_on,
    fail_rate,
    faulty_model,
    faults,
)
from delve.llm.providers import create_alt_model, create_failover_model
from delve.llm.retry import RetryOptions
from tests.helpers.fake_model import ScriptedModel, make_reply

QUESTION = ChatRequest(messages=[UserMessage(content="你好")])


class RecordingModel:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    def chat(self, request, options=None):
        self.calls += 1
        return make_reply(f"{self.name} ok")


def test_failover_switches_to_backup_then_uses_cooldown_and_resets():
    now = [0.0]
    cooldowns = Cooldowns(base_ms=1000, max_ms=5000, now=lambda: now[0])
    primary = faulty_model(
        ScriptedModel(name="primary").queue(make_reply("primary 回答")),
        fail_on(1, faults.overloaded),
        name="primary",
    )
    backup = ScriptedModel(name="backup").queue(
        make_reply("backup 回答 1"), make_reply("backup 回答 2")
    )
    switched = []
    model = with_failover(
        [primary, backup],
        cooldowns=cooldowns,
        on_failover=lambda info: switched.append(
            f"{info.from_name} → {info.to_name}（冷却 {info.cooldown_ms:g}）"
        ),
    )
    assert model.name == "failover(primary, backup)"
    assert model.chat(QUESTION).message.content == "backup 回答 1"
    assert primary.calls == 1
    assert switched == ["primary → backup（冷却 1000）"]

    assert model.chat(QUESTION).message.content == "backup 回答 2"
    assert primary.calls == 1

    now[0] = 1000
    assert model.chat(QUESTION).message.content == "primary 回答"
    assert primary.calls == 2
    assert cooldowns.failures("primary") == 0


def test_failover_does_not_switch_on_bad_request():
    primary = faulty_model(
        RecordingModel("primary"), fail_always(faults.bad_request), name="primary"
    )
    backup = RecordingModel("backup")
    with pytest.raises(ModelError) as caught:
        with_failover([primary, backup]).chat(QUESTION)
    assert caught.value.status == 400
    assert backup.calls == 0


def test_failover_all_failed_records_attempt_kinds():
    first = faulty_model(RecordingModel("a"), fail_always(faults.rate_limit), name="a")
    second = faulty_model(RecordingModel("b"), fail_always(faults.quota), name="b")
    with pytest.raises(AllFailedError) as caught:
        with_failover([first, second]).chat(QUESTION)
    assert [
        (attempt.name, attempt.kind) for attempt in caught.value.attempts
    ] == [("a", "rate_limit"), ("b", "quota")]
    assert "rate_limit" in str(caught.value)
    assert "quota" in str(caught.value)


def test_failover_tries_least_remaining_when_all_cooling():
    now = [0.0]
    cooldowns = Cooldowns(base_ms=1000, max_ms=5000, now=lambda: now[0])
    cooldowns.fail("a")
    cooldowns.fail("a")
    cooldowns.fail("b")
    a = RecordingModel("a")
    b = RecordingModel("b")
    model = with_failover([a, b], cooldowns=cooldowns)
    assert model.chat(QUESTION).message.content == "b ok"
    assert a.calls == 0
    assert b.calls == 1


def test_failover_does_not_switch_after_partial_text_or_reasoning():
    class PartialThenFail:
        name = "primary"

        def chat(self, request, options=None):
            if options and options.on_text:
                options.on_text("潮汐协议")
            raise faults.overloaded()

    backup = RecordingModel("backup")
    pieces = []
    with pytest.raises(ModelError):
        with_failover([PartialThenFail(), backup]).chat(
            QUESTION, ChatOptions(on_text=pieces.append)
        )
    assert pieces == ["潮汐协议"]
    assert backup.calls == 0

    class ReasoningThenFail:
        name = "primary"

        def chat(self, request, options=None):
            if options and options.on_reasoning:
                options.on_reasoning("想一下")
            raise faults.overloaded()

    backup2 = RecordingModel("backup")
    reasoning = []
    with pytest.raises(ModelError):
        with_failover([ReasoningThenFail(), backup2]).chat(
            QUESTION, ChatOptions(on_reasoning=reasoning.append)
        )
    assert reasoning == ["想一下"]
    assert backup2.calls == 0


def test_failover_does_not_switch_when_signal_aborted():
    signal = ChatOptions(signal=type("Signal", (), {"is_set": lambda self: True})())
    a = RecordingModel("a")
    b = RecordingModel("b")
    with pytest.raises(Exception):
        with_failover([a, b]).chat(QUESTION, signal)
    assert a.calls == 0
    assert b.calls == 0


def test_fault_model_rate_sequence_and_kinds():
    assert FAILOVER_KINDS == {
        "rate_limit",
        "server",
        "timeout",
        "network",
        "quota",
        "auth",
    }
    sequence = iter([0.1, 0.9, 0.2, 0.8])
    model = faulty_model(
        ScriptedModel(name="base").queue(
            make_reply("ok1"), make_reply("ok2")
        ),
        fail_rate(0.5, faults.overloaded, random=lambda: next(sequence)),
        name="faulty",
    )
    with pytest.raises(ModelError):
        model.chat(QUESTION)
    assert model.chat(QUESTION).message.content == "ok1"
    with pytest.raises(ModelError):
        model.chat(QUESTION)
    assert model.chat(QUESTION).message.content == "ok2"
    assert model.calls == 4
    assert faults.rate_limit().status == 429
    assert faults.quota().status == 402
    assert faults.bad_request().status == 400


def test_alt_model_and_failover_model_configuration(mock_llm):
    assert create_alt_model() is None

    mock_llm.reply(content="备用回答")
    import os

    os.environ["ALT_MODEL"] = "alt-model"
    alt = create_alt_model()
    assert alt is not None
    assert alt.name == "openai:alt-model"

    primary = faulty_model(
        RecordingModel("primary"), fail_always(faults.overloaded), name="primary"
    )
    backup = ScriptedModel(name="backup").queue(make_reply("备用回答"))
    fast = RetryOptions(
        max_retries=1,
        base_delay_ms=0,
        max_delay_ms=0,
        random=lambda: 0.0,
        sleep=lambda _: None,
    )
    switched = []
    model = create_failover_model(
        primary,
        alt=backup,
        retry_options=fast,
        on_failover=lambda info: switched.append(info.from_name),
    )
    assert model.name == "failover(primary, backup)"
    assert model.chat(QUESTION).message.content == "备用回答"
    assert primary.calls == 2
    assert switched == ["primary"]


def test_failover_inner_retry_can_recover_without_switching():
    primary = faulty_model(
        RecordingModel("primary"), fail_on(1, faults.overloaded), name="primary"
    )
    backup = RecordingModel("backup")
    fast = RetryOptions(
        max_retries=1,
        base_delay_ms=0,
        max_delay_ms=0,
        random=lambda: 0.0,
        sleep=lambda _: None,
    )
    model = create_failover_model(
        primary,
        alt=backup,
        retry_options=fast,
    )
    assert model.chat(QUESTION).message.content == "primary ok"
    assert primary.calls == 2
    assert backup.calls == 0
