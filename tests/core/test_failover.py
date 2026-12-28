import pytest

from delve.core.failover import AllFailedError, Cooldowns, run_with_failover


class Candidate:
    def __init__(self, name: str, error: Exception | None = None, result: str = "ok") -> None:
        self.name = name
        self.error = error
        self.result = result
        self.calls = 0

    def run(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def test_cooldowns_increase_backoff_cap_and_reset_on_success():
    now = [0.0]
    cooldowns = Cooldowns(base_ms=1000, max_ms=5000, now=lambda: now[0])
    assert [cooldowns.fail("a") for _ in range(5)] == [1000, 2000, 4000, 5000, 5000]
    assert cooldowns.failures("a") == 5
    assert not cooldowns.available("a")
    assert cooldowns.remaining("a") == 5000
    now[0] = 1000
    assert cooldowns.remaining("a") == 4000
    cooldowns.succeed("a")
    assert cooldowns.failures("a") == 0
    assert cooldowns.available("a")
    assert cooldowns.remaining("a") == 0


def test_run_with_failover_uses_ready_candidates_in_order_and_cooldowns_failed():
    now = [0.0]
    cooldowns = Cooldowns(base_ms=1000, max_ms=5000, now=lambda: now[0])
    primary = Candidate("primary", error=RuntimeError("down"))
    backup = Candidate("backup", result="backup ok")
    events = []
    result = run_with_failover(
        [primary, backup],
        lambda item: item.run(),
        cooldowns=cooldowns,
        should_failover=lambda _error, _kind: True,
        error_kind=lambda _error: "server",
        on_failover=lambda info: events.append(
            (info.from_name, info.to_name, info.cooldown_ms)
        ),
    )
    assert result == "backup ok"
    assert events == [("primary", "backup", 1000)]
    assert primary.calls == 1
    assert backup.calls == 1
    assert not cooldowns.available("primary")

    # 冷却中的 primary 被跳过；过了冷却时间，成功一次后清零并回到首选
    assert run_with_failover(
        [primary, backup],
        lambda item: item.run() if item.name == "backup" else "primary",
        cooldowns=cooldowns,
        should_failover=lambda _e, _k: True,
    ) == "backup ok"
    now[0] = 1000
    assert run_with_failover(
        [Candidate("primary", result="primary ok"), backup],
        lambda item: item.result,
        cooldowns=cooldowns,
    ) == "primary ok"
    assert cooldowns.failures("primary") == 0


def test_run_with_failover_when_all_cooling_tries_least_remaining_first():
    now = [0.0]
    cooldowns = Cooldowns(base_ms=1000, max_ms=5000, now=lambda: now[0])
    cooldowns.fail("a")
    cooldowns.fail("a")
    cooldowns.fail("b")
    tried = []

    def fn(item):
        tried.append(item.name)
        return "ok"

    assert run_with_failover(
        [Candidate("a"), Candidate("b")],
        fn,
        cooldowns=cooldowns,
    ) == "ok"
    assert tried == ["b"]


def test_run_with_failover_does_not_failover_when_disallowed_or_aborted():
    class Event:
        def __init__(self):
            self.value = False

        def is_set(self):
            return self.value

        def wait(self, timeout=None):
            return self.value

    primary = Candidate("primary", error=RuntimeError("bad request"))
    backup = Candidate("backup")
    with pytest.raises(RuntimeError, match="bad request"):
        run_with_failover(
            [primary, backup],
            lambda item: item.run(),
            should_failover=lambda _e, _k: False,
        )
    assert backup.calls == 0

    signal = Event()

    class AbortingModel:
        name = "primary"

        def __init__(self):
            self.calls = 0

        def chat(self, request, options=None):
            self.calls += 1
            signal.value = True
            from delve.llm.faults import faults

            raise faults.overloaded()

    from delve.core.types import ChatOptions, ChatRequest, UserMessage
    from delve.llm.failover import with_failover

    primary_model = AbortingModel()
    backup_model = CandidateModel("backup")
    with pytest.raises(Exception):
        with_failover([primary_model, backup_model]).chat(
            ChatRequest(messages=[UserMessage(content="hi")]),
            ChatOptions(signal=signal),
        )
    assert primary_model.calls == 1
    assert backup_model.calls == 0


def test_run_with_failover_all_failed_collects_attempts():
    from delve.llm.errors import ModelError

    a = Candidate("a", error=ModelError(429, "rate"))
    b = Candidate("b", error=ModelError(402, "quota"))
    with pytest.raises(AllFailedError) as caught:
        run_with_failover(
            [a, b],
            lambda item: item.run(),
            error_kind=lambda error: "rate_limit" if getattr(error, "status", None) == 429 else "quota",
            should_failover=lambda _e, _k: True,
        )
    assert [(attempt.name, attempt.kind) for attempt in caught.value.attempts] == [
        ("a", "rate_limit"),
        ("b", "quota"),
    ]
    assert "都失败了" in str(caught.value)


class CandidateModel:
    def __init__(self, name: str):
        self.name = name
        self.calls = 0

    def chat(self, request, options=None):
        self.calls += 1
        from delve.llm.faults import faults

        raise faults.overloaded()
