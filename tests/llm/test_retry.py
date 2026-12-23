from email.utils import format_datetime
from datetime import datetime, timezone, timedelta

import httpx
import pytest

from delve.core.agent import Agent
from delve.core.tool import ToolContext, run_tool_call
from delve.core.types import ChatOptions, ChatRequest, ToolCall, ToolCallFunction, UserMessage
from delve.llm.anthropic import create_anthropic_model
from delve.llm.errors import ModelError, NetworkError
from delve.llm.openai import create_openai_model
from delve.llm.retry import (
    RetryOptions,
    backoff_delay,
    classify_error,
    parse_retry_after,
    with_retry,
)
from tests.helpers.mock_llm import MockLLM
from tests.helpers.fake_model import make_tool_call

QUESTION = ChatRequest(messages=[UserMessage(content="你好")])


def fake_timers(**overrides):
    slept: list[float] = []
    retries: list = []
    options = RetryOptions(
        sleep=slept.append,
        random=lambda: 1,
        on_retry=retries.append,
        **overrides,
    )
    return slept, retries, options


def test_backoff_delay_doubles_until_max_and_uses_full_jitter():
    assert [backoff_delay(attempt, 500, 4000, lambda: 1.0) for attempt in range(6)] == [500, 1000, 2000, 4000, 4000, 4000]
    assert backoff_delay(2, 500, 4000, lambda: 0.0) == 0
    assert backoff_delay(2, 500, 4000, lambda: 0.5) == 1000


def test_parse_retry_after_seconds_ms_http_date():
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000
    assert parse_retry_after({"retry-after": "2"}) == 2000
    assert parse_retry_after({"retry-after-ms": "1500", "retry-after": "9"}) == 1500
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=5), usegmt=True)
    parsed = parse_retry_after({"retry-after": future})
    assert 3000 <= parsed <= 6000
    past = format_datetime(datetime.now(timezone.utc) - timedelta(seconds=5), usegmt=True)
    assert parse_retry_after({"retry-after": past}) == 0
    assert parse_retry_after({"retry-after": "garbage"}) is None
    assert parse_retry_after({}) is None


def test_classify_error_cases():
    def classify(error):
        return classify_error(error)

    rate = classify(ModelError(429, "rate limit"))
    assert rate.kind == "rate_limit" and rate.retryable
    quota = classify(ModelError(429, "You exceeded your current quota", code="insufficient_quota"))
    assert quota.kind == "quota" and not quota.retryable
    assert classify(ModelError(402, "pay")).kind == "quota"
    assert classify(ModelError(500, "x")).kind == "server"
    assert classify(ModelError(529, "overloaded")).kind == "server"
    assert classify(ModelError(503, "x")).retryable
    assert classify(ModelError(400, "maximum context length exceeded")).kind == "context_length"
    assert not classify(ModelError(413, "too large")).retryable
    assert classify(ModelError(401, "bad key")).kind == "auth"
    assert classify(ModelError(403, "forbidden")).kind == "auth"
    assert classify(ModelError(400, "invalid")).kind == "bad_request"
    assert classify(ModelError(408, "timeout")).kind == "timeout"
    assert classify(TimeoutError("slow")).kind == "timeout"
    assert classify(httpx.ReadTimeout("slow")).kind == "timeout"
    assert classify(NetworkError("down")).kind == "network"
    assert classify(httpx.ConnectError("down")).kind == "network"
    assert classify(KeyboardInterrupt()).kind == "aborted"
    assert not classify(ValueError("?" )).retryable


def test_with_retry_respects_retry_after(mock_llm: MockLLM):
    mock_llm.fail(status=429, message="Rate limit reached", headers={"Retry-After": "2"}).reply(content="你好！")
    slept, retries, options = fake_timers()
    result = with_retry(create_openai_model(), options).chat(QUESTION)
    assert result.message.content == "你好！"
    assert len(mock_llm.requests) == 2
    assert slept == [2000]
    assert retries[0].attempt == 1
    assert retries[0].kind == "rate_limit"
    assert retries[0].delay_ms == 2000


def test_with_retry_503_exponential(mock_llm: MockLLM):
    mock_llm.fail(status=503).fail(status=503).reply(content="恢复了")
    slept, _, options = fake_timers(base_delay_ms=500)
    result = with_retry(create_openai_model(), options).chat(QUESTION)
    assert result.message.content == "恢复了"
    assert slept == [500, 1000]


def test_with_retry_non_retryable_and_exhausted(mock_llm: MockLLM):
    mock_llm.fail(status=400, message="Invalid request")
    _, _, options = fake_timers()
    with pytest.raises(ModelError):
        with_retry(create_openai_model(), options).chat(QUESTION)
    assert len(mock_llm.requests) == 1

    mock_llm.reset()
    mock_llm.fail(status=429, message="You exceeded your current quota", code="insufficient_quota")
    with pytest.raises(ModelError, match="quota"):
        with_retry(create_openai_model(), options).chat(QUESTION)
    assert len(mock_llm.requests) == 1

    mock_llm.reset()
    for index in range(4):
        mock_llm.fail(status=503, message=f"第 {index + 1} 次失败")
    slept, _, options = fake_timers(max_retries=3)
    with pytest.raises(ModelError, match="第 4 次失败"):
        with_retry(create_openai_model(), options).chat(QUESTION)
    assert len(mock_llm.requests) == 4


def test_with_retry_timeout_and_partial_network(mock_llm: MockLLM):
    mock_llm.reply(content="太慢了", delay_ms=1000).reply(content="这次快")
    slept, retries, options = fake_timers(timeout_ms=100)
    result = with_retry(create_openai_model(), options).chat(QUESTION)
    assert result.message.content == "这次快"
    assert retries[0].kind == "timeout"

    mock_llm.reset()
    mock_llm.fail(disconnect=True).reply(content="这段话传到一半就断了", disconnect_after=4).reply(content="完整的回答")
    slept, retries, options = fake_timers()
    pieces: list[str] = []
    result = with_retry(create_openai_model(), options).chat(
        QUESTION, ChatOptions(on_text=pieces.append)
    )
    assert result.message.content == "完整的回答"
    assert [(item.kind, item.partial) for item in retries] == [("network", False), ("network", True)]


def test_with_retry_max_retry_after_and_anthropic_529(mock_llm: MockLLM):
    mock_llm.fail(status=429, headers={"Retry-After": "120"}).reply(content="不应该用到")
    slept, _, options = fake_timers(max_retry_after_ms=60_000)
    with pytest.raises(ModelError):
        with_retry(create_openai_model(), options).chat(QUESTION)
    assert slept == []

    mock_llm.reset()
    mock_llm.fail(status=529, message="Overloaded").reply(content="恢复了")
    _, retries, options = fake_timers()
    result = with_retry(create_anthropic_model(), options).chat(QUESTION)
    assert result.message.content == "恢复了"
    assert retries[0].kind == "server"


def test_with_retry_in_agent_does_not_reexecute_tool(mock_llm: MockLLM, workspace):
    mock_llm.reply(tool_calls=[{"name": "write_file", "arguments": {"path": "log.txt", "content": "只写一次"}}]).fail(status=503).reply(content="写好了。")
    _, _, options = fake_timers()

    def confirm(request):
        return True

    from delve.tools import create_tools
    from delve.core.tool import ToolContext

    class WrappingModel:
        name = "wrapped"

        def __init__(self, inner):
            self.inner = inner

        def chat(self, request, chat_options=None):
            return self.inner.chat(request, chat_options)

    model = WrappingModel(with_retry(create_openai_model(), options))
    executed: list[str] = []

    def on_tool_call(call, result):
        executed.append(call.function.name)

    result = Agent(
        model,
        create_tools(workspace),
        on_tool_call=on_tool_call,
        confirm=confirm,
    ).run("写个文件")
    assert result.outcome == "ok"
    assert executed == ["write_file"]
