from delve.core.trace import create_tracer
from delve.core.types import (
    ChatRequest,
    SystemMessage,
    UserMessage,
)
from delve.core.usage import Usage
from delve.llm.errors import ModelError
from delve.llm.retry import RetryOptions, with_retry
from delve.llm.trace import (
    TracedModel,
    ensure_traced_model,
    split_model_name,
    trace_model,
)
from tests.helpers.fake_model import ScriptedModel, make_reply, make_tool_call


def test_split_model_name_handles_prefix_and_missing_separator():
    assert split_model_name("openai:mock-model") == ("openai", "mock-model")
    assert split_model_name("scripted") == ("scripted", "scripted")
    assert split_model_name("anthropic:") == ("anthropic", "anthropic")


def test_traced_model_records_request_response_and_redacted_content():
    tracer = create_tracer()
    usage = Usage(
        input_tokens=10,
        cached_tokens=4,
        output_tokens=3,
        reasoning_tokens=1,
    )
    reply = make_reply(
        content="结果 联系 me@example.com，密钥 sk-abcdef1234567890",
        tool_calls=[make_tool_call("calculator", {"expression": "1 + 1"})],
        usage=usage,
    )
    base = ScriptedModel(name="openai:mock-model", replies=[reply])
    traced = trace_model(
        base,
        tracer,
        capture_content=True,
        max_content_chars=500,
    )
    request = ChatRequest(
        messages=[
            SystemMessage(content="你是助手"),
            UserMessage(content="我的邮箱 me@example.com，密钥 sk-abcdef1234567890"),
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "计算",
                    "parameters": {},
                },
            }
        ],
        temperature=0.2,
        top_p=0.9,
        max_tokens=100,
        stop=["END"],
    )
    result = traced.chat(request)
    assert result is reply
    assert len(tracer.finished) == 1
    span = tracer.finished[0]
    assert span.name == "chat mock-model"
    assert span.kind == "client"
    assert span.status.code == "ok"
    attrs = span.attributes
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.provider.name"] == "openai"
    assert attrs["gen_ai.request.model"] == "mock-model"
    assert attrs["delve.request.message_count"] == 2
    assert attrs["delve.request.tool_count"] == 1
    assert attrs["gen_ai.request.temperature"] == 0.2
    assert attrs["gen_ai.request.top_p"] == 0.9
    assert attrs["gen_ai.request.max_tokens"] == 100
    assert attrs["gen_ai.request.stop_sequences"] == ["END"]
    input_text = str(attrs["gen_ai.input.messages"])
    assert "me@example.com" not in input_text
    assert "sk-abcdef1234567890" not in input_text
    assert "[邮箱]" in input_text
    assert "[密钥]" in input_text
    output_text = str(attrs["gen_ai.output.messages"])
    assert "me@example.com" not in output_text
    assert "sk-abcdef1234567890" not in output_text
    assert attrs["gen_ai.response.model"] == "mock-model"
    assert attrs["gen_ai.response.finish_reasons"] == ["tool_calls"]
    assert attrs["gen_ai.usage.input_tokens"] == 10
    assert attrs["gen_ai.usage.output_tokens"] == 3
    assert attrs["delve.usage.cached_tokens"] == 4
    assert attrs["delve.usage.reasoning_tokens"] == 1
    assert attrs["delve.response.tool_call_count"] == 1


def test_traced_model_does_not_capture_content_by_default_and_accepts_provider():
    tracer = create_tracer()
    reply = make_reply(content="你好")
    base = ScriptedModel(name="mock-model", replies=[reply])
    traced = trace_model(base, tracer, provider="custom")
    traced.chat(ChatRequest(messages=[UserMessage(content="秘密内容")]))
    span = tracer.finished[0]
    assert span.attributes["gen_ai.provider.name"] == "custom"
    assert span.attributes["gen_ai.request.model"] == "mock-model"
    assert "gen_ai.input.messages" not in span.attributes
    assert "gen_ai.output.messages" not in span.attributes


def test_traced_model_classifies_model_errors_and_unknown_errors():
    tracer = create_tracer()
    failing = ScriptedModel(
        name="openai:mock-model",
        replies=[ModelError(429, "次数太多")],
    )
    traced = trace_model(failing, tracer)
    try:
        traced.chat(ChatRequest(messages=[UserMessage(content="你好")]))
        raise AssertionError("应该报错")
    except ModelError:
        pass
    span = tracer.finished[0]
    assert span.status.code == "error"
    assert span.status.message == "次数太多"
    assert span.attributes["error.type"] == "rate_limit"
    assert span.events[-1].name == "exception"
    assert span.events[-1].attributes["exception.type"] == "ModelError"

    unknown_tracer = create_tracer()
    unknown = trace_model(
        ScriptedModel(name="mock-model", replies=[ValueError("坏了")]),
        unknown_tracer,
    )
    try:
        unknown.chat(ChatRequest(messages=[UserMessage(content="你好")]))
        raise AssertionError("应该报错")
    except ValueError:
        pass
    unknown_span = unknown_tracer.finished[0]
    assert unknown_span.status.code == "error"
    assert unknown_span.attributes["error.type"] == "ValueError"


def test_ensure_traced_model_reuses_wrapper_for_same_tracer():
    base = ScriptedModel(name="openai:mock-model")
    assert trace_model(base, None) is base
    assert ensure_traced_model(base, None) is base
    tracer = create_tracer()
    wrapped = trace_model(base, tracer)
    assert isinstance(wrapped, TracedModel)
    assert ensure_traced_model(wrapped, tracer) is wrapped
    other = create_tracer()
    rewrapped = ensure_traced_model(wrapped, other)
    assert rewrapped is not wrapped
    assert isinstance(rewrapped, TracedModel)
    assert rewrapped.tracer is other
    assert rewrapped.name == "openai:mock-model"


def test_traced_retry_attaches_retry_event_to_chat_span():
    tracer = create_tracer()

    def on_retry(info):
        tracer.add_event(
            "retry",
            {
                "attempt": info.attempt,
                "delay_ms": info.delay_ms,
                "kind": info.kind,
                "partial": info.partial,
            },
        )

    base = ScriptedModel(
        name="openai:mock-model",
        replies=[
            ModelError(500, "暂时不可用"),
            make_reply(content="恢复了", usage=Usage(input_tokens=5)),
        ],
    )
    retrying = with_retry(
        base,
        RetryOptions(
            max_retries=1,
            base_delay_ms=10,
            sleep=lambda _delay: None,
            random=lambda: 0.5,
            on_retry=on_retry,
        ),
    )
    traced = trace_model(retrying, tracer)
    result = traced.chat(ChatRequest(messages=[UserMessage(content="你好")]))
    assert result.message.content == "恢复了"
    span = tracer.finished[0]
    assert span.name == "chat mock-model"
    assert span.status.code == "ok"
    retry_events = [event for event in span.events if event.name == "retry"]
    assert len(retry_events) == 1
    assert retry_events[0].attributes["attempt"] == 1
    assert retry_events[0].attributes["kind"] == "server"
    assert retry_events[0].attributes["delay_ms"] == 5
