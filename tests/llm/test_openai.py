import httpx
import pytest

from delve.core.types import (
    ChatOptions,
    ChatRequest,
    SystemMessage,
    ToolCall,
    ToolCallFunction,
    UserMessage,
)
from delve.core.usage import Usage, calc_cost, parse_usage, Price
from delve.llm.errors import ModelError
from delve.llm.openai import (
    OpenAIConfig,
    create_accumulator,
    create_openai_model,
    openai_config_from_env,
    to_request_body,
)
from tests.helpers.mock_llm import MockLLM

QUESTION = [UserMessage(content="你好")]


def test_accumulator_joins_text_and_tool_arguments_by_index():
    acc = create_accumulator()

    def delta(value):
        return {"choices": [{"delta": value, "finish_reason": None}]}

    acc.push(delta({"role": "assistant", "content": ""}))
    assert acc.push(delta({"content": "杭州是"})) == ("杭州是", "")
    acc.push(delta({"content": "浙江省会。"}))
    acc.push(delta({"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "lookup_term", "arguments": ""}}]}))
    acc.push(delta({"tool_calls": [{"index": 0, "function": {"arguments": '{"term":'}}]}))
    acc.push(delta({"tool_calls": [{"index": 1, "id": "call_b", "function": {"name": "lookup_term", "arguments": '{"te'}}]}))
    acc.push(delta({"tool_calls": [{"index": 0, "function": {"arguments": '"Agent"}'}}]}))
    acc.push(delta({"tool_calls": [{"index": 1, "function": {"arguments": 'rm":"MCP"}'}}]}))
    acc.push({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})

    result = acc.result()
    assert result.finish_reason == "tool_calls"
    assert result.message.content == "杭州是浙江省会。"
    assert [call.model_dump() for call in result.message.tool_calls] == [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "lookup_term", "arguments": '{"term":"Agent"}'},
        },
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "lookup_term", "arguments": '{"term":"MCP"}'},
        },
    ]


def test_accumulator_tool_only_content_is_none_and_usage_chunk():
    acc = create_accumulator()
    acc.push({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "calc", "arguments": "{}"}}]}, "finish_reason": None}]})
    acc.push({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
    acc.push({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 1}})
    result = acc.result()
    assert result.message.content is None
    assert result.usage.input_tokens == 20
    assert result.usage.output_tokens == 1


def test_accumulator_does_not_duplicate_id_or_name_when_repeated():
    acc = create_accumulator()
    for piece in ['{"term"', ':"MCP"}']:
        acc.push(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "lookup_term", "arguments": piece},
                                }
                            ]
                        }
                    }
                ]
            }
        )
    call = acc.result().message.tool_calls[0]
    assert call.id == "call_1"
    assert call.function.name == "lookup_term"
    assert call.function.arguments == '{"term":"MCP"}'


def test_accumulator_reasoning_and_usage_on_finish_chunk():
    acc = create_accumulator()
    assert acc.push({"choices": [{"delta": {"reasoning_content": "用户在"}}]}) == ("", "用户在")
    acc.push({"choices": [{"delta": {"reasoning_content": "打招呼。"}}]})
    acc.push({"choices": [{"delta": {"content": "你好！"}}]})
    acc.push({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 2}})
    result = acc.result()
    assert result.message.reasoning_content == "用户在打招呼。"
    assert result.message.content == "你好！"
    assert result.usage.input_tokens == 30
    assert result.usage.output_tokens == 2


def test_parse_usage_variants():
    assert parse_usage(
        {
            "prompt_tokens": 1200,
            "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 1024},
            "completion_tokens_details": {"reasoning_tokens": 180},
        }
    ) == Usage(input_tokens=1200, cached_tokens=1024, output_tokens=300, reasoning_tokens=180)
    assert parse_usage(
        {
            "prompt_tokens": 800,
            "completion_tokens": 50,
            "prompt_cache_hit_tokens": 640,
            "prompt_cache_miss_tokens": 160,
        }
    ) == Usage(input_tokens=800, cached_tokens=640, output_tokens=50)
    assert parse_usage(None) == Usage()


def test_calc_cost_uses_cached_price_or_input_price():
    usage = Usage(input_tokens=1_000_000, cached_tokens=400_000, output_tokens=500_000, reasoning_tokens=200_000)
    assert calc_cost(usage, Price(input=2, cached_input=0.5, output=8)) == pytest.approx(5.4)
    usage = Usage(input_tokens=3000, cached_tokens=1000, output_tokens=1000)
    assert calc_cost(usage, Price(input=4, output=16)) == pytest.approx((3000 * 4 + 1000 * 16) / 1_000_000)


def test_to_request_body_mapping_and_omissions():
    request = ChatRequest(
        messages=[SystemMessage(content="sys"), *QUESTION],
        temperature=0.2,
        top_p=0.9,
        max_tokens=100,
        stop=["。"],
    )
    body = to_request_body(request, "mock-model")
    assert body["model"] == "mock-model"
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "你好"}]
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.9
    assert body["max_tokens"] == 100
    assert body["stop"] == ["。"]

    bare = to_request_body(ChatRequest(messages=QUESTION, tools=[]), "mock-model")
    for key in ["temperature", "top_p", "max_tokens", "stop", "tools"]:
        assert key not in bare


def test_openai_chat_roundtrip_usage_and_callbacks(mock_llm: MockLLM):
    long_answer = "杭州是浙江省的省会，西湖、灵隐寺、龙井茶都很有名，也是很多互联网公司的所在地。"
    mock_llm.reply(
        {
            "content": long_answer,
            "reasoning": "用户想了解杭州。",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 7},
            },
        }
    )
    model = create_openai_model()
    pieces: list[str] = []
    thinking: list[str] = []
    result = model.chat(
        ChatRequest(messages=QUESTION),
        options=ChatOptions(on_text=pieces.append, on_reasoning=thinking.append),
    )
    assert len(pieces) > 5
    assert "".join(pieces) == long_answer
    assert "".join(thinking) == "用户想了解杭州。"
    assert result.message.content == long_answer
    assert result.message.reasoning_content == "用户想了解杭州。"
    assert result.finish_reason == "stop"
    assert result.usage.input_tokens == 10
    assert result.usage.cached_tokens == 4
    assert result.usage.output_tokens == 30
    assert result.usage.reasoning_tokens == 7
    request = mock_llm.requests[0]
    assert request["model"] == "mock-model"
    assert request["messages"] == [{"role": "user", "content": "你好"}]
    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}


def test_openai_chat_tool_calls_and_tools_echo(mock_llm: MockLLM):
    tools = [
        {
            "type": "function",
            "function": {"name": "lookup_term", "parameters": {"type": "object"}},
        }
    ]
    mock_llm.reply({"tool_calls": [{"id": "call_1", "name": "lookup_term", "arguments": {"term": "MCP"}}]})
    result = create_openai_model().chat(ChatRequest(messages=QUESTION, tools=tools))
    assert mock_llm.requests[0]["tools"] == tools
    assert result.finish_reason == "tool_calls"
    call = result.message.tool_calls[0]
    assert call.id == "call_1"
    assert call.function.model_dump() == {"name": "lookup_term", "arguments": '{"term":"MCP"}'}


def test_openai_chat_errors_preserve_status_type_code_headers_and_raw_body(mock_llm: MockLLM):
    mock_llm.fail(status=401, message="Authentication Fails, Your api key is invalid", type="authentication_error")
    with pytest.raises(ModelError) as info:
        create_openai_model().chat(ChatRequest(messages=QUESTION))
    error = info.value
    assert error.status == 401
    assert error.type == "authentication_error"
    assert "401" in str(error)
    assert "api key is invalid" in str(error)

    mock_llm.fail(
        status=429,
        message="You exceeded your current quota",
        code="insufficient_quota",
        headers={"Retry-After": "20"},
    )
    with pytest.raises(ModelError) as info:
        create_openai_model().chat(ChatRequest(messages=QUESTION))
    error = info.value
    assert error.code == "insufficient_quota"
    assert error.headers.get("retry-after") == "20"

    mock_llm.fail(status=502, body="<html><body><h1>502 Bad Gateway</h1></body></html>")
    with pytest.raises(ModelError) as info:
        create_openai_model().chat(ChatRequest(messages=QUESTION))
    assert info.value.status == 502
    assert "Bad Gateway" in str(info.value)


def test_openai_chat_disconnect_and_missing_finish_reason(mock_llm: MockLLM):
    mock_llm.reply({"content": "这段话传不完整，连接就断了。", "disconnect_after": 4})
    with pytest.raises(Exception):
        create_openai_model().chat(ChatRequest(messages=QUESTION))


def test_openai_config_from_env_requires_all_fields(monkeypatch):
    with pytest.raises(RuntimeError, match="OPENAI_BASE_URL"):
        openai_config_from_env()
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_MODEL", "m")
    assert openai_config_from_env() == OpenAIConfig(base_url="http://localhost:1/v1", api_key="k", model="m")
