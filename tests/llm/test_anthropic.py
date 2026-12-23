import pytest

from delve.core.types import (
    AssistantMessage,
    ChatOptions,
    ChatRequest,
    SystemMessage,
    ThinkingBlock,
    ToolCall,
    ToolCallFunction,
    ToolMessage,
    UserMessage,
)
from delve.core.usage import Usage
from delve.llm.anthropic import (
    AnthropicConfig,
    create_anthropic_model,
    to_anthropic_request,
    to_finish_reason,
    to_usage,
)
from delve.llm.errors import ModelError
from tests.helpers.mock_llm import MockLLM

CONFIG = AnthropicConfig(base_url="http://example.test", api_key="k", model="mock-model")
CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "计算算式",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
    },
}
HISTORY = [
    SystemMessage(content="你是一个能使用工具的助手。"),
    UserMessage(content="算一下 1+1 和 2+2"),
    AssistantMessage(
        content="我来算一下。",
        tool_calls=[
            ToolCall(id="call_a", function=ToolCallFunction(name="calculator", arguments='{"expression":"1+1"}')),
            ToolCall(id="call_b", function=ToolCallFunction(name="calculator", arguments='{"expression":"2+2"}')),
        ],
    ),
    ToolMessage(tool_call_id="call_a", content="2"),
    ToolMessage(tool_call_id="call_b", content="4"),
    AssistantMessage(content="1+1=2，2+2=4。"),
    UserMessage(content="谢谢！"),
]
QUESTION = [UserMessage(content="你好")]


def test_request_hoists_system_and_converts_blocks():
    body = to_anthropic_request(ChatRequest(messages=HISTORY), CONFIG)
    assert body["system"] == "你是一个能使用工具的助手。"
    assert all(message["role"] in ("user", "assistant") for message in body["messages"])
    assert body["messages"][0] == {"role": "user", "content": [{"type": "text", "text": "算一下 1+1 和 2+2"}]}
    assert body["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "我来算一下。"},
            {"type": "tool_use", "id": "call_a", "name": "calculator", "input": {"expression": "1+1"}},
            {"type": "tool_use", "id": "call_b", "name": "calculator", "input": {"expression": "2+2"}},
        ],
    }
    assert body["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "call_a", "content": "2"},
            {"type": "tool_result", "tool_use_id": "call_b", "content": "4"},
        ],
    }
    assert [message["role"] for message in body["messages"]] == ["user", "assistant", "user", "assistant", "user"]


def test_request_merges_user_followup_after_tool_results():
    messages = [*HISTORY[:5], UserMessage(content="换成乘法呢？")]
    body = to_anthropic_request(ChatRequest(messages=messages), CONFIG)
    assert body["messages"][-1] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "call_a", "content": "2"},
            {"type": "tool_result", "tool_use_id": "call_b", "content": "4"},
            {"type": "text", "text": "换成乘法呢？"},
        ],
    }


def test_request_tools_tool_choice_and_limits():
    body = to_anthropic_request(ChatRequest(messages=HISTORY, tools=[CALC_TOOL]), CONFIG)
    assert body["tools"] == [
        {"name": "calculator", "input_schema": CALC_TOOL["function"]["parameters"], "description": "计算算式"}
    ]
    assert "tools" not in to_anthropic_request(ChatRequest(messages=HISTORY, tools=[]), CONFIG)

    def choice(tool_choice):
        return to_anthropic_request(ChatRequest(messages=HISTORY, tools=[CALC_TOOL], tool_choice=tool_choice), CONFIG).get("tool_choice")

    assert choice("auto") == {"type": "auto"}
    assert choice("none") == {"type": "none"}
    assert choice("required") == {"type": "any"}
    assert choice({"type": "function", "function": {"name": "calculator"}}) == {"type": "tool", "name": "calculator"}
    assert choice(None) is None

    assert to_anthropic_request(ChatRequest(messages=HISTORY), CONFIG)["max_tokens"] == 8192
    config = AnthropicConfig(base_url="http://x", api_key="k", model="m", max_tokens=1000)
    assert to_anthropic_request(ChatRequest(messages=HISTORY), config)["max_tokens"] == 1000
    body = to_anthropic_request(ChatRequest(messages=HISTORY, max_tokens=50, stop=["。"]), CONFIG)
    assert body["max_tokens"] == 50
    assert body["stop_sequences"] == ["。"]


def test_request_thinking_blocks_and_invalid_arguments():
    messages = [
        UserMessage(content="算 1+1"),
        AssistantMessage(
            content=None,
            reasoning_content="需要计算",
            thinking_blocks=[ThinkingBlock(thinking="需要计算", signature="sig-1")],
            tool_calls=[ToolCall(id="call_a", function=ToolCallFunction(name="calculator", arguments='{"expression":"1+1"}'))],
        ),
        ToolMessage(tool_call_id="call_a", content="2"),
        AssistantMessage(content="等于 2", reasoning_content="来自 OpenAI 兼容接口的思考，没有签名"),
    ]
    body = to_anthropic_request(ChatRequest(messages=messages), CONFIG)
    assert body["messages"][1]["content"][0] == {"type": "thinking", "thinking": "需要计算", "signature": "sig-1"}
    assert body["messages"][3]["content"] == [{"type": "text", "text": "等于 2"}]

    messages = [
        UserMessage(content="算一下"),
        AssistantMessage(
            tool_calls=[ToolCall(id="call_x", function=ToolCallFunction(name="calculator", arguments='{"expr'))]
        ),
        ToolMessage(tool_call_id="call_x", content="参数不是合法的 JSON"),
    ]
    body = to_anthropic_request(ChatRequest(messages=messages), CONFIG)
    assert body["messages"][1]["content"][0] == {
        "type": "tool_use",
        "id": "call_x",
        "name": "calculator",
        "input": {},
    }


def test_finish_reason_and_usage_conversion():
    assert to_finish_reason("end_turn") == "stop"
    assert to_finish_reason("stop_sequence") == "stop"
    assert to_finish_reason("tool_use") == "tool_calls"
    assert to_finish_reason("max_tokens") == "length"
    assert to_finish_reason("refusal") == "content_filter"
    assert to_finish_reason("pause_turn") == "pause_turn"

    assert to_usage(
        {"input_tokens": 50, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200, "output_tokens": 30}
    ) == Usage(input_tokens=1250, cached_tokens=1000, output_tokens=30)
    assert to_usage({"input_tokens": 10, "output_tokens": 5, "output_tokens_details": {"thinking_tokens": 3}}) == Usage(
        input_tokens=10, output_tokens=5, reasoning_tokens=3
    )


def test_anthropic_stream_text(mock_llm: MockLLM):
    mock_llm.reply(
        {
            "content": "你好！我是一个能用工具的助手。",
            "usage": {"prompt_tokens": 120, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 100}},
        }
    )
    pieces: list[str] = []
    result = create_anthropic_model().chat(ChatRequest(messages=QUESTION), ChatOptions(on_text=pieces.append))
    assert len(pieces) > 1
    assert "".join(pieces) == "你好！我是一个能用工具的助手。"
    assert result.message.content == "你好！我是一个能用工具的助手。"
    assert result.finish_reason == "stop"
    assert result.usage == Usage(input_tokens=120, cached_tokens=100, output_tokens=12)
    assert mock_llm.anthropic_requests[0]["model"] == "mock-model"
    assert mock_llm.anthropic_requests[0]["stream"] is True
    assert mock_llm.anthropic_requests[0]["max_tokens"] == 8192


def test_anthropic_stream_tool_calls_and_thinking(mock_llm: MockLLM):
    mock_llm.reply({"tool_calls": [{"id": "toolu_1", "name": "calculator", "arguments": {"expression": "(1+2)*3"}}]})
    result = create_anthropic_model().chat(ChatRequest(messages=QUESTION, tools=[CALC_TOOL]))
    assert result.finish_reason == "tool_calls"
    assert result.message.content is None
    call = result.message.tool_calls[0]
    assert call.id == "toolu_1"
    assert call.function.model_dump() == {"name": "calculator", "arguments": '{"expression":"(1+2)*3"}'}

    mock_llm.reply({"reasoning": "用户在打招呼", "content": "你好！"})
    thinking: list[str] = []
    result = create_anthropic_model().chat(ChatRequest(messages=QUESTION), ChatOptions(on_reasoning=thinking.append))
    assert "".join(thinking) == "用户在打招呼"
    assert result.message.reasoning_content == "用户在打招呼"
    assert result.message.thinking_blocks == [ThinkingBlock(thinking="用户在打招呼", signature="mock-signature-1")]


def test_anthropic_stream_finish_reasons_and_error(mock_llm: MockLLM):
    mock_llm.reply({"content": "写到一半", "finish_reason": "length"})
    mock_llm.reply({"content": "", "finish_reason": "content_filter"})
    assert create_anthropic_model().chat(ChatRequest(messages=QUESTION)).finish_reason == "length"
    assert create_anthropic_model().chat(ChatRequest(messages=QUESTION)).finish_reason == "content_filter"

    mock_llm.fail(status=529, message="Overloaded", type="overloaded_error")
    with pytest.raises(ModelError) as info:
        create_anthropic_model().chat(ChatRequest(messages=QUESTION))
    assert info.value.status == 529
    assert info.value.type == "overloaded_error"


def test_anthropic_stream_disconnect_without_message_stop(mock_llm: MockLLM):
    mock_llm.reply({"content": "这段话传不完整，连接就断了。", "disconnect_after": 4})
    with pytest.raises(Exception):
        create_anthropic_model().chat(ChatRequest(messages=QUESTION))
