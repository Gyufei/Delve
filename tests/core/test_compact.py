import pytest

from delve.core.compact import (
    SUMMARY_ACK,
    SUMMARY_PROMPT,
    PruneOptions,
    compact_history,
    format_transcript,
    prune_tool_outputs,
)
from delve.core.types import AssistantMessage, SystemMessage, ToolCall, ToolCallFunction, ToolMessage, UserMessage
from delve.core.usage import Usage
from tests.helpers.fake_model import ScriptedModel, make_reply

SYSTEM = SystemMessage(content="你是助手")


def turn(index, tool_output=None):
    output = tool_output if tool_output is not None else f"网页 {index} 的内容：{'正文' * 400}"
    return [
        UserMessage(content=f"第 {index} 个问题"),
        AssistantMessage(
            tool_calls=[
                ToolCall(
                    id=f"call_{index}",
                    function=ToolCallFunction(name="fetch_page", arguments=f'{{"url":"https://e.example/{index}"}}'),
                )
            ]
        ),
        ToolMessage(tool_call_id=f"call_{index}", content=output),
        AssistantMessage(content=f"第 {index} 个回答"),
    ]


def test_prune_tool_outputs_keeps_recent_and_does_not_mutate():
    messages = [SYSTEM, *turn(1), *turn(2), *turn(3)]
    result = prune_tool_outputs(messages, PruneOptions(keep_recent_turns=2))
    assert result.pruned == 1
    assert len(result.messages) == len(messages)
    assert result.messages[0] == SYSTEM
    assert "已清理" in result.messages[3].content
    assert "原来有" in result.messages[3].content
    assert result.messages[2] == messages[2]
    assert result.messages[5:] == messages[5:]
    assert "网页 1 的内容" in messages[3].content

    short = [SYSTEM, *turn(1, "42"), *turn(2), *turn(3)]
    assert prune_tool_outputs(short, PruneOptions(keep_recent_turns=2)).pruned == 0


def test_format_transcript_compacts_long_tool_result():
    text = format_transcript([turn(1)])
    assert "用户：第 1 个问题" in text
    assert '助手调用了工具 fetch_page，参数 {"url":"https://e.example/1"}' in text
    assert "工具结果：网页 1 的内容" in text
    assert "助手：第 1 个回答" in text
    assert len(text) < 1800


def test_compact_history_summary_and_ack_and_error():
    model = ScriptedModel().queue(make_reply("## 用户的目标\n查潮汐协议", usage=Usage(input_tokens=300)))
    messages = [SYSTEM, *turn(1), *turn(2), *turn(3)]
    result = compact_history(messages, model, keep_recent_turns=1)
    request = model.requests[0]
    assert isinstance(request.messages[0], SystemMessage)
    assert request.messages[0].content == SUMMARY_PROMPT
    assert "第 1 个问题" in request.messages[1].content
    assert "第 2 个回答" in request.messages[1].content
    assert "第 3 个问题" not in request.messages[1].content
    assert result.compacted_turns == 2
    assert [message.role for message in result.messages] == ["system", "user", "assistant", "user", "assistant", "tool", "assistant"]
    assert "查潮汐协议" in result.messages[1].content
    assert result.messages[2].content == SUMMARY_ACK
    assert result.messages[3:] == turn(3)
    assert result.usage == Usage(input_tokens=300)


def test_compact_history_noop_and_empty_summary():
    model = ScriptedModel()
    messages = [SYSTEM, *turn(1)]
    result = compact_history(messages, model, keep_recent_turns=2)
    assert result.messages == messages
    assert result.summary == ""
    assert result.compacted_turns == 0
    assert model.requests == []

    model = ScriptedModel().queue(make_reply("   "))
    with pytest.raises(RuntimeError, match="摘要"):
        compact_history([SYSTEM, *turn(1), *turn(2), *turn(3)], model)
