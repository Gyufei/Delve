import pytest

from delve.core.agent import Agent, call_key, describe_status
from delve.core.tool import define_tool, run_tool_call, ToolContext
from delve.core.types import ChatRequest, ToolCall, ToolCallFunction
from delve.core.usage import Usage
from tests.helpers.fake_model import ScriptedModel, make_reply, make_tool_call


def make_tools(workspace):
    from delve.tools import create_tools

    return create_tools(workspace)


def calc(expression: str, call_id: str | None = None):
    return make_tool_call("calculator", {"expression": expression}, call_id)


def unanswered(messages):
    ids = [call.id for message in messages for call in getattr(message, "tool_calls", [])]
    answered = {message.tool_call_id for message in messages if hasattr(message, "tool_call_id")}
    return [call_id for call_id in ids if call_id not in answered]


def test_agent_direct_answer_and_request_includes_tools(workspace):
    model = ScriptedModel().queue(make_reply("你好！"))
    usage_calls: list[Usage] = []
    agent = Agent(model, make_tools(workspace), on_usage=usage_calls.append)
    result = agent.run("你好")
    assert result.outcome == "ok"
    assert result.code is None
    assert result.answer == "你好！"
    assert result.finish_reason == "stop"
    assert result.steps == 1
    assert [message.role for message in result.messages] == ["system", "user", "assistant"]
    request = model.requests[0]
    assert [tool["function"]["name"] for tool in request.tools] == [
        "calculator",
        "read_file",
        "write_file",
        "http_request",
    ]
    assert any(message.role == "system" for message in request.messages)


def test_agent_executes_tool_and_returns_result(workspace):
    model = ScriptedModel().queue(make_reply(tool_calls=[calc("6 * 7")]), make_reply("答案是 42。"))
    result = Agent(model, make_tools(workspace)).run("6 乘 7 是多少？")
    assert result.outcome == "ok"
    assert result.answer == "答案是 42。"
    assert result.steps == 2
    assert [message.role for message in result.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert result.messages[3].content == "42"
    assert model.requests[1].messages[-1].content == "42"


def test_agent_executes_multiple_tool_calls_in_order(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("1 + 1", "call_a"), calc("2 + 2", "call_b")]),
        make_reply("2 和 4。"),
    )
    result = Agent(model, make_tools(workspace)).run("算 1+1 和 2+2")
    assert result.outcome == "ok"
    assert [message.content for message in result.messages if message.role == "tool"] == ["2", "4"]


def test_agent_usage_callback_accumulates(workspace):
    usages = [Usage(input_tokens=10, output_tokens=2), Usage(input_tokens=20, output_tokens=3)]
    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("1 + 1")], usage=usages[0]),
        make_reply("2", usage=usages[1]),
    )
    seen: list[Usage] = []
    result = Agent(model, make_tools(workspace), on_usage=seen.append).run("算")
    assert seen == usages
    assert result.usage == Usage(input_tokens=30, output_tokens=5)


def test_agent_finishes_tool_calls_even_when_finish_reason_is_stop(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("6 * 7")], finish_reason="stop"),
        make_reply("答案是 42。"),
    )
    result = Agent(model, make_tools(workspace)).run("6 乘 7")
    assert result.outcome == "ok"
    assert result.messages[-2].content == "42"


def test_agent_max_steps_guardrail(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("1 + 1")]),
        make_reply(tool_calls=[calc("2 + 2")]),
        make_reply(tool_calls=[calc("3 + 3")]),
    )
    result = Agent(model, make_tools(workspace), max_steps=3).run("一直算")
    assert result.outcome == "blocked"
    assert result.code == "max_steps"
    assert result.steps == 3
    assert len(model.requests) == 3
    assert unanswered(result.messages) == []
    assert "调用了 3 次模型" in describe_status(result)


def test_agent_repeated_calls_normalizes_arguments(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("1 + 1")]),
        make_reply(tool_calls=[make_tool_call("calculator", '{ "expression" : "1 + 1" }', "call_2")]),
        make_reply(tool_calls=[calc("1 + 1", "call_3")]),
        make_reply("用不到"),
    )
    executed: list = []
    result = Agent(
        model,
        make_tools(workspace),
        max_repeats=2,
        on_tool_call=lambda call, tool_result: executed.append(call),
    ).run("算 1 + 1")
    assert len(executed) == 2
    assert result.outcome == "blocked"
    assert result.code == "repeated_calls"
    assert len(model.requests) == 3
    assert call_key(make_tool_call("calculator", '{ "expression" : "1 + 1" }')) == call_key(calc("1 + 1"))
    assert unanswered(result.messages) == []


def test_agent_different_arguments_not_repeated(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("1 + 1")]),
        make_reply(tool_calls=[calc("1 + 2")]),
        make_reply(tool_calls=[calc("1 + 3")]),
        make_reply("算完了"),
    )
    result = Agent(model, make_tools(workspace), max_repeats=1).run("算三次")
    assert result.outcome == "ok"


def test_agent_truncated_and_tool_call_not_executed(workspace):
    model = ScriptedModel().queue(make_reply("长城始建于春秋战国时期，秦朝把", finish_reason="length"))
    result = Agent(model, make_tools(workspace)).run("详细介绍长城")
    assert result.outcome == "error"
    assert result.code == "truncated"
    assert result.answer.startswith("长城始建于")
    assert result.finish_reason == "length"

    model = ScriptedModel().queue(
        make_reply(
            tool_calls=[make_tool_call("write_file", {"path": "notes/plan.md", "content": "第一步：调研"}, "call_cut")],
            finish_reason="length",
        ),
        make_reply("用不到"),
    )
    result = Agent(model, make_tools(workspace), confirm=lambda request: True).run("写个计划")
    assert not (workspace / "notes" / "plan.md").exists()
    assert result.code == "truncated"
    assert len(model.requests) == 1
    assert unanswered(result.messages) == []


def test_agent_content_filter_and_unexpected_finish_and_empty_answer(workspace):
    for reason in ("content_filter", "sensitive"):
        model = ScriptedModel().queue(make_reply("", finish_reason=reason))
        result = Agent(model, make_tools(workspace)).run("...")
        assert result.outcome == "blocked"
        assert result.code == "content_filter"

    for reason in ("network_error", "insufficient_system_resource"):
        model = ScriptedModel().queue(make_reply("半截", finish_reason=reason))
        result = Agent(model, make_tools(workspace)).run("你好")
        assert result.outcome == "error"
        assert result.code == "unexpected_finish"
        assert result.finish_reason == reason

    model = ScriptedModel().queue(make_reply("   "))
    result = Agent(model, make_tools(workspace)).run("你好")
    assert result.outcome == "error"
    assert result.code == "empty_answer"

    model = ScriptedModel().queue(make_reply("你好！", finish_reason="tool_calls"))
    result = Agent(model, make_tools(workspace)).run("你好")
    assert result.outcome == "ok"


def test_agent_tool_error_loop_and_reset(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[make_tool_call("read_file", {"path": "todo.md"})]),
        make_reply("没有找到 todo.md。"),
    )
    result = Agent(model, make_tools(workspace)).run("读一下 todo.md")
    assert result.outcome == "ok"
    assert "不存在" in model.requests[1].messages[-1].content

    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("1 / 0")]),
        make_reply(tool_calls=[calc("2 / 0")]),
        make_reply(tool_calls=[calc("3 / 0")]),
    )
    result = Agent(model, make_tools(workspace), max_tool_errors=3).run("算一下")
    assert result.outcome == "blocked"
    assert result.code == "tool_error_limit"
    assert len(model.requests) == 3

    model = ScriptedModel().queue(
        make_reply(tool_calls=[calc("1 / 0")]),
        make_reply(tool_calls=[calc("2 / 0")]),
        make_reply(tool_calls=[calc("2 / 1")]),
        make_reply(tool_calls=[calc("3 / 0")]),
        make_reply("有几个算式除以了 0。"),
    )
    result = Agent(model, make_tools(workspace), max_tool_errors=3).run("算一下")
    assert result.outcome == "ok"


def test_agent_history_continues_without_new_system_message(workspace):
    model = ScriptedModel().queue(make_reply("第一轮"), make_reply("第二轮"))
    agent = Agent(model, make_tools(workspace))
    first = agent.run("你好")
    second = Agent(model, make_tools(workspace), history=first.messages).run("继续说")
    roles = [message.role for message in second.messages]
    assert roles.count("system") == 1
    assert second.messages[0].role == "system"
    assert second.messages[-2].content == "继续说"


def test_describe_status_all_codes(workspace):
    model = ScriptedModel().queue(make_reply("", finish_reason="length"))
    result = Agent(model, make_tools(workspace)).run("x")
    assert "长度上限" in describe_status(result)
