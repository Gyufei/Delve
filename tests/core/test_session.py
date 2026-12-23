from datetime import datetime

from delve.core.compact import SUMMARY_PROMPT
from delve.core.context import ContextBudget
from delve.core.prompts import RESEARCH_PROMPT, date_section
from delve.core.session import CompactConfig, Session, TurnOptions
from delve.core.types import UserMessage
from delve.core.usage import Usage
from delve.llm.providers import create_model
from delve.tools import create_tools
from tests.helpers.mock_llm import MockLLM


def new_session(workspace, **kwargs):
    return Session(create_model("openai"), create_tools(workspace), **kwargs)


def test_session_multi_turn_usage_and_error_keeps_history(workspace, mock_llm: MockLLM):
    mock_llm.reply(content="记住了。", usage={"prompt_tokens": 100, "completion_tokens": 5})
    mock_llm.reply(content="是 42。", usage={"prompt_tokens": 130, "completion_tokens": 4})
    session = new_session(workspace)
    session.send("记住数字 42")
    result = session.send("数字是多少？")
    assert result.answer == "是 42。"
    assert session.turns == 2
    assert [message.role for message in session.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert session.usage.input_tokens == 230
    assert session.usage.output_tokens == 9

    mock_llm.reset()
    mock_llm.reply(content="你好！").fail(status=400, message="请求有问题")
    session = new_session(workspace)
    session.send("你好")
    try:
        session.send("这一轮会出错")
        raise AssertionError("应该抛出错误")
    except Exception as error:
        assert "请求有问题" in str(error)
    assert len(session.messages) == 3
    assert session.turns == 1


def test_session_clear_preserves_usage_and_switch_model(workspace, mock_llm: MockLLM):
    mock_llm.reply(content="一", usage={"prompt_tokens": 10, "completion_tokens": 1})
    mock_llm.reply(content="二")
    session = new_session(workspace)
    session.send("第一个话题")
    session.clear()
    assert session.messages == []
    session.send("第二个话题")
    assert [message["role"] for message in mock_llm.requests[1]["messages"]] == ["system", "user"]
    assert session.usage.input_tokens >= 10

    mock_llm.reset()
    mock_llm.reply(tool_calls=[{"name": "calculator", "arguments": {"expression": "6 * 7"}}])
    mock_llm.reply(content="是 42。")
    mock_llm.reply(content="刚才算出来的是 42。")
    session = new_session(workspace)
    session.send("6 乘 7 是多少？")
    session.model = create_model("anthropic")
    result = session.send("刚才的结果是多少？")
    assert result.answer == "刚才算出来的是 42。"
    assert len(mock_llm.anthropic_requests) == 1
    sent = mock_llm.anthropic_requests[0]
    assert sent["system"]
    assert [message["role"] for message in sent["messages"]] == ["user", "assistant", "user", "assistant", "user"]


def test_session_budget_prefix_and_dropping(workspace, mock_llm: MockLLM):
    mock_llm.reply(content="一").reply(content="二").reply(content="三")
    session = Session(
        create_model("openai"),
        create_tools(workspace),
        system_prompt=RESEARCH_PROMPT,
        budget=ContextBudget(context_window=64_000),
    )
    session.send("第一个问题", TurnOptions(dynamic=[date_section(datetime(2026, 11, 2))]))
    session.send("第二个问题", TurnOptions(dynamic=[date_section(datetime(2026, 11, 3))]))
    session.send("第三个问题", TurnOptions(dynamic=[date_section(datetime(2026, 11, 3))]))
    r1, r2, r3 = mock_llm.requests
    assert r1["messages"][0]["content"] == RESEARCH_PROMPT
    assert "<date>\n今天是 2026-11-02" in r1["messages"][1]["content"]
    assert "第一个问题" in r1["messages"][1]["content"]
    assert r2["messages"][: len(r1["messages"])] == r1["messages"]
    assert r3["messages"][: len(r2["messages"])] == r2["messages"]
    assert session.last_context is not None
    assert session.last_context.dropped_turns == 0


def test_session_budget_drops_earliest_turns(workspace, mock_llm: MockLLM):
    mock_llm.reply(content="答" * 400).reply(content="答" * 400).reply(content="好")
    session = Session(
        create_model("openai"),
        create_tools(workspace),
        system_prompt=RESEARCH_PROMPT,
        budget=ContextBudget(context_window=1900, reserve_output=0),
    )
    session.send("问题一", TurnOptions(dynamic=[]))
    session.send("问题二")
    session.send("问题三")
    assert session.last_context.dropped_turns > 0
    assert not any("问题一" in (message.get("content") or "") for message in mock_llm.requests[2]["messages"])
    assert any("问题二" in (message.get("content") or "") for message in mock_llm.requests[2]["messages"])


def test_session_auto_compact_summary_and_failure(workspace, mock_llm: MockLLM):
    mock_llm.reply(content="一").reply(content="二")
    session = new_session(workspace, compact=CompactConfig(threshold_tokens=100_000))
    session.send("你好")
    session.send("再见")
    assert len(mock_llm.requests) == 2

    mock_llm.reset()
    mock_llm.reply(content=f"第一轮的回答。{'长' * 800}")
    mock_llm.reply(content=f"第二轮的回答。{'长' * 800}")
    mock_llm.reply(content="## 用户的目标\n记住项目代号蓝鲸-7", usage={"prompt_tokens": 500, "completion_tokens": 30})
    mock_llm.reply(content="项目代号是蓝鲸-7。")
    session = new_session(
        workspace,
        system_prompt=RESEARCH_PROMPT,
        compact=CompactConfig(threshold_tokens=1500, keep_recent_turns=1),
    )
    compactions = []
    session.send("项目代号是蓝鲸-7，记住它")
    session.send("随便聊聊")
    result = session.send("项目代号是什么？", TurnOptions(on_compact=compactions.append))
    assert [info.kind for info in compactions] == ["summary"]
    assert mock_llm.requests[2]["messages"][0]["content"] == SUMMARY_PROMPT
    assert "蓝鲸-7" in mock_llm.requests[2]["messages"][1]["content"]
    sent = mock_llm.requests[3]["messages"]
    assert [message["role"] for message in sent] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "<summary>" in sent[1]["content"]
    assert sent[3]["content"] == "随便聊聊"
    assert result.answer == "项目代号是蓝鲸-7。"
    assert session.usage.input_tokens >= 500

    mock_llm.reset()
    mock_llm.reply(content="长" * 2000).reply(content="长" * 2000).fail(status=400, message="摘要请求有问题")
    session = new_session(
        workspace,
        system_prompt=RESEARCH_PROMPT,
        compact=CompactConfig(threshold_tokens=1500, keep_recent_turns=1),
    )
    session.send("一")
    session.send("二")
    before = session.messages
    try:
        session.send("三")
        raise AssertionError("应该抛出错误")
    except Exception as error:
        assert "摘要请求有问题" in str(error)
    assert session.messages is before
