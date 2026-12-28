import pytest

from delve.core.agent import Agent, PausedRun, resume_agent
from delve.core.permissions import DEFAULT_POLICY
from delve.core.tool import ToolContext, run_tool_call
from delve.tools.ask_user import ask_user
from delve.tools.calculator import calculator
from delve.tools.files import create_file_tools
from tests.helpers.fake_model import ScriptedModel, make_reply, make_tool_call


def setup(workspace, model: ScriptedModel, grants: set[str] | None = None) -> Agent:
    tools = [
        calculator,
        *create_file_tools(str(workspace)),
        ask_user,
    ]
    return Agent(
        model,
        tools,
        policy=DEFAULT_POLICY,
        grants=grants,
        pausable=True,
    )


def write_notes(path: str = "notes.md", content: str = "潮汐协议 3.0 的笔记"):
    return make_tool_call(
        "write_file", {"path": path, "content": content}
    )


def test_ask_user_uses_ask_callback_or_interrupt_or_fallback():
    call = make_tool_call(
        "ask_user",
        {"question": "哪个版本？", "options": ["2.x", "3.0"]},
    )
    asked = run_tool_call(
        [ask_user],
        call,
        ToolContext(ask=lambda question, options: f"{question} {'/'.join(options or [])} → 3.0"),
    )
    assert asked.content == "用户回答：哪个版本？ 2.x/3.0 → 3.0"

    empty = run_tool_call([ask_user], call, ToolContext(ask=lambda q, o: ""))
    assert "按你最合理的理解接着做" in empty.content

    paused = run_tool_call([ask_user], call, ToolContext(pausable=True))
    assert paused.interrupt is not None
    assert paused.interrupt.kind == "input"
    assert paused.interrupt.question == "哪个版本？"
    assert paused.interrupt.options == ["2.x", "3.0"]

    fallback = run_tool_call([ask_user], call)
    assert fallback.outcome == "error"
    assert "按你最合理的理解接着做" in fallback.content


def test_agent_pauses_on_approval_and_keeps_completed_results(workspace):
    model = ScriptedModel().queue(
        make_reply(
            tool_calls=[
                make_tool_call("calculator", {"expression": "6*7"}),
                write_notes(),
            ]
        ),
        make_reply(content="不该用到这一轮"),
    )
    result = setup(workspace, model).run("算一下，再记下来")
    assert result.outcome == "paused"
    assert len(model.requests) == 1
    paused = result.paused
    assert paused is not None
    assert paused.messages[-1].role == "assistant"
    assert [
        (
            item.call.function.name,
            item.result.content if item.result is not None else None,
            item.interrupt.kind if item.interrupt is not None else None,
        )
        for item in paused.calls
    ] == [
        ("calculator", "42", None),
        ("write_file", None, "approval"),
    ]
    approval = paused.calls[1].interrupt
    assert approval.tool == "write_file"
    assert approval.risk == "write"
    assert approval.input["path"] == "notes.md"
    assert paused.steps == 1
    assert paused.tool_errors == 0
    assert not (workspace / "notes.md").exists()


def test_agent_without_pausable_treats_missing_approval_as_refusal(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[write_notes()]),
        make_reply(content="好的，不写了。"),
    )
    seen = []
    tools = [calculator, *create_file_tools(str(workspace)), ask_user]
    result = Agent(
        model,
        tools,
        policy=DEFAULT_POLICY,
        on_tool_call=lambda call, tool_result: seen.append(tool_result),
    ).run("记下来")
    assert result.outcome == "ok"
    assert result.answer == "好的，不写了。"
    assert seen[0].outcome == "blocked"
    assert "用户没有同意" in seen[0].content
    assert not (workspace / "notes.md").exists()


def test_resume_approved_executes_in_order_and_serializes_paused_run(workspace):
    model = ScriptedModel().queue(
        make_reply(
            tool_calls=[
                make_tool_call("calculator", {"expression": "6*7"}),
                write_notes(),
            ]
        ),
        make_reply(content="算好了，也记下来了。"),
    )
    first = setup(workspace, model).run("算一下，再记下来")
    assert first.paused is not None
    restored = PausedRun.model_validate_json(first.paused.model_dump_json())
    call_id = restored.calls[1].call.id
    result = resume_agent(
        restored,
        {call_id: {"approved": True}},
        setup(workspace, model),
    )
    assert result.outcome == "ok"
    assert result.answer == "算好了，也记下来了。"
    assert result.steps == 2
    assert (workspace / "notes.md").read_text(encoding="utf-8") == "潮汐协议 3.0 的笔记"
    tail = model.requests[1].messages[-2:]
    assert [message.content for message in tail][0] == "42"
    assert "notes.md" in tail[1].content


def test_resume_denied_returns_blocked_error_to_model(workspace):
    model = ScriptedModel().queue(
        make_reply(tool_calls=[write_notes()]),
        make_reply(content="那就不写了。"),
    )
    first = setup(workspace, model).run("记下来")
    assert first.paused is not None
    call_id = first.paused.calls[0].call.id
    result = resume_agent(
        first.paused,
        {call_id: {"approved": False}},
        setup(workspace, model),
    )
    assert result.outcome == "ok"
    assert "用户没有同意" in model.requests[1].messages[-1].content
    assert not (workspace / "notes.md").exists()


def test_resume_always_grants_tool_for_rest_of_session(workspace):
    grants: set[str] = set()
    model = ScriptedModel().queue(
        make_reply(tool_calls=[write_notes()]),
        make_reply(tool_calls=[write_notes("b.md", "第二个")]),
        make_reply(content="都写好了。"),
    )
    first = setup(workspace, model, grants).run("记下来")
    assert first.paused is not None
    call_id = first.paused.calls[0].call.id
    result = resume_agent(
        first.paused,
        {call_id: {"approved": True, "always": True}},
        setup(workspace, model, grants),
    )
    assert grants == {"write_file"}
    assert result.outcome == "ok"
    assert (workspace / "b.md").read_text(encoding="utf-8") == "第二个"


def test_resume_ask_user_answer_becomes_tool_result(workspace):
    model = ScriptedModel().queue(
        make_reply(
            tool_calls=[
                make_tool_call(
                    "ask_user",
                    {
                        "question": "你说的是哪个协议？",
                        "options": ["潮汐协议", "浪花协议"],
                    },
                )
            ]
        ),
        make_reply(content="好的，查潮汐协议。"),
    )
    first = setup(workspace, model).run("查一下那个协议")
    assert first.outcome == "paused"
    assert first.paused is not None
    interrupt = first.paused.calls[0].interrupt
    assert interrupt.kind == "input"
    assert interrupt.question == "你说的是哪个协议？"
    assert interrupt.options == ["潮汐协议", "浪花协议"]
    resume_agent(
        first.paused,
        {first.paused.calls[0].call.id: {"answer": "潮汐协议"}},
        setup(workspace, model),
    )
    last = model.requests[1].messages[-1]
    assert last.role == "tool"
    assert last.content == "用户回答：潮汐协议"


def test_resume_validates_missing_and_mismatched_resolutions(workspace):
    model = ScriptedModel().queue(make_reply(tool_calls=[write_notes()]))
    first = setup(workspace, model).run("记下来")
    assert first.paused is not None
    call_id = first.paused.calls[0].call.id
    with pytest.raises(ValueError, match=f"还有 1 个工具调用在等答复：{call_id}"):
        resume_agent(first.paused, {}, setup(workspace, model))
    with pytest.raises(ValueError, match=r"答复要写成 \{ approved \}"):
        resume_agent(
            first.paused,
            {call_id: {"answer": "好"}},
            setup(workspace, model),
        )

    ask_model = ScriptedModel().queue(
        make_reply(tool_calls=[make_tool_call("ask_user", {"question": "哪个？"})])
    )
    asked = setup(workspace, ask_model).run("查一下")
    assert asked.paused is not None
    ask_id = asked.paused.calls[0].call.id
    with pytest.raises(ValueError, match=r"答复要写成 \{ answer \}"):
        resume_agent(
            asked.paused,
            {ask_id: {"approved": True}},
            setup(workspace, ask_model),
        )
