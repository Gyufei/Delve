import time

from pydantic import BaseModel, ConfigDict, Field

from delve.core.agent import Agent, resume_agent
from delve.core.permissions import DEFAULT_POLICY, PermissionPolicy
from delve.core.session import CompactConfig, Session
from delve.core.tool import ToolContext, define_tool, run_tool_call, run_tool_calls
from delve.core.trace import create_tracer
from delve.core.types import ToolCall, ToolCallFunction
from delve.core.usage import Usage
from delve.llm.trace import trace_model
from delve.tools.calculator import calculator
from tests.helpers.fake_model import ScriptedModel, make_reply, make_tool_call


class NoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="要保存的内容")


write_note = define_tool(
    name="write_note",
    description="保存一条笔记",
    schema=NoteInput,
    execute=lambda input, context: f"已保存：{input.text}",
    requires_approval=True,
)


def broken_fn(input, context):
    raise RuntimeError("数据库连接失败")


broken = define_tool(
    name="broken",
    description="总会出错的工具",
    schema=type("Empty", (BaseModel,), {}),
    execute=broken_fn,
)


class SlowInput(BaseModel):
    millis: int
    label: str


slow = define_tool(
    name="slow",
    description="等一会儿再返回",
    schema=SlowInput,
    execute=lambda input, context: (
        time.sleep(input.millis / 1000),
        input.label,
    )[1],
)


def span_by_name(tracer, name):
    matches = [span for span in tracer.finished if span.name == name]
    assert len(matches) == 1, [span.name for span in tracer.finished]
    return matches[0]


def spans_named(tracer, name):
    return [span for span in tracer.finished if span.name == name]


def test_tool_span_records_permission_and_approval():
    tracer = create_tracer()
    asked = []

    def confirm(request):
        asked.append(request)
        return True

    result = run_tool_call(
        [write_note],
        make_tool_call("write_note", {"text": "你好"}, "call_note"),
        ToolContext(confirm=confirm, tracer=tracer),
    )
    assert result.outcome == "ok"
    assert len(asked) == 1
    span = span_by_name(tracer, "execute_tool write_note")
    assert span.status.code == "ok"
    assert span.attributes["gen_ai.operation.name"] == "execute_tool"
    assert span.attributes["gen_ai.tool.name"] == "write_note"
    assert span.attributes["gen_ai.tool.type"] == "function"
    assert span.attributes["gen_ai.tool.call.id"] == "call_note"
    assert span.attributes["delve.tool.found"] is True
    assert span.attributes["delve.tool.risk"] == "write"
    assert span.attributes["delve.tool.outcome"] == "ok"
    assert span.attributes["delve.tool.result_chars"] == len(result.content)
    assert "delve.tool.code" not in span.attributes
    assert [(event.name, event.attributes) for event in span.events] == [
        ("permission", {"decision": "ask", "risk": "write"}),
        ("approval", {"approved": True, "risk": "write"}),
    ]


def test_tool_span_records_denial_as_blocked_not_error():
    tracer = create_tracer()
    policy = PermissionPolicy(read="allow", write="deny", irreversible="deny")
    result = run_tool_call(
        [write_note],
        make_tool_call("write_note", {"text": "你好"}),
        ToolContext(policy=policy, tracer=tracer),
    )
    assert result.outcome == "blocked"
    assert result.code == "permission_denied"
    span = span_by_name(tracer, "execute_tool write_note")
    assert span.status.code == "unset"
    assert span.attributes["delve.tool.outcome"] == "blocked"
    assert span.attributes["delve.tool.code"] == "permission_denied"
    assert span.attributes["delve.tool.risk"] == "write"
    assert [event.name for event in span.events] == ["permission"]
    assert span.events[0].attributes["decision"] == "deny"


def test_tool_span_records_pausable_interrupt_and_validation_errors():
    tracer = create_tracer()
    paused = run_tool_call(
        [write_note],
        make_tool_call("write_note", {"text": "你好"}),
        ToolContext(pausable=True, tracer=tracer),
    )
    assert paused.interrupt is not None
    span = span_by_name(tracer, "execute_tool write_note")
    assert span.attributes["delve.tool.interrupt"] == "approval"
    assert [event.name for event in span.events] == ["permission", "interrupt"]
    assert span.events[1].attributes == {"kind": "approval", "risk": "write"}

    tracer = create_tracer()
    invalid = run_tool_call(
        [write_note],
        ToolCall(
            id="bad",
            function=ToolCallFunction(name="write_note", arguments='{"text": '),
        ),
        ToolContext(tracer=tracer),
    )
    assert invalid.code == "invalid_arguments"
    span = span_by_name(tracer, "execute_tool write_note")
    assert span.status.code == "error"
    assert span.attributes["delve.tool.code"] == "invalid_arguments"
    assert span.attributes["delve.tool.outcome"] == "error"
    assert [
        (event.name, event.attributes)
        for event in span.events
        if event.name == "invalid_arguments"
    ] == [("invalid_arguments", {"stage": "json"})]
    assert span.events[-1].name == "exception"
    assert span.events[-1].attributes["exception.type"] == "invalid_arguments"

    tracer = create_tracer()
    missing = run_tool_call(
        [write_note],
        make_tool_call("missing_tool", {}),
        ToolContext(tracer=tracer),
    )
    assert missing.code == "tool_not_found"
    span = span_by_name(tracer, "execute_tool missing_tool")
    assert span.attributes["delve.tool.found"] is False
    assert span.status.code == "error"
    assert span.attributes["delve.tool.code"] == "tool_not_found"


def test_tool_span_records_execution_error():
    tracer = create_tracer()
    result = run_tool_call(
        [broken],
        make_tool_call("broken", {}),
        ToolContext(tracer=tracer),
    )
    assert result.outcome == "error"
    span = span_by_name(tracer, "execute_tool broken")
    assert span.status.code == "error"
    assert span.attributes["delve.tool.outcome"] == "error"
    assert span.attributes["delve.tool.code"] == "execution_error"
    assert "数据库连接失败" in span.status.message


def test_parallel_tool_spans_share_parent_context():
    tracer = create_tracer()
    with tracer.span("invoke_agent test", {"gen_ai.agent.name": "test"}) as active:
        root_id = active.span.span_id
        results = run_tool_calls(
            [slow, calculator],
            [
                make_tool_call("slow", {"millis": 20, "label": "甲"}, "call_slow"),
                make_tool_call("calculator", {"expression": "6 * 7"}, "call_calc"),
            ],
            ToolContext(tracer=tracer),
        )
    assert [result.content for result in results] == ["甲", "42"]
    root = span_by_name(tracer, "invoke_agent test")
    for name in ("execute_tool slow", "execute_tool calculator"):
        span = span_by_name(tracer, name)
        assert span.parent_span_id == root_id
        assert span.trace_id == root.trace_id
        assert span.status.code == "ok"


def test_agent_direct_run_creates_agent_span_with_model_and_tool_children():
    tracer = create_tracer()
    model = ScriptedModel(name="openai:mock-model").queue(
        make_reply(
            tool_calls=[
                make_tool_call("calculator", {"expression": "2 + 3"}, "call_calc")
            ],
            usage=Usage(input_tokens=10, output_tokens=1, cached_tokens=2),
        ),
        make_reply("5", usage=Usage(input_tokens=20, output_tokens=2)),
    )
    agent = Agent(
        trace_model(model, tracer),
        [calculator],
        tracer=tracer,
    )
    result = agent.run("2 + 3 是多少？")
    assert result.outcome == "ok"

    root = span_by_name(tracer, "invoke_agent agent")
    assert root.parent_span_id is None
    assert root.trace_id == result.trace_id
    assert root.status.code == "ok"
    assert root.attributes == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "agent",
        "delve.agent.max_steps": 10,
        "delve.agent.pausable": False,
        "delve.agent.outcome": "ok",
        "delve.agent.steps": 2,
        "delve.agent.finish_reason": "stop",
        "gen_ai.usage.input_tokens": 30,
        "gen_ai.usage.output_tokens": 3,
        "delve.usage.cached_tokens": 2,
        "delve.usage.reasoning_tokens": 0,
    }

    chats = spans_named(tracer, "chat mock-model")
    assert len(chats) == 2
    for span in chats:
        assert span.parent_span_id == root.span_id
        assert span.trace_id == root.trace_id
        assert span.kind == "client"
        assert span.status.code == "ok"
        assert span.attributes["gen_ai.provider.name"] == "openai"
        assert span.attributes["gen_ai.request.model"] == "mock-model"

    tool_span = span_by_name(tracer, "execute_tool calculator")
    assert tool_span.parent_span_id == root.span_id
    assert tool_span.trace_id == root.trace_id
    assert tool_span.attributes["gen_ai.tool.call.id"] == "call_calc"
    assert tool_span.attributes["delve.tool.risk"] == "read"
    assert tool_span.status.code == "ok"


def test_agent_span_marks_guardrail_error_and_keeps_code():
    tracer = create_tracer()
    model = ScriptedModel(name="openai:mock-model").queue(make_reply("   "))
    result = Agent(trace_model(model, tracer), [], tracer=tracer).run("你好")
    assert result.outcome == "error"
    assert result.code == "empty_answer"
    root = span_by_name(tracer, "invoke_agent agent")
    assert root.status.code == "error"
    assert root.status.message == "empty_answer"
    assert root.attributes["delve.agent.outcome"] == "error"
    assert root.attributes["delve.agent.code"] == "empty_answer"
    assert root.trace_id == result.trace_id


def test_agent_pause_and_resume_spans(workspace):
    tracer = create_tracer()
    model = ScriptedModel(name="openai:mock-model").queue(
        make_reply(
            tool_calls=[
                make_tool_call("calculator", {"expression": "6 * 7"}),
                make_tool_call(
                    "write_file",
                    {"path": "notes.md", "content": "潮汐笔记"},
                    "call_write",
                ),
            ],
            usage=Usage(input_tokens=12, output_tokens=3),
        ),
        make_reply("算好并记下来了。", usage=Usage(input_tokens=15, output_tokens=4)),
    )
    from delve.tools.files import create_file_tools

    tools = [calculator, *create_file_tools(str(workspace))]

    def make_agent():
        return Agent(
            trace_model(model, tracer),
            tools,
            policy=DEFAULT_POLICY,
            pausable=True,
            tracer=tracer,
        )

    first = make_agent().run("算一下再记下来")
    assert first.outcome == "paused"
    assert first.paused is not None
    first_root = span_by_name(tracer, "invoke_agent agent")
    assert first_root.attributes["delve.agent.outcome"] == "paused"
    assert first_root.status.code == "unset"
    assert [(event.name, event.attributes) for event in first_root.events] == [
        ("paused", {"steps": 1})
    ]
    assert first_root.trace_id == first.trace_id
    interrupted = span_by_name(tracer, "execute_tool write_file")
    assert interrupted.parent_span_id == first_root.span_id
    assert interrupted.attributes["delve.tool.interrupt"] == "approval"
    assert [event.name for event in interrupted.events] == [
        "permission",
        "interrupt",
    ]

    before_resume = len(tracer.finished)
    call_id = first.paused.calls[1].call.id
    resumed = resume_agent(
        first.paused,
        {call_id: {"approved": True}},
        make_agent(),
    )
    assert resumed.outcome == "ok"
    assert (workspace / "notes.md").read_text(encoding="utf-8") == "潮汐笔记"

    new_spans = tracer.finished[before_resume:]
    roots = [span for span in new_spans if span.name == "invoke_agent agent"]
    assert len(roots) == 1
    second_root = roots[0]
    assert second_root.status.code == "ok"
    assert second_root.attributes["delve.agent.outcome"] == "ok"
    assert second_root.trace_id == resumed.trace_id
    assert second_root.trace_id != first.trace_id
    assert [(event.name, event.attributes) for event in second_root.events] == [
        ("resumed", {"calls": 2, "steps": 1})
    ]
    approved_spans = [
        span for span in new_spans if span.name == "execute_tool write_file"
    ]
    assert len(approved_spans) == 1
    approved = approved_spans[0]
    assert approved.parent_span_id == second_root.span_id
    assert approved.attributes["delve.tool.risk"] == "write"
    assert approved.status.code == "ok"
    assert [
        (event.name, event.attributes) for event in approved.events
    ] == [("approval", {"approved": True, "risk": "write"})]
    chat_spans = [
        span for span in new_spans if span.name == "chat mock-model"
    ]
    assert len(chat_spans) == 1
    assert chat_spans[0].parent_span_id == second_root.span_id


def test_session_turn_span_and_model_child():
    tracer = create_tracer()
    model = ScriptedModel(name="openai:mock-model").queue(
        make_reply("你好！", usage=Usage(input_tokens=30, output_tokens=4))
    )
    session = Session(
        trace_model(model, tracer),
        [calculator],
        tracer=tracer,
    )
    result = session.send("嗨")
    assert result.answer == "你好！"
    root = span_by_name(tracer, "invoke_agent chat")
    assert root.parent_span_id is None
    assert root.trace_id == result.trace_id
    assert root.status.code == "ok"
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.agent.name"] == "chat"
    assert root.attributes["delve.session.turn"] == 1
    assert root.attributes["delve.history.messages"] == 3
    assert root.attributes["delve.agent.outcome"] == "ok"
    assert root.attributes["delve.agent.steps"] == 1
    assert root.attributes["delve.agent.finish_reason"] == "stop"
    assert root.attributes["gen_ai.usage.input_tokens"] == 30
    assert root.attributes["gen_ai.usage.output_tokens"] == 4

    chat = span_by_name(tracer, "chat mock-model")
    assert chat.parent_span_id == root.span_id
    assert chat.trace_id == root.trace_id
    assert chat.kind == "client"


def test_session_compact_span_records_summary_and_skipped():
    tracer = create_tracer()
    model = ScriptedModel(name="openai:mock-model").queue(
        make_reply("答" * 800),
        make_reply("答" * 800),
        make_reply("## 摘要\n记得蓝鲸-7", usage=Usage(input_tokens=50, output_tokens=5)),
        make_reply("蓝鲸-7"),
    )
    session = Session(
        trace_model(model, tracer),
        [],
        compact=CompactConfig(threshold_tokens=500, keep_recent_turns=1),
        tracer=tracer,
    )
    session.send("记住蓝鲸-7")
    session.send("随便聊聊")
    result = session.send("代号是什么？")
    assert result.answer == "蓝鲸-7"

    compacts = spans_named(tracer, "session.compact")
    assert len(compacts) == 3
    assert [
        span.attributes.get("delve.compact.skipped", False) for span in compacts
    ] == [True, True, False]
    first_skipped, second_skipped, summarized = compacts
    for skipped in (first_skipped, second_skipped):
        assert skipped.attributes["delve.compact.skipped"] is True
        assert skipped.attributes["delve.compact.force"] is False
        assert skipped.status.code == "ok"

    assert summarized.attributes["delve.compact.kind"] == "summary"
    assert summarized.attributes["delve.compact.before_tokens"] > 500
    assert summarized.attributes["delve.compact.after_tokens"] > 0
    assert summarized.attributes["delve.compact.keep_recent_turns"] == 1
    assert summarized.attributes["delve.compact.compacted_turns"] > 0
    assert summarized.status.code == "ok"
    assert [event.name for event in summarized.events] == ["compacted"]

    turn_roots = spans_named(tracer, "invoke_agent chat")
    assert len(turn_roots) == 3
    assert all(root.parent_span_id is None for root in turn_roots)
    assert first_skipped.parent_span_id == turn_roots[0].span_id
    assert second_skipped.parent_span_id == turn_roots[1].span_id
    assert summarized.parent_span_id == turn_roots[2].span_id
    summary_chats = [
        span
        for span in spans_named(tracer, "chat mock-model")
        if span.parent_span_id == summarized.span_id
    ]
    assert len(summary_chats) == 1
    assert summary_chats[0].attributes["gen_ai.usage.input_tokens"] == 50
