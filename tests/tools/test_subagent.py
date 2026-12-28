import time

from pydantic import BaseModel

from delve.core.prompts import SUBAGENT_PROMPT
from delve.core.tool import ToolContext, define_tool, run_tool_call
from delve.core.usage import Usage
from delve.llm.providers import create_model
from delve.tools.subagent import (
    DelegateOptions,
    SubagentOptions,
    SubagentResult,
    SubagentTask,
    create_delegate_tool,
    format_findings,
    run_subagent,
    subagent_prompt,
    subagent_tools,
    subagent_usage,
)
from tests.helpers.fake_model import make_tool_call


class LookupInput(BaseModel):
    q: str


lookup = define_tool(
    name="lookup",
    description="查一查",
    schema=LookupInput,
    execute=lambda input, _context: f"「{input.q}」的资料",
)


def call(arguments: dict):
    return make_tool_call("delegate_research", arguments)


def test_run_subagent_starts_fresh_context(mock_llm):
    mock_llm.reply(
        tool_calls=[{"name": "lookup", "arguments": {"q": "端口"}}]
    ).reply(content="默认端口是 7443 [1]。")
    result = run_subagent(
        SubagentTask(question="潮汐协议 3.0 的默认端口", context="用户在准备升级"),
        SubagentOptions(model=create_model("openai"), tools=[lookup]),
    )
    assert mock_llm.requests[0]["messages"] == [
        {"role": "system", "content": SUBAGENT_PROMPT},
        {
            "role": "user",
            "content": "子问题：潮汐协议 3.0 的默认端口\n\n背景：用户在准备升级",
        },
    ]
    assert result.status == "completed"
    assert result.findings == "默认端口是 7443 [1]。"
    assert result.steps == 2
    assert result.tool_calls == 1
    assert result.usage.input_tokens > 0


def test_run_subagent_truncates_findings(mock_llm):
    mock_llm.reply(content="很长的结论。" * 100)
    result = run_subagent(
        SubagentTask(question="问题"),
        SubagentOptions(
            model=create_model("openai"), tools=[lookup], max_chars=50
        ),
    )
    assert "只保留了前 50 个字符" in result.findings


def test_run_subagent_reports_unfinished_run(mock_llm):
    mock_llm.reply(
        tool_calls=[{"name": "lookup", "arguments": {"q": "a"}}]
    ).reply(tool_calls=[{"name": "lookup", "arguments": {"q": "b"}}])
    result = run_subagent(
        SubagentTask(question="问题"),
        SubagentOptions(
            model=create_model("openai"), tools=[lookup], max_steps=2
        ),
    )
    assert result.status == "max_steps"
    assert result.findings == "（没有查完：调用了 2 次模型还没有完成，已停止）"


def test_run_subagent_catches_model_error(mock_llm):
    mock_llm.fail(status=400, message="参数不对")
    result = run_subagent(
        SubagentTask(question="问题"),
        SubagentOptions(model=create_model("openai"), tools=[lookup]),
    )
    assert result.status == "error"
    assert result.steps == 0
    assert "出错了" in result.findings
    assert result.usage == Usage()


def test_delegate_runs_concurrently_and_keeps_order(mock_llm):
    mock_llm.reply(
        content="B 的结论 [2]。", match="子问题：问题 B", delay_ms=200
    ).reply(
        content="A 的结论 [1]。", match="子问题：问题 A", delay_ms=200
    ).reply(
        content="C 的结论。", match="子问题：问题 C", delay_ms=200
    )
    events = []
    delegate = create_delegate_tool(
        DelegateOptions(
            model=create_model("openai"),
            tools=[lookup],
            on_subagent=events.append,
        )
    )
    start = time.perf_counter()
    result = run_tool_call(
        [delegate.tool],
        call(
            {
                "tasks": [
                    {"question": "问题 A"},
                    {"question": "问题 B"},
                    {"question": "问题 C"},
                ]
            }
        ),
        ToolContext(),
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 0.45
    assert result.content == (
        "## 子问题 1：问题 A\nA 的结论 [1]。\n\n"
        "## 子问题 2：问题 B\nB 的结论 [2]。\n\n"
        "## 子问题 3：问题 C\nC 的结论。\n\n"
        "汇总时保留结论里的 [编号]。哪个子问题没有查到，就在回答里说明"
    )
    assert [item.findings for item in delegate.results] == [
        "A 的结论 [1]。",
        "B 的结论 [2]。",
        "C 的结论。",
    ]
    assert len([event for event in events if event.type == "done"]) == 3


def test_delegate_isolates_failed_subagent(mock_llm):
    mock_llm.fail(
        status=400, message="参数不对", match="子问题：问题 A"
    ).reply(content="B 的结论", match="子问题：问题 B")
    delegate = create_delegate_tool(
        DelegateOptions(model=create_model("openai"), tools=[lookup])
    )
    result = run_tool_call(
        [delegate.tool],
        call({"tasks": [{"question": "问题 A"}, {"question": "问题 B"}]}),
        ToolContext(),
    )
    assert not result.is_error
    assert [item.status for item in delegate.results] == ["error", "completed"]
    assert "出错了" in delegate.results[0].findings
    assert delegate.results[1].findings == "B 的结论"


def test_delegate_enforces_concurrency_and_max_tasks(mock_llm):
    for q in ("1", "2", "3"):
        mock_llm.reply(
            content=f"结论 {q}", match=f"子问题：问题 {q}", delay_ms=40
        )
    delegate = create_delegate_tool(
        DelegateOptions(
            model=create_model("openai"),
            tools=[lookup],
            concurrency=1,
            max_tasks=3,
        )
    )
    start = time.perf_counter()
    result = run_tool_call(
        [delegate.tool],
        call(
            {
                "tasks": [
                    {"question": "问题 1"},
                    {"question": "问题 2"},
                    {"question": "问题 3"},
                ]
            }
        ),
        ToolContext(),
    )
    elapsed = time.perf_counter() - start
    assert not result.is_error
    assert elapsed >= 0.115
    too_many = run_tool_call(
        [delegate.tool],
        call(
            {
                "tasks": [
                    {"question": question} for question in ["a", "b", "c", "d"]
                ]
            }
        ),
        ToolContext(),
    )
    assert too_many.is_error is True


def test_subagent_tools_exclude_side_effects_and_delegate():
    class Empty(BaseModel):
        pass

    names = [
        "web_search",
        "read_doc",
        "recall",
        "write_file",
        "http_request",
        "remember",
        "forget",
        "update_plan",
        "delegate_research",
        "browser_open",
        "browser_click",
        "browser_type",
        "browser_read",
        "ask_user",
    ]
    tools = [
        define_tool(
            name=name,
            description="",
            schema=Empty,
            execute=lambda _input, _context: "",
        )
        for name in names
    ]
    assert [tool.name for tool in subagent_tools(tools)] == [
        "web_search",
        "read_doc",
        "recall",
    ]
    assert format_findings([]) == ""


def test_subagent_prompt_and_usage_sum():
    assert subagent_prompt(SubagentTask(question="问题")) == "子问题：问题"
    assert (
        subagent_prompt(SubagentTask(question="问题", context="背景"))
        == "子问题：问题\n\n背景：背景"
    )
    results = [
        SubagentResult(
            task=SubagentTask(question="a"),
            status="completed",
            findings="甲",
            usage=Usage(input_tokens=10, output_tokens=2),
            steps=1,
            tool_calls=0,
        ),
        SubagentResult(
            task=SubagentTask(question="b"),
            status="error",
            findings="乙",
            usage=Usage(input_tokens=20, output_tokens=3, cached_tokens=5),
            steps=0,
            tool_calls=0,
        ),
    ]
    assert subagent_usage(results) == Usage(
        input_tokens=30,
        cached_tokens=5,
        output_tokens=5,
    )
