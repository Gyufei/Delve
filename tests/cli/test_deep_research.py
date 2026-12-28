import io
import json
from datetime import datetime, timezone

import pytest

from delve.cli.app import run_cli
from delve.cli.deep_research import (
    DEEP_PLAN_PROMPT,
    MAX_SUBQUESTIONS,
    REPORT_PROMPT,
    PlanReview,
    ResearchPlan,
    apply_review,
    deep_research,
    format_findings_for_report,
    parse_plan,
    save_report,
)
from delve.core.prompts import SUBAGENT_PROMPT
from delve.core.usage import empty_usage
from delve.llm.providers import create_model
from delve.tools.subagent import SubagentResult, SubagentTask
from tests.cli.test_research import build_setup
from tests.helpers.web_fixture import WebFixture


@pytest.fixture
def topic_fixture():
    fixture = WebFixture(topics=True).start()
    yield fixture
    fixture.close()


def finding(question: str, findings: str, status: str = "completed") -> SubagentResult:
    return SubagentResult(
        task=SubagentTask(question=question),
        status=status,
        findings=findings,
        usage=empty_usage(),
        steps=1,
        tool_calls=0,
    )


def supported(quote: str, match: str | None = None) -> dict:
    script = {
        "content": json.dumps(
            {"verdict": "supported", "quote": quote, "reason": "原文写了"},
            ensure_ascii=False,
        )
    }
    if match is not None:
        script["match"] = match
    return script


def test_parse_plan_accepts_steps_and_falls_back():
    plan = parse_plan("问题", '{"steps": ["查性能", "查迁移"]}')
    assert plan == ResearchPlan(
        question="问题", subquestions=["查性能", "查迁移"], fallback=False
    )
    assert parse_plan("问题", "我会先查性能") == ResearchPlan(
        question="问题", subquestions=["问题"], fallback=True
    )
    assert parse_plan("问题", '{"steps": []}').fallback is True
    many = json.dumps(
        {"steps": [f"子问题 {index}" for index in range(8)]},
        ensure_ascii=False,
    )
    assert len(parse_plan("问题", many).subquestions) == MAX_SUBQUESTIONS


def test_apply_review_supports_approve_edit_and_cancel():
    plan = ResearchPlan(
        question="问题", subquestions=["甲", "乙"], fallback=False
    )
    assert apply_review(plan, PlanReview(action="approve")) == ["甲", "乙"]
    assert apply_review(
        plan, PlanReview(action="edit", subquestions=[" 丙 ", "", "丁"])
    ) == ["丙", "丁"]
    assert (
        apply_review(
            plan, PlanReview(action="edit", subquestions=["  "])
        )
        is None
    )
    assert apply_review(plan, PlanReview(action="cancel")) is None


def test_format_findings_for_report_notes_incomplete_subagents():
    text = format_findings_for_report(
        [
            finding("查性能", "延迟 18 毫秒 [1]。"),
            finding("查价格", "", "max_steps"),
        ]
    )
    assert text == (
        "## 子问题 1：查性能\n延迟 18 毫秒 [1]。\n\n"
        "## 子问题 2：查价格（这个子问题没有查完：max_steps）\n"
        "（没有结论）"
    )


def test_deep_research_full_flow(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    base = topic_fixture.base
    report = "\n".join(
        [
            "# 潮汐协议 3.0 升级评估",
            "",
            "## 结论",
            "3.0 的平均延迟是 18 毫秒 [1]，迁移时要把配置项改名为 handshake.attempts [3]。",
            "",
            "## 分析",
            "### 性能",
            "平均延迟是 18 毫秒 [1]。",
            "### 迁移",
            "配置项 handshake.retries 改名为 handshake.attempts [3]。",
            "",
            "## 没有查到的",
            "无",
        ]
    )
    mock_llm.reply(
        content=(
            '{"steps": ["潮汐协议 3.0 的性能比 2.x 提升了多少", '
            '"从潮汐协议 2.x 迁移到 3.0 要改什么配置"]}'
        ),
        usage={"prompt_tokens": 100, "completion_tokens": 20},
    ).reply(
        tool_calls=[
            {"name": "web_search", "arguments": {"query": "潮汐协议 3.0 性能"}}
        ],
        match="子问题：潮汐协议 3.0 的性能",
    ).reply(
        content="3.0 的平均延迟是 18 毫秒 [1]。",
        match="子问题：潮汐协议 3.0 的性能",
    ).reply(
        tool_calls=[
            {"name": "web_search", "arguments": {"query": "潮汐 迁移"}}
        ],
        match="子问题：从潮汐协议 2.x 迁移",
        delay_ms=80,
    ).reply(
        tool_calls=[
            {
                "name": "fetch_page",
                "arguments": {"url": f"{base}/migration.html"},
            }
        ],
        match="子问题：从潮汐协议 2.x 迁移",
    ).reply(
        content="配置项 handshake.retries 改名为 handshake.attempts [3]。",
        match="子问题：从潮汐协议 2.x 迁移",
    ).reply(
        content=report,
        usage={"prompt_tokens": 2000, "completion_tokens": 200},
    ).reply(
        supported(
            "3.0 的平均延迟是 18 毫秒",
            match="要核查的句子：3.0 的平均延迟",
        )
    ).reply(
        supported(
            "3.0 的平均延迟是 18 毫秒",
            match="要核查的句子：平均延迟",
        )
    ).reply(
        supported(
            "配置项 handshake.retries 改名为 handshake.attempts",
            match="要核查的句子：配置项",
        )
    )

    events: list[str] = []
    reviewed: list[str] = []

    def review(plan: ResearchPlan) -> PlanReview:
        reviewed.extend(plan.subquestions)
        return PlanReview(action="approve")

    result = deep_research(
        "潮汐协议 3.0 值得升级吗？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        now=lambda: datetime(2026, 11, 4, tzinfo=timezone.utc),
        review=review,
        on_event=lambda event: events.append(event.type),
    )

    assert mock_llm.requests[0]["messages"][0]["content"] == DEEP_PLAN_PROMPT
    assert reviewed == [
        "潮汐协议 3.0 的性能比 2.x 提升了多少",
        "从潮汐协议 2.x 迁移到 3.0 要改什么配置",
    ]
    sub_requests = [
        request
        for request in mock_llm.requests
        if request["messages"][0]["content"] == SUBAGENT_PROMPT
    ]
    assert len(sub_requests) == 5
    assert (
        "背景：这是研究「潮汐协议 3.0 值得升级吗？」的一部分"
        in sub_requests[0]["messages"][1]["content"]
    )
    report_request = next(
        request
        for request in mock_llm.requests
        if request["messages"][0]["content"] == REPORT_PROMPT
    )
    report_input = report_request["messages"][1]["content"]
    assert "今天是 2026-11-04" in report_input
    assert report_input.index("## 子问题 1") < report_input.index(
        "研究的问题：潮汐协议 3.0 值得升级吗？"
    )
    assert "配置项 handshake.retries 改名为 handshake.attempts [3]。" in report_input

    assert result.status == "completed"
    assert result.verification is not None
    assert result.verification.stopped == "verified"
    assert result.citations.problems == []
    assert (
        "来源：\n"
        f"[1] 潮汐协议 3.0 性能测试报告 {base}/benchmark.html\n"
        f"[3] 从潮汐协议 2.x 迁移到 3.0 {base}/migration.html"
        in result.text
    )
    assert events == [
        "plan",
        "investigate",
        "subagent",
        "subagent",
        "report",
        "verify",
    ]
    assert result.usage.plan.input_tokens == 100
    assert result.usage.report.input_tokens == 2000
    assert result.usage.subagents.input_tokens > 0
    assert result.usage.verify.input_tokens > 0
    used = result.usage
    assert used.total.input_tokens == (
        used.plan.input_tokens
        + used.subagents.input_tokens
        + used.report.input_tokens
        + used.verify.input_tokens
    )


def test_deep_research_uses_edited_plan_and_skips_verify(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    mock_llm.reply(content='{"steps": ["查性能", "查迁移"]}').reply(
        content="专业版每月 499 元。"
    ).reply(content="# 报告\n\n## 结论\n没有查到可靠的来源。")
    result = deep_research(
        "潮汐云托管多少钱？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        review=lambda _plan: PlanReview(
            action="edit", subquestions=["只查专业版的价格"]
        ),
        verify_rounds=0,
    )
    assert result.subquestions == ["只查专业版的价格"]
    assert mock_llm.requests[1]["messages"][1]["content"] == (
        "子问题：只查专业版的价格\n\n"
        "背景：这是研究「潮汐云托管多少钱？」的一部分"
    )
    assert result.verification is None
    assert len(mock_llm.requests) == 3


def test_deep_research_revises_report_when_numbers_are_unsupported(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    mock_llm.reply(content='{"steps": ["潮汐协议 3.0 的延迟"]}').reply(
        tool_calls=[
            {"name": "web_search", "arguments": {"query": "潮汐协议 3.0 性能"}}
        ]
    ).reply(content="平均延迟是 18 毫秒 [1]。").reply(
        content="## 结论\n延迟只有 15 毫秒 [1]。"
    ).reply(content="## 结论\n延迟是 18 毫秒 [1]。").reply(
        supported(
            "3.0 的平均延迟是 18 毫秒",
            match="要核查的句子：延迟是 18",
        )
    )
    result = deep_research(
        "潮汐协议 3.0 的延迟是多少？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
    )
    assert result.verification is not None
    assert result.verification.rounds == 1
    assert result.verification.stopped == "verified"
    assert result.report == "## 结论\n延迟是 18 毫秒 [1]。"
    assert result.text.startswith(
        "## 结论\n延迟是 18 毫秒 [1]。\n\n来源："
    )


def test_deep_research_cancel_stops_after_plan(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    mock_llm.reply(content='{"steps": ["查性能"]}').reply(
        content="不该用到这一轮"
    )
    events: list[str] = []
    result = deep_research(
        "问题",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        review=lambda _plan: PlanReview(action="cancel"),
        on_event=lambda event: events.append(event.type),
    )
    assert result.status == "cancelled"
    assert result.findings == []
    assert result.report == ""
    assert result.text == ""
    assert result.citations.ok is True
    assert result.citations.cited == []
    assert len(mock_llm.requests) == 1
    assert result.usage.total.input_tokens == result.usage.plan.input_tokens
    assert events == ["plan"]


def test_deep_research_continues_when_one_subagent_fails(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    mock_llm.reply(content='{"steps": ["查甲", "查乙"]}').fail(
        status=400, message="参数不对"
    ).reply(content="乙的结论。").reply(content="# 报告")
    result = deep_research(
        "问题",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        concurrency=1,
        verify_rounds=0,
    )
    assert [item.status for item in result.findings] == [
        "error",
        "completed",
    ]
    assert "（这个子问题没有查完：error）" in mock_llm.requests[-1]["messages"][1]["content"]


def test_save_report_uses_timestamp_and_safe_slug(workspace):
    path = save_report(
        workspace,
        "对比 a/b 两种方案: 哪个好？",
        "# 报告",
        datetime(2026, 11, 4, 21, 7),
    )
    assert path == (
        workspace / "reports" / "20261104-2107-对比-a-b-两种方案-哪个好？.md"
    )
    assert path.read_text(encoding="utf-8") == "# 报告\n"


def test_cli_deep_shows_plan_and_saves_report(workspace, mock_llm):
    mock_llm.reply(content='{"steps": ["潮汐云托管专业版的价格"]}').reply(
        content="专业版每月 499 元。"
    ).reply(content="# 潮汐云托管\n\n## 结论\n专业版每月 499 元。")
    input_stream = io.StringIO(
        "\n".join(["/deep 潮汐云托管多少钱？", "", "/exit"]) + "\n"
    )
    output_stream = io.StringIO()
    run_cli(
        input_stream,
        output_stream,
        str(workspace),
        provider="openai",
        search=None,
        now=lambda: datetime(2026, 11, 4, 9, 5, tzinfo=timezone.utc),
    )
    text = output_stream.getvalue()
    assert "计划：\n1. 潮汐云托管专业版的价格" in text
    assert "↳ 子问题 1：查完了" in text
    assert "# 潮汐云托管" in text
    reports = workspace / "reports"
    files = sorted(item.name for item in reports.iterdir())
    assert files == ["20261104-0905-潮汐云托管多少钱？.md"]
    saved = reports / files[0]
    assert "专业版每月 499 元" in saved.read_text(encoding="utf-8")
    assert f"报告已保存：{saved}" in text


def test_cli_deep_requires_question(workspace, mock_llm):
    input_stream = io.StringIO("/deep\n/exit\n")
    output_stream = io.StringIO()
    run_cli(
        input_stream,
        output_stream,
        str(workspace),
        provider="openai",
        search=None,
        now=lambda: datetime(2026, 11, 4, 9, 5, tzinfo=timezone.utc),
    )
    assert "用法：/deep <问题>" in output_stream.getvalue()
    assert mock_llm.requests == []
