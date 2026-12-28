import io
import time
from datetime import datetime, timezone

import pytest

import delve.cli.app as app_module
from delve.cli.app import run_cli
from delve.cli.deep_research import PlanReview, deep_research
from delve.core.checkpoint import open_checkpoint
from delve.core.trace import create_tracer
from delve.llm.errors import ModelError
from delve.llm.failover import with_failover
from delve.llm.faults import fail_always, faulty_model, faults
from delve.llm.providers import create_model
from tests.cli.test_research import build_setup
from tests.helpers.fake_model import ScriptedModel, make_reply
from tests.helpers.web_fixture import WebFixture

NOW = datetime(2026, 11, 4, 9, 5, tzinfo=timezone.utc)


@pytest.fixture
def topic_fixture():
    fixture = WebFixture(topics=True).start()
    yield fixture
    fixture.close()


def cli_text(lines, workspace):
    input_stream = io.StringIO("\n".join(lines) + "\n")
    output_stream = io.StringIO()
    session = run_cli(
        input_stream,
        output_stream,
        str(workspace),
        provider="openai",
        search=None,
        now=lambda: NOW,
    )
    return output_stream.getvalue(), session


def test_deep_research_time_budget_degrades_subquestions_and_skips_verify(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    mock_llm.reply(content='{"steps": ["甲问题", "乙问题"]}').reply(
        content="只查到了甲", match="子问题：甲问题"
    ).reply(
        content="乙的结果", match="子问题：乙问题", delay_ms=1500
    ).reply(
        content="# 报告\n\n只查到了甲",
        match="调研结论：",
        delay_ms=450,
    )
    tracer = create_tracer()
    started = time.monotonic()
    result = deep_research(
        "同时查甲和乙",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        now=lambda: NOW,
        subagent_steps=1,
        time_budget_ms=1000,
        reserve_ms=700,
        tracer=tracer,
    )
    elapsed = time.monotonic() - started
    assert elapsed < 1.8
    assert result.status == "completed"
    assert result.verification is None
    assert [item.status for item in result.findings] == ["completed", "error"]
    assert "只查到了甲" in result.findings[0].findings
    assert result.findings[1].findings == "（时间预算用完了，没有查完）"
    assert result.degraded == [
        "子问题 2 超时，没有查完",
        "时间不够，跳过了核查",
    ]
    assert "只查到了甲" in result.report
    report_request = next(
        request
        for request in mock_llm.requests
        if "调研结论：" in request["messages"][1]["content"]
    )
    assert "（时间预算用完了，没有查完）" in report_request["messages"][1]["content"]

    roots = [
        span
        for span in tracer.finished
        if span.name == "invoke_agent deep_research"
    ]
    assert len(roots) == 1
    root = roots[0]
    assert root.attributes["delve.deep_research.degraded_count"] == 2
    assert ("degraded", {"count": 2, "items": "；".join(result.degraded)}) in [
        (event.name, event.attributes) for event in root.events
    ]


def test_deep_research_without_budget_has_no_degradation(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    mock_llm.reply(content='{"steps": ["甲问题"]}').reply(
        content="甲的结论", match="子问题：甲问题"
    ).reply(content="# 报告\n\n甲的结论", match="调研结论：")
    result = deep_research(
        "问题",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        verify_rounds=0,
    )
    assert result.degraded == []
    assert result.status == "completed"


def test_deep_research_checkpoint_resumes_after_report_failure(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    checkpoint_path = tmp_path / "deep-checkpoint.json"
    reviewed = []

    def review(plan):
        reviewed.extend(plan.subquestions)
        return PlanReview(action="approve")

    mock_llm.reply(content='{"steps": ["甲问题", "乙问题"]}').reply(
        content="甲结论", match="子问题：甲问题"
    ).reply(content="乙结论", match="子问题：乙问题").fail(
        status=400, message="报告请求不合法", match="调研结论："
    )
    with pytest.raises(ModelError):
        deep_research(
            "问题",
            model=create_model("openai"),
            tools=setup.tools,
            sources=setup.sources,
            review=review,
            concurrency=1,
            verify_rounds=0,
            checkpoint=open_checkpoint(checkpoint_path),
        )
    assert len(mock_llm.requests) == 4
    saved = open_checkpoint(checkpoint_path)
    assert "plan" in saved.keys()
    assert "subquestions" in saved.keys()
    assert not saved.has("report")

    mock_llm.reply(content="# 报告\n\n汇总甲乙", match="调研结论：")
    result = deep_research(
        "问题",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        review=review,
        concurrency=1,
        verify_rounds=0,
        checkpoint=open_checkpoint(checkpoint_path),
    )
    assert len(mock_llm.requests) == 5
    assert reviewed == ["甲问题", "乙问题"]
    assert [item.findings for item in result.findings] == ["甲结论", "乙结论"]
    assert result.report == "# 报告\n\n汇总甲乙"
    assert "report" in open_checkpoint(checkpoint_path).keys()


def test_deep_research_failover_switches_model_before_plan(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    primary = faulty_model(
        ScriptedModel(name="openai:primary"),
        fail_always(faults.overloaded),
        name="openai:primary",
    )
    backup = ScriptedModel(name="backup").queue(
        make_reply('{"steps": ["甲问题"]}'),
        make_reply("甲结论"),
        make_reply("# 报告\n\n甲结论"),
    )
    switched = []
    model = with_failover(
        [primary, backup],
        on_failover=lambda info: switched.append(info.from_name),
    )
    result = deep_research(
        "问题",
        model=model,
        tools=setup.tools,
        sources=setup.sources,
        verify_rounds=0,
    )
    assert result.report == "# 报告\n\n甲结论"
    assert primary.calls == 1
    assert switched == ["openai:primary"]


def test_cli_deep_time_budget_prints_degraded_and_saves_report(
    workspace, mock_llm, monkeypatch
):
    monkeypatch.setenv("DEEP_TIME_BUDGET_MS", "1000")
    monkeypatch.setenv("DEEP_RESERVE_MS", "700")
    mock_llm.reply(content='{"steps": ["慢问题"]}').reply(
        content="慢结果", match="子问题：慢问题", delay_ms=1500
    ).reply(
        content="# 报告\n\n不完整",
        match="调研结论：",
        delay_ms=450,
    )
    text, _ = cli_text(["/deep 问题", "", "/exit"], workspace)
    assert "（降级：子问题 1 超时，没有查完）" in text
    assert "（降级：时间不够，跳过了核查）" in text
    assert "# 报告" in text
    assert "报告已保存：" in text


def test_cli_switches_to_alt_model_and_prints_notice(
    workspace, mock_llm, monkeypatch
):
    primary = faulty_model(
        ScriptedModel(name="primary"),
        fail_always(faults.quota),
        name="primary",
    )
    backup = ScriptedModel(name="backup").queue(make_reply("备用回答"))
    monkeypatch.setattr(app_module, "create_model", lambda _name: primary)
    monkeypatch.setattr(app_module, "create_alt_model", lambda: backup)
    text, session = cli_text(["你好", "/exit"], workspace)
    assert "模型切换" in text
    assert "primary → backup" in text
    assert "备用回答" in text
    assert session.model.name == "failover(primary, backup)"
    assert primary.calls == 1


def test_cli_idempotency_file_skips_repeated_side_effect(
    workspace, mock_llm, tmp_path, monkeypatch
):
    idempotency_file = tmp_path / "idempotency.json"
    monkeypatch.setenv("IDEMPOTENCY_FILE", str(idempotency_file))
    call = {
        "tool_calls": [
            {
                "name": "write_file",
                "arguments": {"path": "same.txt", "content": "只写一次"},
            }
        ]
    }
    mock_llm.reply(call).reply(content="写好了。").reply(call).reply(
        content="又写好了。"
    )
    text, _ = cli_text(["写一下", "a", "再写一次", "/exit"], workspace)
    tool_messages = [
        message
        for request in mock_llm.requests
        for message in request["messages"]
        if message["role"] == "tool"
    ]
    assert any(
        "已经执行过，没有重复执行" in message.get("content", "")
        for message in tool_messages
    )
    assert idempotency_file.exists()
    assert (workspace / "same.txt").read_text(encoding="utf-8") == "只写一次"
