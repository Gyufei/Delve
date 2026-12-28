import json
from datetime import datetime, timezone

import pytest

from delve.cli.deep_research import PlanReview, deep_research
from delve.core.trace import create_tracer
from delve.llm.providers import create_model
from tests.cli.test_research import build_setup
from tests.helpers.web_fixture import WebFixture


@pytest.fixture
def topic_fixture():
    fixture = WebFixture(topics=True).start()
    yield fixture
    fixture.close()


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


def spans_named(tracer, name):
    return [span for span in tracer.finished if span.name == name]


def single_span(tracer, name):
    matches = spans_named(tracer, name)
    assert len(matches) == 1, [span.name for span in tracer.finished]
    return matches[0]


def chat_spans(tracer):
    return [
        span for span in tracer.finished if span.name.startswith("chat ")
    ]


def test_deep_research_trace_covers_stages_subagents_and_verify(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    base = topic_fixture.base
    report = "\n".join(
        [
            "# 潮汐协议 3.0 升级评估",
            "",
            "## 结论",
            "3.0 的平均延迟是 18 毫秒 [1]。"
            "配置项 handshake.retries 改名为 handshake.attempts [3]。",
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
        delay_ms=40,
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
            "配置项 handshake.retries 改名为 handshake.attempts",
            match="要核查的句子：配置项",
        )
    )

    tracer = create_tracer()
    result = deep_research(
        "潮汐协议 3.0 值得升级吗？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        now=lambda: datetime(2026, 11, 4, tzinfo=timezone.utc),
        review=lambda _plan: PlanReview(action="approve"),
        concurrency=2,
        tracer=tracer,
    )
    assert result.status == "completed"
    assert result.verification is not None
    assert result.verification.stopped == "verified"
    assert result.citations.problems == []

    root = single_span(tracer, "invoke_agent deep_research")
    assert root.parent_span_id is None
    assert root.status.code == "ok"
    assert root.trace_id == result.trace_id
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.agent.name"] == "deep_research"
    assert root.attributes["delve.deep_research.question_chars"] == len(
        "潮汐协议 3.0 值得升级吗？"
    )
    assert root.attributes["delve.deep_research.concurrency"] == 2
    assert root.attributes["delve.deep_research.subagent_steps"] == 8
    assert root.attributes["delve.deep_research.verify_rounds"] == 1
    assert root.attributes["delve.deep_research.status"] == "completed"
    assert root.attributes["delve.deep_research.fallback_plan"] is False
    assert root.attributes["delve.deep_research.subquestion_count"] == 2
    assert root.attributes["delve.deep_research.finding_count"] == 2
    assert root.attributes["delve.deep_research.report_chars"] == len(
        result.report
    )
    assert root.attributes["delve.deep_research.citations_ok"] is True
    assert root.attributes["delve.deep_research.problem_count"] == 0
    assert root.attributes["delve.research.verification_stopped"] == "verified"
    assert root.attributes["delve.research.verification_rounds"] == 0
    assert root.attributes["gen_ai.usage.input_tokens"] == (
        result.usage.total.input_tokens
    )
    assert root.attributes["gen_ai.usage.output_tokens"] == (
        result.usage.total.output_tokens
    )
    assert [(event.name, event.attributes) for event in root.events] == [
        ("finished", {"status": "completed", "subquestions": 2})
    ]

    plan = single_span(tracer, "deep_research.plan")
    assert plan.parent_span_id == root.span_id
    assert plan.trace_id == root.trace_id
    assert plan.status.code == "ok"
    assert plan.attributes["delve.deep_research.question_chars"] == len(
        "潮汐协议 3.0 值得升级吗？"
    )
    assert plan.attributes["delve.plan.fallback"] is False
    assert plan.attributes["delve.plan.subquestion_count"] == 2
    assert plan.attributes["delve.plan.usage.input_tokens"] == 100
    assert plan.attributes["delve.plan.usage.output_tokens"] == 20

    review = single_span(tracer, "deep_research.review")
    assert review.parent_span_id == root.span_id
    assert review.trace_id == root.trace_id
    assert review.status.code == "ok"
    assert review.attributes["delve.review.plan_subquestions"] == 2
    assert review.attributes["delve.review.fallback"] is False
    assert review.attributes["delve.review.action"] == "approve"
    assert review.attributes["delve.review.subquestion_count"] == 2
    assert [(event.name, event.attributes) for event in review.events] == [
        ("reviewed", {"action": "approve"})
    ]

    investigate = single_span(tracer, "deep_research.investigate")
    assert investigate.parent_span_id == root.span_id
    assert investigate.trace_id == root.trace_id
    assert investigate.status.code == "ok"
    assert investigate.attributes["delve.investigate.subquestion_count"] == 2
    assert investigate.attributes["delve.investigate.concurrency"] == 2
    assert investigate.attributes["delve.investigate.completed"] == 2
    assert investigate.attributes["delve.investigate.failed"] == 0
    assert investigate.attributes["gen_ai.usage.input_tokens"] == (
        result.usage.subagents.input_tokens
    )
    assert investigate.attributes["gen_ai.usage.output_tokens"] == (
        result.usage.subagents.output_tokens
    )

    subagents = spans_named(tracer, "invoke_agent subagent")
    assert len(subagents) == 2
    for subagent in subagents:
        assert subagent.parent_span_id == investigate.span_id
        assert subagent.trace_id == root.trace_id
        assert subagent.status.code == "ok"
        assert subagent.attributes["gen_ai.agent.name"] == "subagent"
        assert subagent.attributes["delve.subagent.status"] == "completed"
        assert subagent.attributes["delve.subagent.context_chars"] > 0
    assert sorted(
        subagent.attributes["delve.subagent.index"] for subagent in subagents
    ) == [1, 2]
    assert sorted(
        subagent.attributes["delve.deep_research.subquestion_index"]
        for subagent in subagents
    ) == [1, 2]
    assert {subagent.attributes["research.subquestion"] for subagent in subagents} == {
        "潮汐协议 3.0 的性能比 2.x 提升了多少",
        "从潮汐协议 2.x 迁移到 3.0 要改什么配置",
    }
    assert {subagent.trace_id for subagent in subagents} == {
        item.trace_id for item in result.findings
    }

    subagent_ids = {subagent.span_id for subagent in subagents}
    web_search_spans = spans_named(tracer, "execute_tool web_search")
    fetch_spans = spans_named(tracer, "execute_tool fetch_page")
    assert len(web_search_spans) == 2
    assert len(fetch_spans) == 1
    for tool_span in [*web_search_spans, *fetch_spans]:
        assert tool_span.parent_span_id in subagent_ids
        assert tool_span.trace_id == root.trace_id
        assert tool_span.status.code == "ok"

    report_span = single_span(tracer, "deep_research.report")
    assert report_span.parent_span_id == root.span_id
    assert report_span.trace_id == root.trace_id
    assert report_span.status.code == "ok"
    assert report_span.attributes["delve.report.finding_count"] == 2
    assert report_span.attributes["delve.report.findings_chars"] > 0
    assert report_span.attributes["delve.report.report_chars"] == len(
        result.report
    )
    assert report_span.attributes["gen_ai.usage.input_tokens"] == 2000
    assert report_span.attributes["gen_ai.usage.output_tokens"] == 200

    verify = single_span(tracer, "deep_research.verify")
    assert verify.parent_span_id == root.span_id
    assert verify.trace_id == root.trace_id
    assert verify.status.code == "ok"
    assert verify.attributes["delve.verify.max_rounds"] == 1
    assert verify.attributes["delve.verify.stopped"] == "verified"
    assert verify.attributes["delve.verify.round_count"] == 1
    assert verify.attributes["delve.verify.problem_count"] == 0
    assert [(event.name, event.attributes) for event in verify.events] == [
        (
            "verify_round",
            {"round": 1, "problems": 0, "ok": True},
        )
    ]
    report_checks = single_span(tracer, "verify_citations")
    assert report_checks.parent_span_id == verify.span_id
    assert report_checks.attributes["delve.verify.claim_count"] == 2
    assert report_checks.attributes["delve.verify.ok"] is True
    claims = [
        span
        for span in tracer.finished
        if span.name.startswith("verify_claim ")
    ]
    assert len(claims) == 2
    for claim in claims:
        assert claim.parent_span_id == report_checks.span_id
        assert claim.trace_id == root.trace_id
        assert claim.attributes["delve.verify.verdict"] == "supported"
        assert claim.attributes["delve.verify.method"] == "judge"
        assert claim.status.code == "ok"

    citations = single_span(tracer, "deep_research.citations")
    assert citations.parent_span_id == root.span_id
    assert citations.trace_id == root.trace_id
    assert citations.status.code == "ok"
    assert citations.attributes["delve.report.report_chars"] == len(
        result.report
    )
    assert citations.attributes["delve.citations.ok"] is True
    assert citations.attributes["delve.citations.cited"] == 2
    assert citations.attributes["delve.citations.problems"] == 0

    chats = chat_spans(tracer)
    assert len(chats) == 9
    for span in chats:
        assert span.trace_id == root.trace_id
        assert span.kind == "client"
        assert span.status.code == "ok"
        assert span.attributes["gen_ai.provider.name"] == "openai"
        assert span.attributes["gen_ai.request.model"] == "mock-model"
    assert len([span for span in chats if span.parent_span_id == report_span.span_id]) == 1
    assert len([span for span in chats if span.parent_span_id == plan.span_id]) == 1
    assert len([span for span in chats if span.parent_span_id in subagent_ids]) == 5
    assert len([span for span in chats if span.parent_span_id in {claim.span_id for claim in claims}]) == 2


def test_deep_research_trace_marks_cancelled_plan_review(
    tmp_path, mock_llm, topic_fixture, docs_dir
):
    setup = build_setup(tmp_path, topic_fixture, docs_dir)
    mock_llm.reply(content='{"steps": ["查性能"]}')
    tracer = create_tracer()
    result = deep_research(
        "问题",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        review=lambda _plan: PlanReview(action="cancel"),
        tracer=tracer,
    )
    assert result.status == "cancelled"
    root = single_span(tracer, "invoke_agent deep_research")
    assert root.trace_id == result.trace_id
    assert root.status.code == "ok"
    assert root.attributes["delve.deep_research.status"] == "cancelled"
    assert root.attributes["delve.deep_research.subquestion_count"] == 0
    assert root.attributes["delve.deep_research.finding_count"] == 0
    assert root.attributes["delve.deep_research.report_chars"] == 0
    assert "delve.research.verification_stopped" not in root.attributes
    assert [(event.name, event.attributes) for event in root.events] == [
        ("finished", {"status": "cancelled", "subquestions": 0})
    ]
    names = [span.name for span in tracer.finished]
    assert names[0].startswith("chat ")
    assert names[1:] == [
        "deep_research.plan",
        "deep_research.review",
        "invoke_agent deep_research",
    ]
    review = single_span(tracer, "deep_research.review")
    assert review.parent_span_id == root.span_id
    assert review.attributes["delve.review.action"] == "cancel"
    assert review.attributes["delve.review.subquestion_count"] == 0
    assert [(event.name, event.attributes) for event in review.events] == [
        ("reviewed", {"action": "cancel"})
    ]
    assert len(chat_spans(tracer)) == 1
