import json

from delve.cli.research import research
from delve.core.trace import create_tracer
from delve.llm.providers import create_model
from tests.cli.test_research import NOW, build_setup


def supported(quote: str) -> str:
    return json.dumps(
        {"verdict": "supported", "quote": quote, "reason": "原文写了"},
        ensure_ascii=False,
    )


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


def test_research_trace_covers_model_tool_verify_and_citations(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    mock_llm.reply(
        tool_calls=[
            {
                "name": "web_search",
                "arguments": {"query": "潮汐协议 3.0 性能"},
            }
        ]
    ).reply(content="3.0 的平均延迟是 15 毫秒 [1]。").reply(
        content="3.0 的平均延迟是 18 毫秒 [1]。"
    ).reply(content=supported("3.0 的平均延迟是 18 毫秒"))
    tracer = create_tracer()
    result = research(
        "3.0 快了多少？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
        verify={},
        tracer=tracer,
    )
    root = single_span(tracer, "invoke_agent research")
    assert root.parent_span_id is None
    assert root.trace_id == result.trace_id
    assert root.trace_id == result.result.trace_id
    assert root.status.code == "ok"
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.agent.name"] == "research"
    assert root.attributes["delve.research.max_steps"] == 15
    assert root.attributes["delve.research.question_chars"] == len(
        "3.0 快了多少？"
    )
    assert root.attributes["delve.research.verify"] is True
    assert root.attributes["delve.research.subagents"] is False
    assert root.attributes["delve.research.researched"] is True
    assert root.attributes["delve.research.citations_ok"] is True
    assert root.attributes["delve.research.problem_count"] == 0
    assert root.attributes["delve.research.subagent_count"] == 0
    assert root.attributes["delve.agent.outcome"] == "ok"
    assert root.attributes["delve.agent.steps"] == 2
    assert root.attributes["delve.research.verification_stopped"] == "verified"
    assert root.attributes["delve.research.verification_rounds"] == 1
    assert root.attributes["gen_ai.usage.input_tokens"] == (
        result.usage.total.input_tokens
    )
    assert root.attributes["gen_ai.usage.output_tokens"] == (
        result.usage.total.output_tokens
    )

    tool = single_span(tracer, "execute_tool web_search")
    assert tool.parent_span_id == root.span_id
    assert tool.trace_id == root.trace_id
    assert tool.attributes["gen_ai.tool.name"] == "web_search"
    assert tool.status.code == "ok"

    chats = chat_spans(tracer)
    assert len(chats) == 4
    for span in chats:
        assert span.trace_id == root.trace_id
        assert span.kind == "client"
        assert span.status.code == "ok"
        assert span.attributes["gen_ai.provider.name"] == "openai"
        assert span.attributes["gen_ai.request.model"] == "mock-model"
    main_chats = [span for span in chats if span.parent_span_id == root.span_id]
    assert len(main_chats) == 2

    verify = single_span(tracer, "research.verify")
    assert verify.parent_span_id == root.span_id
    assert verify.trace_id == root.trace_id
    assert verify.attributes["delve.verify.max_rounds"] == 2
    assert verify.attributes["delve.verify.rounds"] == 1
    assert verify.attributes["delve.verify.stopped"] == "verified"
    assert verify.attributes["delve.verify.round_count"] == 2
    assert verify.attributes["delve.verify.problem_count"] == 0
    assert [
        (event.name, event.attributes["round"], event.attributes["problems"])
        for event in verify.events
    ] == [("verify_round", 1, 1), ("verify_round", 2, 0)]

    reports = spans_named(tracer, "verify_citations")
    assert len(reports) == 2
    for report_span in reports:
        assert report_span.parent_span_id == verify.span_id
        assert report_span.trace_id == root.trace_id
        assert report_span.status.code == "ok"
        assert report_span.attributes["delve.verify.claim_count"] == 1
    assert reports[0].attributes["delve.verify.ok"] is False
    assert reports[0].attributes["delve.verify.problem_count"] == 1
    assert reports[1].attributes["delve.verify.ok"] is True
    assert reports[1].attributes["delve.verify.problem_count"] == 0

    claims = spans_named(tracer, "verify_claim 1")
    assert len(claims) == 2
    first_claim = next(
        span for span in claims if span.parent_span_id == reports[0].span_id
    )
    second_claim = next(
        span for span in claims if span.parent_span_id == reports[1].span_id
    )
    assert first_claim.attributes["delve.verify.verdict"] == "unsupported"
    assert first_claim.attributes["delve.verify.method"] == "numbers"
    assert [event.name for event in first_claim.events] == ["unsupported"]
    assert second_claim.attributes["delve.verify.verdict"] == "supported"
    assert second_claim.attributes["delve.verify.method"] == "judge"
    assert second_claim.attributes["delve.verify.has_quote"] is True

    revise = single_span(tracer, "revise_answer")
    assert revise.parent_span_id == verify.span_id
    assert revise.attributes["delve.verify.round"] == 1
    assert revise.status.code == "ok"
    revise_chats = [
        span for span in chats if span.parent_span_id == revise.span_id
    ]
    assert len(revise_chats) == 1
    judge_chats = [
        span for span in chats if span.parent_span_id == second_claim.span_id
    ]
    assert len(judge_chats) == 1

    citations = single_span(tracer, "research.citations")
    assert citations.parent_span_id == root.span_id
    assert citations.trace_id == root.trace_id
    assert citations.attributes["delve.research.researched"] is True
    assert citations.attributes["delve.citations.ok"] is True
    assert citations.attributes["delve.citations.cited"] == 1
    assert citations.attributes["delve.citations.problems"] == 0
    assert citations.status.code == "ok"


def test_research_subagent_spans_are_nested_under_delegate_tool(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    mock_llm.reply(
        tool_calls=[
            {
                "name": "delegate_research",
                "arguments": {"tasks": [{"question": "甲问题"}]},
            }
        ]
    ).reply(content="甲结论。").reply(content="汇总。")
    tracer = create_tracer()
    result = research(
        "子问题测试",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
        subagents={},
        tracer=tracer,
    )
    assert len(result.subagents) == 1
    root = single_span(tracer, "invoke_agent research")
    assert root.trace_id == result.trace_id
    assert root.attributes["delve.research.subagents"] is True
    assert root.attributes["delve.research.subagent_count"] == 1
    assert root.status.code == "ok"

    delegate = single_span(tracer, "execute_tool delegate_research")
    assert delegate.parent_span_id == root.span_id
    assert delegate.trace_id == root.trace_id
    assert delegate.status.code == "ok"

    subagent = single_span(tracer, "invoke_agent subagent")
    assert subagent.parent_span_id == delegate.span_id
    assert subagent.trace_id == root.trace_id
    assert subagent.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert subagent.attributes["gen_ai.agent.name"] == "subagent"
    assert subagent.attributes["research.subquestion"] == "甲问题"
    assert subagent.attributes["delve.subagent.context_chars"] == 0
    assert subagent.attributes["delve.subagent.index"] == 1
    assert subagent.attributes["delve.subagent.batch_size"] == 1
    assert subagent.attributes["delve.subagent.status"] == "completed"
    assert subagent.attributes["delve.agent.steps"] == 1
    assert subagent.attributes["delve.subagent.tool_calls"] == 0
    assert subagent.attributes["delve.subagent.findings_chars"] == len("甲结论。")
    assert subagent.status.code == "ok"
    assert subagent.trace_id == result.subagents[0].trace_id

    chats = chat_spans(tracer)
    assert len(chats) == 3
    sub_chats = [
        span for span in chats if span.parent_span_id == subagent.span_id
    ]
    assert len(sub_chats) == 1
    assert sub_chats[0].trace_id == root.trace_id
    root_chats = [span for span in chats if span.parent_span_id == root.span_id]
    assert len(root_chats) == 2
