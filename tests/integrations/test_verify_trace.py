from delve.core.trace import create_tracer
from delve.core.usage import Usage
from delve.integrations.web import revise_until_supported, verify_citations
from delve.llm.trace import trace_model
from tests.helpers.fake_model import ScriptedModel, make_reply
from tests.integrations.test_verify import registry, supported


def single_span(tracer, name):
    matches = [span for span in tracer.finished if span.name == name]
    assert len(matches) == 1, [span.name for span in tracer.finished]
    return matches[0]


def spans_named(tracer, name):
    return [span for span in tracer.finished if span.name == name]


def test_verify_citations_traces_claims_and_judge_calls():
    tracer = create_tracer()
    model = trace_model(
        ScriptedModel(name="openai:mock").queue(
            make_reply(
                supported("3.0 是 18 毫秒"),
                usage=Usage(input_tokens=11, output_tokens=2),
            )
        ),
        tracer,
    )
    answer = "3.0 的延迟是 18 毫秒 [2]。默认端口是 9999 [1]。"
    report = verify_citations(
        answer,
        registry(),
        model=model,
        concurrency=1,
        tracer=tracer,
    )
    assert report.ok is False
    assert len(report.problems) == 1

    outer = single_span(tracer, "verify_citations")
    assert outer.parent_span_id is None
    assert outer.status.code == "ok"
    assert outer.attributes == {
        "delve.verify.claim_count": 2,
        "delve.verify.concurrency": 1,
        "delve.verify.answer_chars": len(answer),
        "gen_ai.operation.name": "verify_citations",
        "delve.verify.problem_count": 1,
        "delve.verify.ok": False,
        "gen_ai.usage.input_tokens": 11,
        "gen_ai.usage.output_tokens": 2,
    }

    claim1 = single_span(tracer, "verify_claim 1")
    claim2 = single_span(tracer, "verify_claim 2")
    for claim, index, cited in (
        (claim1, 1, "2"),
        (claim2, 2, "1"),
    ):
        assert claim.parent_span_id == outer.span_id
        assert claim.trace_id == outer.trace_id
        assert claim.attributes["delve.verify.claim_index"] == index
        assert claim.attributes["delve.verify.cited_ids"] == cited
        assert claim.status.code == "ok"
    assert claim1.attributes["delve.verify.verdict"] == "supported"
    assert claim1.attributes["delve.verify.method"] == "judge"
    assert claim1.attributes["delve.verify.has_quote"] is True
    assert claim1.events == []
    assert claim2.attributes["delve.verify.verdict"] == "unsupported"
    assert claim2.attributes["delve.verify.method"] == "numbers"
    assert claim2.attributes["delve.verify.has_quote"] is False
    assert len(claim2.events) == 1
    assert claim2.events[0].name == "unsupported"
    assert claim2.events[0].attributes["method"] == "numbers"
    assert "9999" in claim2.events[0].attributes["reason"]

    chats = spans_named(tracer, "chat mock")
    assert len(chats) == 1
    assert chats[0].parent_span_id == claim1.span_id
    assert chats[0].trace_id == outer.trace_id
    assert chats[0].status.code == "ok"


def test_revise_until_supported_traces_rounds_revision_and_judge():
    tracer = create_tracer()
    model = trace_model(
        ScriptedModel(name="openai:mock").queue(
            make_reply(
                "3.0 的延迟是 18 毫秒 [2]。",
                usage=Usage(input_tokens=7, output_tokens=3),
            ),
            make_reply(
                supported("3.0 是 18 毫秒"),
                usage=Usage(input_tokens=9, output_tokens=1),
            ),
        ),
        tracer,
    )
    original = "3.0 的延迟是 99 毫秒 [2]。"
    result = revise_until_supported(
        "延迟是多少？",
        original,
        registry(),
        model=model,
        max_rounds=2,
        concurrency=1,
        tracer=tracer,
    )
    assert result.stopped == "verified"
    assert result.rounds == 1
    assert result.answer == "3.0 的延迟是 18 毫秒 [2]。"
    assert result.usage == Usage(input_tokens=16, output_tokens=4)

    outer = single_span(tracer, "research.verify")
    assert outer.parent_span_id is None
    assert outer.status.code == "ok"
    assert outer.attributes["gen_ai.operation.name"] == "revise_until_supported"
    assert outer.attributes["delve.verify.max_rounds"] == 2
    assert outer.attributes["delve.verify.answer_chars"] == len(original)
    assert outer.attributes["delve.verify.rounds"] == 1
    assert outer.attributes["delve.verify.stopped"] == "verified"
    assert outer.attributes["delve.verify.final_answer_chars"] == len(
        result.answer
    )
    assert outer.attributes["delve.verify.round_count"] == 2
    assert outer.attributes["delve.verify.problem_count"] == 0
    assert outer.attributes["gen_ai.usage.input_tokens"] == 16
    assert outer.attributes["gen_ai.usage.output_tokens"] == 4
    assert [
        (
            event.name,
            event.attributes["round"],
            event.attributes["problems"],
            event.attributes["ok"],
        )
        for event in outer.events
    ] == [
        ("verify_round", 1, 1, False),
        ("verify_round", 2, 0, True),
    ]

    reports = spans_named(tracer, "verify_citations")
    assert len(reports) == 2
    for report_span in reports:
        assert report_span.parent_span_id == outer.span_id
        assert report_span.trace_id == outer.trace_id
        assert report_span.status.code == "ok"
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
    assert second_claim.attributes["delve.verify.verdict"] == "supported"
    assert second_claim.attributes["delve.verify.method"] == "judge"

    revise = single_span(tracer, "revise_answer")
    assert revise.parent_span_id == outer.span_id
    assert revise.trace_id == outer.trace_id
    assert revise.status.code == "ok"
    assert revise.attributes["delve.verify.round"] == 1
    assert revise.attributes["delve.verify.prompt_chars"] > 0
    assert revise.attributes["delve.verify.revised_chars"] == len(
        result.answer
    )
    assert revise.attributes["gen_ai.usage.input_tokens"] == 7
    assert revise.attributes["gen_ai.usage.output_tokens"] == 3

    chats = spans_named(tracer, "chat mock")
    assert len(chats) == 2
    revise_chats = [
        span for span in chats if span.parent_span_id == revise.span_id
    ]
    judge_chats = [
        span for span in chats if span.parent_span_id == second_claim.span_id
    ]
    assert len(revise_chats) == 1
    assert len(judge_chats) == 1
    assert all(span.trace_id == outer.trace_id for span in chats)
