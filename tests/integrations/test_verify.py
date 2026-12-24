import json
import threading
import time

from delve.core.tool import ToolContext, run_tool_call
from delve.core.usage import Usage
from delve.integrations.search import create_tavily_search
from delve.integrations.web import (
    JUDGE_PROMPT,
    REVISE_PROMPT,
    Claim,
    ClaimCheck,
    ParsedVerdict,
    VerificationReport,
    contains_number,
    create_source_registry,
    describe_problems,
    extract_claims,
    format_verification,
    judge_claim,
    missing_numbers,
    numbers_in,
    parse_verdict,
    revise_until_supported,
    verify_citations,
)
from delve.llm.openai import create_openai_model, openai_config_from_env
from delve.llm.providers import create_model
from delve.tools.web import create_web_tools
from tests.helpers.fake_model import make_tool_call
from tests.helpers.web_fixture import API_KEY

RELEASE = (
    "潮汐协议 3.0 于 2026 年 3 月 14 日发布，"
    "最大的变化是把握手从 3 次减少到 1 次。默认端口改为 7443。"
)
BENCH = (
    "建立连接的平均延迟：3.0 是 18 毫秒，2.x 是 42 毫秒。"
    "单机吞吐量：3.0 是 2.x 的 1.8 倍。"
)


def registry():
    sources = create_source_registry()
    sources.add("https://tide.example/release", "发布说明", RELEASE)
    sources.add("https://tide.example/bench", "性能测试", BENCH)
    sources.add("https://tide.example/empty", "只有标题")
    return sources


def supported(quote: str) -> str:
    return json.dumps(
        {"verdict": "supported", "quote": quote, "reason": "原文写了"},
        ensure_ascii=False,
    )


def test_source_registry_stores_content_without_repeats():
    sources = create_source_registry()
    sources.add("https://a.example/x", "A", "摘要")
    sources.add("https://a.example/x#part", "", "正文第一段")
    sources.add("https://a.example/x", "A", "正文第一段")
    assert sources.get(1).content == "摘要\n\n正文第一段"
    assert sources.add("https://b.example", "B").content is None


def test_source_registry_add_is_thread_safe():
    sources = create_source_registry()
    barrier = threading.Barrier(8)

    def add(index: int) -> None:
        barrier.wait()
        for _ in range(40):
            sources.add(
                "https://same.example/page", "同一页", f"正文 {index}"
            )

    threads = [
        threading.Thread(target=add, args=(index,)) for index in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [source.id for source in sources.list()] == [1]
    assert "正文 0" in (sources.get(1).content or "")


def test_web_tools_store_search_and_page_content(web_fixture):
    sources = create_source_registry()
    search = create_tavily_search(
        API_KEY, base_url=f"{web_fixture.base}/tavily"
    )
    tools = create_web_tools(
        search=search,
        sources=sources,
        fetch_options={"allow_private": True},
    )
    run_tool_call(
        tools,
        make_tool_call("web_search", {"query": "潮汐"}),
        ToolContext(),
    )
    assert sources.get(1).content == "潮汐协议 3.0 于 2026 年 3 月发布……"
    run_tool_call(
        tools,
        make_tool_call(
            "fetch_page", {"url": f"{web_fixture.base}/article.html"}
        ),
        ToolContext(),
    )
    assert "默认端口改为 7443" in sources.get(1).content


def test_extract_claims_only_keeps_cited_sentences():
    assert extract_claims(
        "握手减少到 1 次 [1]。这很好。延迟是 18 毫秒 [2][1]。"
    ) == [
        Claim("握手减少到 1 次 [1]。", [1]),
        Claim("延迟是 18 毫秒 [2][1]。", [2, 1]),
    ]


def test_numbers_in_ignores_citation_ids():
    assert numbers_in("3.0 的延迟是 18 毫秒，吞吐量是 1.8 倍 [2]。") == [
        "3.0",
        "18",
        "1.8",
    ]
    assert numbers_in("没有数字 [1, 2]。") == []


def test_contains_number_requires_whole_number():
    assert contains_number("延迟是 18 毫秒", "18") is True
    assert contains_number("2018 年", "18") is False
    assert contains_number("18.5 毫秒", "18") is False
    assert contains_number("是 2.x 的 1.8 倍。", "1.8") is True
    assert contains_number("第 3 次。", "3") is True
    assert contains_number("3.0 版", "3") is False


def test_missing_numbers_reports_numbers_not_in_sources():
    sources = registry()
    claim = Claim("3.0 的延迟是 18 毫秒，2.x 是 45 毫秒 [2]。", [2])
    assert missing_numbers(claim, [sources.get(2)]) == ["45"]
    assert (
        missing_numbers(
            Claim("默认端口是 7443 [1]。", [1]), [sources.get(1)]
        )
        == []
    )


def test_parse_verdict():
    assert parse_verdict(
        '{"verdict": "partial", "quote": "原文", "reason": "只说了一半"}'
    ) == ParsedVerdict("partial", "原文", "只说了一半")
    assert parse_verdict(
        '```json\n{"verdict": "unsupported"}\n```'
    ) == ParsedVerdict("unsupported", "", "")
    assert parse_verdict('{"verdict": "yes"}') is None
    assert parse_verdict("支持") is None


def test_judge_claim_accepts_quote_found_ignoring_whitespace(mock_llm):
    claim = Claim("3.0 的最大变化是握手减少了 [1]。", [1])
    mock_llm.reply(
        content=(
            '{"verdict": "supported", '
            '"quote": "最大的变化是把握手从3次减少到1次", '
            '"reason": "原文写了"}'
        )
    )
    result = judge_claim(claim, [registry().get(1)], create_model("openai"))
    assert result.check.claim == claim
    assert result.check.verdict == "supported"
    assert result.check.reason == "原文写了"
    assert result.check.quote == "最大的变化是把握手从3次减少到1次"
    assert result.check.method == "judge"
    assert mock_llm.requests[0]["messages"][0]["content"] == JUDGE_PROMPT
    prompt = mock_llm.requests[0]["messages"][1]["content"]
    assert "要核查的句子：3.0 的最大变化是握手减少了 [1]。" in prompt
    assert f"[1] 发布说明\n{RELEASE}" in prompt


def test_judge_claim_rejects_fake_or_missing_quote(mock_llm):
    claim = Claim("3.0 的最大变化是握手减少了 [1]。", [1])
    mock_llm.reply(
        content=(
            '{"verdict": "supported", '
            '"quote": "握手只需要一次就够了", "reason": "对"}'
        )
    ).reply(
        content='{"verdict": "partial", "quote": "", "reason": "差不多"}'
    )
    fake = judge_claim(claim, [registry().get(1)], create_model("openai"))
    assert fake.check.verdict == "unsupported"
    assert (
        fake.check.reason
        == "评审给的原文在来源里找不到：「握手只需要一次就够了」"
    )
    empty = judge_claim(claim, [registry().get(1)], create_model("openai"))
    assert empty.check.verdict == "unsupported"
    assert empty.check.reason == "评审说有来源支撑，但没有给出原文"


def test_judge_claim_unsupported_and_unparseable(mock_llm):
    claim = Claim("3.0 的最大变化是握手减少了 [1]。", [1])
    mock_llm.reply(
        content='{"verdict": "unsupported", "quote": "", "reason": "来源里没有"}'
    ).reply(content="我觉得是对的")
    unsupported = judge_claim(
        claim, [registry().get(1)], create_model("openai")
    )
    assert unsupported.check.verdict == "unsupported"
    assert unsupported.check.reason == "来源里没有"
    broken = judge_claim(claim, [registry().get(1)], create_model("openai"))
    assert broken.check.verdict == "unverifiable"
    assert broken.check.method == "judge"


def test_verify_citations_checks_numbers_judges_concurrently_and_isolates(
    mock_llm,
):
    mock_llm.reply(
        content=supported("默认端口改为 7443"),
        match="要核查的句子：默认端口",
        delay_ms=200,
    ).reply(
        content=(
            '{"verdict": "partial", "quote": "握手从 3 次减少到 1 次", '
            '"reason": "原文没说是唯一的变化"}'
        ),
        match="要核查的句子：握手减少",
        delay_ms=200,
    )
    answer = (
        "默认端口是 7443 [1]。延迟只有 15 毫秒 [2]。"
        "握手减少是唯一的变化 [1]。它很受欢迎 [3]。没有引用的句子。"
    )
    start = time.perf_counter()
    report = verify_citations(
        answer, registry(), model=create_model("openai")
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 0.35
    assert len(mock_llm.requests) == 2
    assert [(check.verdict, check.method) for check in report.checks] == [
        ("supported", "judge"),
        ("unsupported", "numbers"),
        ("partial", "judge"),
        ("unverifiable", "none"),
    ]
    assert report.checks[1].reason == "来源里没有这些数字：15"
    assert [check.claim.sentence for check in report.problems] == [
        "延迟只有 15 毫秒 [2]。",
        "握手减少是唯一的变化 [1]。",
    ]
    assert report.ok is False
    assert report.usage.input_tokens > 0


def test_verify_citations_isolates_judge_error(mock_llm):
    mock_llm.fail(status=400, message="请求有问题")
    report = verify_citations(
        "默认端口是 7443 [1]。", registry(), model=create_model("openai")
    )
    assert report.checks[0].verdict == "unverifiable"
    assert report.checks[0].method == "none"
    assert "核查出错" in report.checks[0].reason
    assert report.ok is True


def test_format_verification():
    claim = Claim("甲 [1]。", [1])
    other = Claim("乙 [1]。", [1])
    third = Claim("丙 [1]。", [1])
    text = format_verification(
        VerificationReport(
            checks=[
                ClaimCheck(claim, "supported", "对", "judge"),
                ClaimCheck(
                    other, "unsupported", "来源里没有这些数字：15", "numbers"
                ),
                ClaimCheck(
                    third,
                    "unverifiable",
                    "引用的来源没有可以对照的内容",
                    "none",
                ),
            ],
            problems=[],
            ok=False,
            usage=Usage(),
        )
    )
    assert text == (
        "✓ 甲 [1]。\n"
        "✗ 乙 [1]。（来源里没有这些数字：15）\n"
        "? 丙 [1]。（引用的来源没有可以对照的内容）\n"
        "核查了 3 句，1 句有来源支撑"
    )
    assert (
        format_verification(
            VerificationReport(
                checks=[],
                problems=[],
                ok=True,
                usage=Usage(),
            )
        )
        == "回答里没有带引用的句子，没有可以核查的"
    )


def test_revise_until_supported_fixes_until_verified(mock_llm):
    sources = registry()
    question = "3.0 的延迟是多少？"
    answer = "3.0 的延迟只有 15 毫秒 [2]。"
    mock_llm.reply(content="3.0 的延迟是 18 毫秒 [2]。").reply(
        content=supported("3.0 是 18 毫秒")
    )
    result = revise_until_supported(
        question, answer, sources, model=create_model("openai")
    )
    assert result.answer == "3.0 的延迟是 18 毫秒 [2]。"
    assert result.rounds == 1
    assert result.stopped == "verified"
    assert [len(report.problems) for report in result.reports] == [1, 0]
    revise = mock_llm.requests[0]["messages"]
    assert revise[0]["content"] == REVISE_PROMPT
    assert revise[1]["content"] == describe_problems(
        question, answer, result.reports[0], sources
    )
    assert "来源里没有这些数字：15" in revise[1]["content"]
    assert BENCH in revise[1]["content"]


def test_revise_until_supported_no_change_when_verified(mock_llm):
    mock_llm.reply(content=supported("3.0 是 18 毫秒"))
    result = revise_until_supported(
        "问题",
        "延迟是 18 毫秒 [2]。",
        registry(),
        model=create_model("openai"),
    )
    assert result.rounds == 0
    assert result.stopped == "verified"
    assert len(mock_llm.requests) == 1


def test_revise_until_supported_stops_without_improvement(mock_llm):
    mock_llm.reply(content="3.0 的延迟只有 16 毫秒 [2]。").reply(
        content="不该用到这一轮"
    )
    result = revise_until_supported(
        "问题",
        "3.0 的延迟只有 15 毫秒 [2]。",
        registry(),
        model=create_model("openai"),
    )
    assert result.answer == "3.0 的延迟只有 15 毫秒 [2]。"
    assert result.rounds == 1
    assert result.stopped == "no_improvement"


def test_revise_until_supported_stops_at_max_rounds(mock_llm):
    mock_llm.reply(
        content="延迟只有 15 毫秒 [2]。吞吐量是 1.8 倍 [2]。"
    ).reply(content=supported("3.0 是 2.x 的 1.8 倍")).reply(
        content="不该用到这一轮"
    )
    result = revise_until_supported(
        "问题",
        "延迟只有 15 毫秒 [2]。吞吐量是 3 倍 [2]。",
        registry(),
        model=create_model("openai"),
        max_rounds=1,
    )
    assert result.answer == "延迟只有 15 毫秒 [2]。吞吐量是 1.8 倍 [2]。"
    assert result.rounds == 1
    assert result.stopped == "max_rounds"
    assert [len(report.problems) for report in result.reports] == [2, 1]


def test_revise_until_supported_can_use_judge_model(mock_llm):
    judge = create_openai_model(
        openai_config_from_env().model_copy(update={"model": "judge-model"})
    )
    mock_llm.reply(content="延迟是 18 毫秒 [2]。").reply(
        content=supported("3.0 是 18 毫秒")
    )
    revise_until_supported(
        "问题",
        "延迟是 15 毫秒 [2]。",
        registry(),
        model=create_model("openai"),
        judge=judge,
    )
    assert [request["model"] for request in mock_llm.requests] == [
        "mock-model",
        "judge-model",
    ]
