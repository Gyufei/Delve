import threading
import time
from datetime import datetime, timezone

import pytest

from delve.core.types import (
    AssistantMessage,
    ToolCall,
    ToolCallFunction,
    UserMessage,
)
from delve.core.usage import Usage
from delve.llm.providers import create_model

from evals.agent.dataset import (
    DatasetError,
    EvalCase,
    Expected,
    count_by_tag,
    parse_dataset,
    select_cases,
    validate_dataset,
)
from evals.agent.env import DATASET_FILE, start_eval_env
from evals.agent.run import (
    CaseResult,
    EvalRun,
    GroupSummary,
    TargetOutput,
    ToolCallSummary,
    check_expectations,
    failure_reasons,
    format_run_summary,
    research_target,
    run_eval,
    summarize_run,
    tool_calls_of,
)


def output(answer: str, **extra) -> TargetOutput:
    return TargetOutput(
        answer=answer,
        usage=Usage(),
        tool_calls=extra.get("tool_calls", []),
        cited=extra.get("cited", []),
        citation_problems=extra.get("citation_problems", []),
        status=extra.get("status", "completed"),
    )


def make_case(
    id: str,
    expected: Expected | None = None,
    tags: list[str] | None = None,
) -> EvalCase:
    return EvalCase(
        id=id,
        question=f"问题 {id}",
        tags=tags or [],
        expected=expected or Expected(),
    )


def test_parse_dataset_skips_comments_and_fills_defaults():
    cases = parse_dataset(
        '// 注释\n\n'
        '{"id": "a-1", "question": "问题", "expected": {"facts": ["18"]}}\n'
    )
    assert cases == [
        EvalCase(
            id="a-1",
            question="问题",
            tags=[],
            expected=Expected(facts=["18"]),
        )
    ]


def test_parse_dataset_collects_all_problems_with_line_numbers():
    text = "\n".join(
        [
            '{"id": "ok", "question": "问题", "expected": {"facts": ["1"]}}',
            "{不是 json",
            "",
            '{"id": "Bad Id", "question": ""}',
        ]
    )
    with pytest.raises(DatasetError) as caught:
        parse_dataset(text)
    problems = caught.value.problems
    assert len(problems) == 2
    assert "第 2 行" in problems[0]
    assert "第 4 行" in problems[1]
    assert "id" in problems[1]


def test_parse_dataset_validates_expected_fields():
    with pytest.raises(DatasetError) as caught:
        parse_dataset(
            '{"id": "a", "question": "q", "expected": '
            '{"max_tool_calls": -1, "unanswerable": "yes"}}'
        )
    message = "\n".join(caught.value.problems)
    assert "expected.max_tool_calls" in message
    assert "expected.unanswerable" in message


def test_validate_dataset():
    cases = [
        make_case("a", Expected(facts=["1"])),
        make_case("a", Expected(facts=["2"])),
        make_case("b"),
        make_case("c", Expected(unanswerable=True, facts=["3"])),
    ]
    assert validate_dataset(cases) == [
        "id 重复：a",
        "b：没有任何可以检查的期望",
        "c：标了 unanswerable，就不该有 facts",
    ]
    assert validate_dataset([make_case("d", Expected(max_tool_calls=0))]) == []


def test_select_cases_and_count_by_tag():
    cases = [
        make_case("a", Expected(facts=["1"]), ["web"]),
        make_case("b", Expected(facts=["1"]), ["docs"]),
        make_case("c", Expected(facts=["1"]), ["web", "calc"]),
    ]
    assert [c.id for c in select_cases(cases, tags=["web"])] == ["a", "c"]
    assert [
        c.id
        for c in select_cases(cases, ids=["b", "c"], limit=1)
    ] == ["b"]
    assert count_by_tag(cases) == [
        ("web", 2),
        ("calc", 1),
        ("docs", 1),
    ]


def test_shipped_dataset_is_valid_and_covers_categories():
    cases = parse_dataset(
        DATASET_FILE.read_text(encoding="utf-8")
    )
    assert len(cases) >= 20
    assert validate_dataset(cases) == []
    tags = dict(count_by_tag(cases))
    for tag in ["web", "docs", "multi-hop", "unanswerable"]:
        assert tags.get(tag, 0) > 0


def test_check_expectations_facts_forbidden_sources():
    case = make_case(
        "a",
        Expected(
            facts=["18", ["42", "四十二"]],
            forbidden=["15"],
            sources=["/benchmark.html"],
        ),
    )
    good = output(
        "3.0 是 18 毫秒，2.x 是 42 毫秒 [1]。",
        cited=["http://x/benchmark.html"],
    )
    result = check_expectations(case, good)
    assert result.passed is True
    assert result.missing == []
    assert result.forbidden == []
    assert result.missing_sources == []
    assert result.admits_unknown is True
    bad = output(
        "3.0 是 15 毫秒，比 18 快。",
        cited=["http://x/article.html"],
    )
    result = check_expectations(case, bad)
    assert result.passed is False
    assert result.missing == ["42/四十二"]
    assert result.forbidden == ["15"]
    assert result.missing_sources == ["/benchmark.html"]


def test_check_expectations_unanswerable_and_missing_output():
    case = make_case("v4", Expected(unanswerable=True))
    assert check_expectations(
        case, output("没有查到 4.0 的发布时间。")
    ).passed
    result = check_expectations(
        case, output("4.0 预计在 2027 年发布。")
    )
    assert result.passed is False
    assert result.admits_unknown is False
    missing = check_expectations(
        make_case("a", Expected(facts=["18", "42"])), None
    )
    assert missing.passed is False
    assert missing.missing == ["18", "42"]


def test_failure_reasons():
    case = make_case(
        "a",
        Expected(
            facts=["1"],
            forbidden=["2"],
            sources=["/s"],
        ),
    )
    check = check_expectations(case, output("2"))
    assert failure_reasons(check) == [
        "缺少 1",
        "出现了不该有的 2",
        "没有引用 /s",
    ]
    assert failure_reasons(check, "429") == ["出错：429"]


def test_run_eval_concurrency_errors_order_and_progress():
    cases = [
        make_case("a", Expected(facts=["好"])),
        make_case("b", Expected(facts=["好"])),
        make_case("c", Expected(facts=["好"])),
        make_case("d", Expected(facts=["好"])),
    ]
    running = 0
    peak = 0
    lock = threading.Lock()
    progress: list[str] = []

    def target(case: EvalCase) -> TargetOutput:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.03 if case.id == "a" else 0.005)
        with lock:
            running -= 1
        if case.id == "c":
            raise RuntimeError("模型超时")
        return output("好")

    result = run_eval(
        cases,
        target,
        name="baseline",
        concurrency=2,
        now=lambda: datetime(
            2026, 11, 7, 8, 0, 0, tzinfo=timezone.utc
        ),
        on_result=lambda r, done, total: progress.append(
            f"{done}/{total} {r.id}"
        ),
    )
    assert peak == 2
    assert result.name == "baseline"
    assert result.started_at == "2026-11-07T08:00:00.000Z"
    assert [r.id for r in result.results] == ["a", "b", "c", "d"]
    assert result.results[2].error == "模型超时"
    assert result.results[2].output is None
    assert len(progress) == 4
    assert progress[-1].startswith("4/4 ")


def test_run_eval_uses_clock_for_ms():
    ticks = iter(range(100, 10000, 100))
    result = run_eval(
        [
            make_case("a", Expected(facts=["好"])),
            make_case("b", Expected(facts=["好"])),
        ],
        lambda case: output("好"),
        concurrency=1,
        clock=lambda: next(ticks),
    )
    assert [r.ms for r in result.results] == [100, 100]


def test_summarize_run_and_format():
    cases = [
        make_case("a", Expected(facts=["18"]), ["web"]),
        make_case("b", Expected(facts=["3"]), ["docs"]),
        make_case(
            "c",
            Expected(unanswerable=True),
            ["web", "unanswerable"],
        ),
    ]
    usage = Usage(input_tokens=100, output_tokens=10)
    run = EvalRun(
        name="x",
        started_at="",
        results=[
            CaseResult(
                id="a",
                question="",
                tags=["web"],
                output=TargetOutput(
                    answer="18 毫秒",
                    usage=usage,
                    tool_calls=[],
                    cited=[],
                    citation_problems=[],
                ),
                ms=1000,
            ),
            CaseResult(
                id="b",
                question="",
                tags=["docs"],
                error="429",
                ms=3000,
            ),
            CaseResult(
                id="c",
                question="",
                tags=["web", "unanswerable"],
                output=TargetOutput(
                    answer="4.0 在 2027 年发布",
                    usage=usage,
                    tool_calls=[],
                    cited=[],
                    citation_problems=[],
                ),
                ms=2000,
            ),
        ],
    )
    summary = summarize_run(run, cases)
    assert summary.overall == GroupSummary(
        group="all",
        total=3,
        passed=1,
        errors=1,
        pass_rate=1 / 3,
    )
    assert [
        (group.group, group.total, group.passed)
        for group in summary.by_tag
    ] == [("web", 2, 1), ("docs", 1, 0), ("unanswerable", 1, 0)]
    assert summary.failures[0].id == "b"
    assert summary.failures[0].reasons == ["出错：429"]
    assert summary.failures[1].reasons == [
        "资料里没有答案，但回答没有说没查到"
    ]
    assert summary.usage.input_tokens == 200
    assert summary.median_ms == 2000
    assert "| all | 3 | 1 | 33% | 1 |" in format_run_summary(summary)


def test_summarize_run_rejects_unknown_id():
    with pytest.raises(ValueError, match="不在评估集里"):
        summarize_run(
            EvalRun(
                name="x",
                started_at="",
                results=[
                    CaseResult(
                        id="missing",
                        question="",
                        tags=[],
                        output=output("x"),
                    )
                ],
            ),
            [],
        )


def test_tool_calls_of_dict_and_dataclass_messages():
    calls = tool_calls_of(
        [
            {"role": "user", "content": "问题"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "arguments": '{"query":"潮汐"}',
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "2",
                        "type": "function",
                        "function": {
                            "name": "read_doc",
                            "arguments": "不是 json",
                        },
                    }
                ],
            },
            UserMessage(content="继续"),
            AssistantMessage(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="3",
                        function=ToolCallFunction(
                            name="calculator",
                            arguments='{"expression":"1+1"}',
                        ),
                    )
                ],
            ),
        ]
    )
    assert calls == [
        ToolCallSummary(
            name="web_search",
            arguments={"query": "潮汐"},
        ),
        ToolCallSummary(name="read_doc", arguments="不是 json"),
        ToolCallSummary(
            name="calculator",
            arguments={"expression": "1+1"},
        ),
    ]


def test_research_target_runs_offline_and_cites_benchmark(
    mock_llm,
):
    cases = parse_dataset(
        DATASET_FILE.read_text(encoding="utf-8")
    )
    latency = select_cases(cases, ids=["web-latency"])
    with start_eval_env() as env:
        model = create_model("openai")
        mock_llm.reply(
            tool_calls=[
                {
                    "name": "web_search",
                    "arguments": {"query": "潮汐协议 3.0 延迟"},
                }
            ]
        )
        mock_llm.reply(
            tool_calls=[
                {
                    "name": "fetch_page",
                    "arguments": {
                        "url": f"{env.web.base}/benchmark.html"
                    },
                }
            ]
        )
        mock_llm.reply(
            content=(
                "3.0 的平均延迟是 18 毫秒，"
                "2.x 是 42 毫秒 [1]。"
            ),
            usage={
                "prompt_tokens": 500,
                "completion_tokens": 30,
            },
        )
        mock_llm.reply(content="不该用到这一轮")
        result = run_eval(
            latency,
            research_target(env.make_setup, model),
        )
    item = result.results[0]
    assert item.error is None
    assert item.output is not None
    assert [call.name for call in item.output.tool_calls] == [
        "web_search",
        "fetch_page",
    ]
    assert item.output.cited == [
        f"{env.web.base}/benchmark.html"
    ]
    assert item.output.usage.input_tokens >= 500
    assert summarize_run(result, cases).overall.pass_rate == 1
