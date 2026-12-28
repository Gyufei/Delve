import re

import pytest

from delve.core.usage import Price, Usage
from delve.llm.providers import create_model

from evals.agent.dataset import parse_dataset, select_cases
from evals.agent.env import DATASET_FILE, start_eval_env
from evals.agent.graders import (
    ScoredCase,
    Score,
    facts_grader,
    trajectory_grader,
)
from evals.agent.pipeline import (
    DEFAULT_POLICY,
    GatePolicy,
    check,
    evaluate,
    must_pass_ids,
)
from evals.agent.regression import (
    BakeoffRow,
    Comparison,
    CostStats,
    EvalRecord,
    GatePolicy as RegressionGatePolicy,
    GateResult,
    GraderDelta,
    bakeoff,
    compare_records,
    cost_stats,
    dataset_version,
    format_bakeoff,
    format_comparison,
    gate,
    load_record,
    percentile,
    save_record,
)
from evals.agent.run import (
    CaseResult,
    TargetOutput,
    research_target,
)


def usage(input_tokens: int, output_tokens: int = 0) -> Usage:
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def record(
    name: str,
    passes: dict[str, bool],
    *,
    version: str = "v1",
    model: str = "openai:a",
    tokens: int = 1000,
    ms: list[float] | None = None,
    quality: dict[str, bool] | None = None,
) -> EvalRecord:
    ids = list(passes)
    results = [
        CaseResult(
            id=id,
            question=id,
            tags=[],
            output=TargetOutput(
                answer="",
                usage=usage(tokens, 100),
                tool_calls=[],
                cited=[],
                citation_problems=[],
                status="completed",
            ),
            ms=ms[index] if ms is not None else 1000,
        )
        for index, id in enumerate(ids)
    ]
    scores = [
        ScoredCase(
            id=id,
            tags=[],
            scores=[
                Score(
                    grader="facts",
                    value=1.0 if passes[id] else 0.0,
                    passed=passes[id],
                    reason="",
                ),
                *(
                    [
                        Score(
                            grader="quality",
                            value=1.0 if quality[id] else 0.0,
                            passed=quality[id],
                            reason="",
                        )
                    ]
                    if quality is not None
                    else []
                ),
            ],
        )
        for id in ids
    ]
    return EvalRecord(
        name=name,
        started_at="2026-11-07T00:00:00.000Z",
        model=model,
        dataset_version=version,
        results=results,
        scores=scores,
    )


def test_dataset_version_ignores_comments_and_blank_lines():
    text = DATASET_FILE.read_text(encoding="utf-8")
    version = dataset_version(text)
    assert re.fullmatch(r"[0-9a-f]{12}", version)
    assert (
        dataset_version(f"// 新加的注释\n\n{text}\n\n")
        == version
    )
    assert (
        dataset_version(
            text.replace("平均延迟分别是多少", "平均延迟各是多少")
        )
        != version
    )


def test_compare_records_rates_regressions_fixes():
    base = record(
        "main",
        {"a": True, "b": True, "c": False, "d": True},
        quality={"a": True, "b": True, "c": True, "d": False},
    )
    cand = record(
        "pr-12",
        {"a": True, "b": False, "c": True, "d": False},
        quality={"a": True, "b": True, "c": True, "d": True},
    )
    comparison = compare_records(base, cand)
    assert comparison.shared == 4
    assert comparison.dataset_changed is False
    assert comparison.graders == [
        GraderDelta(
            grader="facts",
            baseline=0.75,
            candidate=0.5,
            delta=-0.25,
            regressions=["b", "d"],
            fixes=["c"],
        ),
        GraderDelta(
            grader="quality",
            baseline=0.75,
            candidate=1.0,
            delta=0.25,
            regressions=[],
            fixes=["d"],
        ),
    ]


def test_compare_records_dataset_changed_and_shared_only():
    base = record(
        "main",
        {"a": True, "b": True, "old": True},
        version="v1",
    )
    cand = record(
        "pr",
        {"a": True, "b": False, "fresh": False},
        version="v2",
    )
    comparison = compare_records(base, cand)
    assert comparison.dataset_changed is True
    assert comparison.shared == 2
    assert comparison.added == ["fresh"]
    assert comparison.removed == ["old"]
    assert comparison.graders[0].baseline == 1.0
    assert comparison.graders[0].candidate == 0.5
    assert comparison.graders[0].regressions == ["b"]


def test_compare_records_cost_and_latency():
    base = record(
        "main", {"a": True, "b": True}, tokens=1000, ms=[1000, 3000]
    )
    cand = record(
        "pr", {"a": True, "b": True}, tokens=500, ms=[500, 700]
    )
    comparison = compare_records(
        base,
        cand,
        prices={
            "baseline": Price(input=2, output=8),
            "candidate": Price(input=1, output=4),
        },
    )
    assert comparison.cost.baseline.cost_per_case == pytest.approx(
        0.0028
    )
    assert comparison.cost.candidate.cost_per_case == (
        pytest.approx((500 * 1 + 100 * 4) / 1e6)
    )
    assert comparison.cost.baseline.median_ms == 2000
    assert comparison.cost.candidate.median_ms == 600
    assert comparison.cost.baseline.usage.input_tokens == 2000


def test_gate_pass_when_drop_within_limit():
    base = record(
        "main", {chr(ord("a") + i): True for i in range(10)}
    )
    passes = {chr(ord("a") + i): True for i in range(9)}
    passes["j"] = False
    result = gate(
        compare_records(base, record("pr", passes)),
        RegressionGatePolicy(max_drop={"default": 0.1}),
    )
    assert result == GateResult(ok=True, reasons=[])


def test_gate_lists_all_failures():
    base = record(
        "main", {chr(ord("a") + i): True for i in range(10)}
    )
    passes = {chr(ord("a") + i): True for i in range(2, 10)}
    passes["a"] = False
    passes["b"] = False
    comparison = compare_records(
        base,
        record("pr", passes, tokens=2000),
        prices={
            "baseline": Price(input=1, output=1),
            "candidate": Price(input=1, output=1),
        },
    )
    result = gate(
        comparison,
        RegressionGatePolicy(
            max_drop={"default": 0.05},
            max_regressions=1,
            must_pass=["b", "c"],
            max_cost_increase=0.2,
        ),
    )
    assert result.ok is False
    assert result.reasons == [
        "facts 的通过率下降了 20 个百分点（允许 5）",
        "facts 有 2 条回归（允许 1）：a、b",
        "必须通过的 b 回归了（facts）",
        "平均每条的花费上涨了 91%（允许 20%）",
    ]


def test_gate_default_drop_and_per_grader_override():
    base = record(
        "main", {chr(ord("a") + i): True for i in range(10)}
    )
    passes = {chr(ord("a") + i): True for i in range(1, 10)}
    passes["a"] = False
    comparison = compare_records(base, record("pr", passes))
    assert gate(comparison).reasons == [
        "facts 的通过率下降了 10 个百分点（允许 5）"
    ]
    assert gate(
        comparison,
        RegressionGatePolicy(max_drop={"facts": 0.1}),
    ).ok is True
    assert DEFAULT_POLICY.max_drop == {
        "default": 0.05,
        "quality": 0.1,
    }
    assert DEFAULT_POLICY.max_cost_increase == 0.2


def test_format_comparison_contains_gate_table_and_regressions():
    base = record(
        "main",
        {"a": True, "b": True},
        model="openai:a",
    )
    cand = record(
        "pr-12",
        {"a": True, "b": False, "fresh": True},
        model="openai:b",
        version="v2",
    )
    comparison = compare_records(base, cand)
    text = format_comparison(comparison, gate(comparison))
    assert "❌ 门禁没有通过" in text
    assert (
        "基线 **main**（openai:a） → 本次 **pr-12**（openai:b），"
        "共同的用例 2 条"
    ) in text
    assert "⚠️ 评估集变了" in text
    assert "新加的用例：fresh" in text
    assert "| facts | 100% | 50% | -50 个百分点 | 1 | 0 |" in text
    assert "### 回归\n- facts：b" in text


def test_format_comparison_gate_pass():
    base = record("main", {"a": True})
    comparison = compare_records(base, base)
    text = format_comparison(
        comparison, GateResult(ok=True, reasons=[])
    )
    assert "✅ 门禁通过" in text


def test_percentile():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9
    assert percentile([7], 90) == 7
    assert percentile([], 90) == 0


def test_bakeoff_and_format():
    rows = bakeoff(
        [
            record(
                "x",
                {"a": True, "b": False},
                model="openai:a",
                ms=[1000, 9000],
            ),
            record(
                "y",
                {"a": True, "b": True},
                model="openai:b",
            ),
        ],
        {"openai:a": Price(input=2, output=8)},
    )
    assert rows[0].model == "openai:a"
    assert rows[0].pass_rates == {"facts": 0.5}
    assert rows[0].median_ms == 5000
    assert rows[0].p90_ms == 9000
    assert rows[0].errors == 0
    assert rows[0].cost_per_case == pytest.approx(0.0028)
    assert rows[0].pass_rates == {"facts": 0.5}
    assert rows[1].cost_per_case is None
    assert (
        "| openai:b | 100% | — | 1.0 秒 | 1.0 秒 | 0 |"
        in format_bakeoff(rows)
    )


def test_cost_stats_counts_errors_and_median():
    item = record("x", {"a": True, "b": True}, ms=[100, 300])
    item.results[1].error = "boom"
    stats = cost_stats(item, {"a", "b"})
    assert stats == CostStats(
        usage=Usage(input_tokens=2000, output_tokens=200),
        median_ms=200,
        errors=1,
        cost_per_case=None,
    )


def test_must_pass_ids():
    cases = parse_dataset(
        '{"id": "a", "question": "q", "tags": ["must-pass"], '
        '"expected": {"facts": ["1"]}}\n'
        '{"id": "b", "question": "q", '
        '"expected": {"facts": ["1"]}}'
    )
    assert must_pass_ids(cases) == ["a"]


def test_save_and_load_record_roundtrip(tmp_path):
    file = tmp_path / "evals" / "baseline.json"
    original = record("main", {"a": True, "b": False})
    original.commit = "abc123"
    original.scores[0].scores[0].usage = usage(10, 2)
    original.results[0].output.cited = ["http://x"]
    save_record(file, original)
    loaded = load_record(file)
    assert loaded == original


def test_evaluate_and_check_must_pass_regression(
    mock_llm, tmp_path
):
    text = DATASET_FILE.read_text(encoding="utf-8")
    cases = select_cases(
        parse_dataset(text), ids=["docs-retries-default"]
    )
    with start_eval_env() as env:
        model = create_model("openai")
        target = research_target(env.make_setup, model)
        mock_llm.reply(
            tool_calls=[
                {
                    "name": "grep_docs",
                    "arguments": {"pattern": "handshake.retries"},
                }
            ]
        ).reply(content="默认重试 3 次 [1]。")
        baseline = evaluate(
            cases,
            target,
            name="main",
            model=model,
            dataset_text=text,
            graders=[facts_grader, trajectory_grader],
        )
        assert baseline.name == "main"
        assert baseline.model == "openai:mock-model"
        assert baseline.dataset_version == dataset_version(text)
        assert [
            score.passed
            for score in baseline.scores[0].scores
        ] == [True, True]
        mock_llm.reply(content="默认重试 5 次。")
        candidate = evaluate(
            cases,
            target,
            name="pr",
            model=model,
            dataset_text=text,
            graders=[facts_grader, trajectory_grader],
        )
    report = check(
        baseline,
        candidate,
        policy=GatePolicy(max_drop={"default": 1.0}),
        must_pass=["docs-retries-default"],
    )
    assert report.result.reasons == [
        "必须通过的 docs-retries-default 回归了（facts）"
    ]
    assert "### 回归\n- facts：docs-retries-default" in (
        report.markdown
    )
    assert isinstance(report.comparison, Comparison)
