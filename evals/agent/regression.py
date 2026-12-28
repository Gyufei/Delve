import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from delve.core.usage import (
    Price,
    Usage,
    add_usage,
    calc_cost,
    empty_usage,
)

from .graders import ScoredCase, Score
from .run import (
    CaseResult,
    TargetOutput,
    ToolCallSummary,
    _js_round,
    _median,
)


@dataclass
class EvalRecord:
    name: str
    started_at: str
    model: str
    dataset_version: str
    results: list[CaseResult]
    scores: list[ScoredCase]
    commit: str | None = None


def dataset_version(text: str) -> str:
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]
    return hashlib.sha256(
        "\n".join(lines).encode("utf-8")
    ).hexdigest()[:12]


def _usage_to_dict(usage: Usage) -> dict[str, int]:
    return {
        "input_tokens": usage.input_tokens,
        "cached_tokens": usage.cached_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
    }


def _usage_from_dict(data: dict[str, Any] | None) -> Usage:
    if not data:
        return empty_usage()
    return Usage(
        input_tokens=data.get("input_tokens", 0),
        cached_tokens=data.get("cached_tokens", 0),
        output_tokens=data.get("output_tokens", 0),
        reasoning_tokens=data.get("reasoning_tokens", 0),
    )


def _output_to_dict(output: TargetOutput) -> dict[str, Any]:
    return {
        "answer": output.answer,
        "usage": _usage_to_dict(output.usage),
        "tool_calls": [asdict(call) for call in output.tool_calls],
        "cited": list(output.cited),
        "citation_problems": list(output.citation_problems),
        "status": output.status,
    }


def _output_from_dict(data: dict[str, Any]) -> TargetOutput:
    return TargetOutput(
        answer=data["answer"],
        usage=_usage_from_dict(data.get("usage")),
        tool_calls=[
            ToolCallSummary(
                name=call["name"],
                arguments=call.get("arguments"),
            )
            for call in data.get("tool_calls", [])
        ],
        cited=list(data.get("cited", [])),
        citation_problems=list(
            data.get("citation_problems", [])
        ),
        status=data.get("status", "completed"),
    )


def _record_to_dict(record: EvalRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": record.name,
        "started_at": record.started_at,
        "model": record.model,
        "dataset_version": record.dataset_version,
    }
    if record.commit is not None:
        payload["commit"] = record.commit
    payload["results"] = [
        {
            "id": result.id,
            "question": result.question,
            "tags": list(result.tags),
            "output": (
                _output_to_dict(result.output)
                if result.output is not None
                else None
            ),
            "error": result.error,
            "ms": result.ms,
        }
        for result in record.results
    ]
    payload["scores"] = [
        {
            "id": case.id,
            "tags": list(case.tags),
            "error": case.error,
            "scores": [
                {
                    "grader": score.grader,
                    "value": score.value,
                    "passed": score.passed,
                    "reason": score.reason,
                    **(
                        {"usage": _usage_to_dict(score.usage)}
                        if score.usage is not None
                        else {}
                    ),
                }
                for score in case.scores
            ],
        }
        for case in record.scores
    ]
    return payload


def _record_from_dict(data: dict[str, Any]) -> EvalRecord:
    results = [
        CaseResult(
            id=item["id"],
            question=item["question"],
            tags=list(item.get("tags", [])),
            output=(
                _output_from_dict(item["output"])
                if item.get("output") is not None
                else None
            ),
            error=item.get("error"),
            ms=float(item.get("ms", 0.0)),
        )
        for item in data.get("results", [])
    ]
    scores = [
        ScoredCase(
            id=item["id"],
            tags=list(item.get("tags", [])),
            error=item.get("error"),
            scores=[
                Score(
                    grader=score["grader"],
                    value=float(score["value"]),
                    passed=bool(score["passed"]),
                    reason=score["reason"],
                    usage=(
                        _usage_from_dict(score["usage"])
                        if score.get("usage") is not None
                        else None
                    ),
                )
                for score in item.get("scores", [])
            ],
        )
        for item in data.get("scores", [])
    ]
    return EvalRecord(
        name=data["name"],
        started_at=data["started_at"],
        model=data["model"],
        dataset_version=data["dataset_version"],
        results=results,
        scores=scores,
        commit=data.get("commit"),
    )


def save_record(file: str | Path, record: EvalRecord) -> None:
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _record_to_dict(record),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def load_record(file: str | Path) -> EvalRecord:
    return _record_from_dict(
        json.loads(Path(file).read_text(encoding="utf-8"))
    )


def passed(record: EvalRecord, id: str, grader: str) -> bool:
    for case in record.scores:
        if case.id == id:
            for score in case.scores:
                if score.grader == grader:
                    return score.passed is True
            return False
    return False


@dataclass
class GraderDelta:
    grader: str
    baseline: float
    candidate: float
    delta: float
    regressions: list[str]
    fixes: list[str]


@dataclass
class RecordInfo:
    name: str
    model: str
    dataset_version: str


@dataclass
class CostStats:
    usage: Usage
    median_ms: float
    errors: int
    cost_per_case: float | None = None


@dataclass
class CostComparison:
    baseline: CostStats
    candidate: CostStats


@dataclass
class Comparison:
    baseline: RecordInfo
    candidate: RecordInfo
    dataset_changed: bool
    shared: int
    added: list[str]
    removed: list[str]
    graders: list[GraderDelta]
    cost: CostComparison


def cost_stats(
    record: EvalRecord,
    ids: set[str],
    price: Price | None = None,
) -> CostStats:
    results = [
        result for result in record.results if result.id in ids
    ]
    usage = empty_usage()
    for result in results:
        if result.output is not None:
            usage = add_usage(usage, result.output.usage)
    return CostStats(
        usage=usage,
        cost_per_case=(
            calc_cost(usage, price) / len(results)
            if price is not None and results
            else None
        ),
        median_ms=_median([result.ms for result in results]),
        errors=sum(1 for result in results if result.error),
    )


def compare_records(
    baseline: EvalRecord,
    candidate: EvalRecord,
    prices: dict[str, Price | None] | None = None,
) -> Comparison:
    prices = prices or {}
    base_ids = [result.id for result in baseline.results]
    cand_ids = {result.id for result in candidate.results}
    shared = [id for id in base_ids if id in cand_ids]
    shared_set = set(shared)
    grader_names: list[str] = []
    for case in [*baseline.scores, *candidate.scores]:
        for score in case.scores:
            if score.grader not in grader_names:
                grader_names.append(score.grader)

    def rate(record: EvalRecord, grader: str) -> float:
        if not shared:
            return 0.0
        hits = sum(
            1
            for id in shared
            if passed(record, id, grader)
        )
        return hits / len(shared)

    def deltas(grader: str) -> GraderDelta:
        base = rate(baseline, grader)
        cand = rate(candidate, grader)
        return GraderDelta(
            grader=grader,
            baseline=base,
            candidate=cand,
            delta=cand - base,
            regressions=[
                id
                for id in shared
                if passed(baseline, id, grader)
                and not passed(candidate, id, grader)
            ],
            fixes=[
                id
                for id in shared
                if not passed(baseline, id, grader)
                and passed(candidate, id, grader)
            ],
        )

    return Comparison(
        baseline=RecordInfo(
            name=baseline.name,
            model=baseline.model,
            dataset_version=baseline.dataset_version,
        ),
        candidate=RecordInfo(
            name=candidate.name,
            model=candidate.model,
            dataset_version=candidate.dataset_version,
        ),
        dataset_changed=(
            baseline.dataset_version
            != candidate.dataset_version
        ),
        shared=len(shared),
        added=[
            result.id
            for result in candidate.results
            if result.id not in base_ids
        ],
        removed=[
            id
            for id in base_ids
            if id not in cand_ids
        ],
        graders=[deltas(grader) for grader in grader_names],
        cost=CostComparison(
            baseline=cost_stats(
                baseline,
                shared_set,
                prices.get("baseline"),
            ),
            candidate=cost_stats(
                candidate,
                shared_set,
                prices.get("candidate"),
            ),
        ),
    )


@dataclass
class GatePolicy:
    max_drop: dict[str, float] | None = None
    max_regressions: int | None = None
    must_pass: list[str] = field(default_factory=list)
    max_cost_increase: float | None = None


@dataclass
class GateResult:
    ok: bool
    reasons: list[str]


def gate(
    comparison: Comparison,
    policy: GatePolicy | None = None,
) -> GateResult:
    policy = policy or GatePolicy()
    reasons: list[str] = []

    def pct(value: float) -> int:
        return _js_round(value * 100)

    max_drop = policy.max_drop or {}
    for item in comparison.graders:
        if item.grader in max_drop:
            allowed = max_drop[item.grader]
        elif "default" in max_drop:
            allowed = max_drop["default"]
        else:
            allowed = 0.05
        if -item.delta > allowed + 1e-9:
            reasons.append(
                f"{item.grader} 的通过率下降了 "
                f"{pct(-item.delta)} 个百分点"
                f"（允许 {pct(allowed)}）"
            )
    if policy.max_regressions is not None:
        for item in comparison.graders:
            if len(item.regressions) > policy.max_regressions:
                reasons.append(
                    f"{item.grader} 有 {len(item.regressions)} "
                    f"条回归（允许 {policy.max_regressions}）："
                    + "、".join(item.regressions)
                )
    for id in policy.must_pass:
        graders = [
            item.grader
            for item in comparison.graders
            if id in item.regressions
        ]
        if graders:
            reasons.append(
                f"必须通过的 {id} 回归了"
                f"（{'、'.join(graders)}）"
            )
    baseline_cost = comparison.cost.baseline
    candidate_cost = comparison.cost.candidate
    if (
        policy.max_cost_increase is not None
        and baseline_cost.cost_per_case
        and candidate_cost.cost_per_case is not None
    ):
        increase = (
            candidate_cost.cost_per_case
            / baseline_cost.cost_per_case
            - 1
        )
        if increase > policy.max_cost_increase + 1e-9:
            reasons.append(
                f"平均每条的花费上涨了 {pct(increase)}%"
                f"（允许 {pct(policy.max_cost_increase)}%）"
            )
    return GateResult(ok=not reasons, reasons=reasons)


def _signed(value: int, unit: str = "") -> str:
    return f"{'+' if value > 0 else ''}{value}{unit}"


def format_comparison(
    comparison: Comparison, result: GateResult | None = None
) -> str:
    def pct(value: float) -> str:
        return f"{_js_round(value * 100)}%"

    lines = ["## 评估对比", ""]
    if result is not None:
        lines.append(
            "✅ 门禁通过"
            if result.ok
            else "❌ 门禁没有通过\n\n"
            + "\n".join(f"- {reason}" for reason in result.reasons)
        )
        lines.append("")
    lines.append(
        f"基线 **{comparison.baseline.name}**"
        f"（{comparison.baseline.model}） → 本次 "
        f"**{comparison.candidate.name}**"
        f"（{comparison.candidate.model}），"
        f"共同的用例 {comparison.shared} 条"
    )
    if comparison.dataset_changed:
        lines.extend(
            [
                "",
                f"⚠️ 评估集变了（"
                f"{comparison.baseline.dataset_version} → "
                f"{comparison.candidate.dataset_version}），"
                "只比较两边都有的用例",
            ]
        )
    if comparison.added:
        lines.append(
            f"新加的用例：{'、'.join(comparison.added)}"
        )
    if comparison.removed:
        lines.append(
            f"删掉的用例：{'、'.join(comparison.removed)}"
        )
    lines.extend(
        [
            "",
            "| 评分器 | 基线 | 本次 | 变化 | 回归 | 修好 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for item in comparison.graders:
        lines.append(
            f"| {item.grader} | {pct(item.baseline)} | "
            f"{pct(item.candidate)} | "
            f"{_signed(_js_round(item.delta * 100), ' 个百分点')} | "
            f"{len(item.regressions)} | {len(item.fixes)} |"
        )
    baseline_cost = comparison.cost.baseline
    candidate_cost = comparison.cost.candidate

    def money(value: float | None) -> str:
        return "—" if value is None else f"{value:.4f} 元"

    def tokens(stats: CostStats) -> int:
        total = (
            stats.usage.input_tokens + stats.usage.output_tokens
        )
        return _js_round(total / max(1, comparison.shared))

    lines.extend(
        [
            "",
            "| | 基线 | 本次 |",
            "|---|---|---|",
            f"| 平均每条的 tokens | {tokens(baseline_cost)} | "
            f"{tokens(candidate_cost)} |",
            f"| 平均每条的花费 | "
            f"{money(baseline_cost.cost_per_case)} | "
            f"{money(candidate_cost.cost_per_case)} |",
            f"| 耗时中位数 | "
            f"{baseline_cost.median_ms / 1000:.1f} 秒 | "
            f"{candidate_cost.median_ms / 1000:.1f} 秒 |",
            f"| 出错 | {baseline_cost.errors} | "
            f"{candidate_cost.errors} |",
        ]
    )
    regressed = [
        item
        for item in comparison.graders
        if item.regressions
    ]
    if regressed:
        lines.extend(
            [
                "",
                "### 回归",
                *(
                    f"- {item.grader}：{'、'.join(item.regressions)}"
                    for item in regressed
                ),
            ]
        )
    fixed = [
        item for item in comparison.graders if item.fixes
    ]
    if fixed:
        lines.extend(
            [
                "",
                "### 修好的",
                *(
                    f"- {item.grader}：{'、'.join(item.fixes)}"
                    for item in fixed
                ),
            ]
        )
    return "\n".join(lines)


@dataclass
class BakeoffRow:
    model: str
    pass_rates: dict[str, float]
    median_ms: float
    p90_ms: float
    errors: int
    cost_per_case: float | None = None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((p / 100) * len(ordered)))
    return float(ordered[rank - 1])


def bakeoff(
    records: list[EvalRecord],
    prices: dict[str, Price | None] | None = None,
) -> list[BakeoffRow]:
    prices = prices or {}
    rows: list[BakeoffRow] = []
    for record in records:
        ids = {result.id for result in record.results}
        stats = cost_stats(record, ids, prices.get(record.model))
        graders: list[str] = []
        for case in record.scores:
            for score in case.scores:
                if score.grader not in graders:
                    graders.append(score.grader)
        count = len(record.results) or 1
        pass_rates = {
            grader: sum(
                1
                for result in record.results
                if passed(record, result.id, grader)
            )
            / count
            for grader in graders
        }
        rows.append(
            BakeoffRow(
                model=record.model,
                pass_rates=pass_rates,
                cost_per_case=stats.cost_per_case,
                median_ms=stats.median_ms,
                p90_ms=percentile(
                    [result.ms for result in record.results], 90
                ),
                errors=stats.errors,
            )
        )
    return rows


def format_bakeoff(rows: list[BakeoffRow]) -> str:
    graders: list[str] = []
    for row in rows:
        for grader in row.pass_rates:
            if grader not in graders:
                graders.append(grader)
    header = (
        f"| 模型 | {' | '.join(graders)} | "
        "每条花费 | 耗时中位数 | P90 | 出错 |"
    )
    sep = (
        "|---|"
        + "".join("---|" for _ in graders)
        + "---|---|---|---|"
    )
    body = [
        (
            f"| {row.model} | "
            + " | ".join(
                f"{_js_round(row.pass_rates.get(grader, 0) * 100)}%"
                for grader in graders
            )
            + f" | "
            + (
                "—"
                if row.cost_per_case is None
                else f"{row.cost_per_case:.4f} 元"
            )
            + f" | {row.median_ms / 1000:.1f} 秒 | "
            f"{row.p90_ms / 1000:.1f} 秒 | {row.errors} |"
        )
        for row in rows
    ]
    return "\n".join([header, sep, *body])
