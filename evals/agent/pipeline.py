from dataclasses import dataclass
from typing import Any

from delve.core.types import Model
from delve.core.usage import Price

from .dataset import EvalCase
from .graders import Grader, grade_run
from .regression import (
    Comparison,
    EvalRecord,
    GatePolicy,
    GateResult,
    compare_records,
    dataset_version,
    format_comparison,
    gate,
)
from .run import Target, run_eval

MUST_PASS_TAG = "must-pass"

DEFAULT_POLICY = GatePolicy(
    max_drop={"default": 0.05, "quality": 0.1},
    max_cost_increase=0.2,
)


def must_pass_ids(cases: list[EvalCase]) -> list[str]:
    return [
        case.id
        for case in cases
        if MUST_PASS_TAG in case.tags
    ]


def evaluate(
    cases: list[EvalCase],
    target: Target,
    *,
    name: str,
    model: Model,
    dataset_text: str,
    graders: list[Grader],
    commit: str | None = None,
    concurrency: int = 2,
    on_result: Any = None,
    clock: Any = None,
    now: Any = None,
    signal: Any = None,
) -> EvalRecord:
    run = run_eval(
        cases,
        target,
        name=name,
        concurrency=concurrency,
        on_result=on_result,
        clock=clock,
        now=now,
        signal=signal,
    )
    scored = grade_run(
        run,
        cases,
        graders,
        signal=signal,
    )
    return EvalRecord(
        name=name,
        started_at=run.started_at,
        model=model.name,
        dataset_version=dataset_version(dataset_text),
        commit=commit,
        results=run.results,
        scores=scored.cases,
    )


@dataclass
class CheckReport:
    comparison: Comparison
    result: GateResult
    markdown: str


def check(
    baseline: EvalRecord,
    candidate: EvalRecord,
    *,
    policy: GatePolicy | None = None,
    must_pass: list[str] | None = None,
    prices: dict[str, Price | None] | None = None,
) -> CheckReport:
    base = policy if policy is not None else DEFAULT_POLICY
    merged = GatePolicy(
        max_drop=(
            dict(base.max_drop)
            if base.max_drop is not None
            else None
        ),
        max_regressions=base.max_regressions,
        must_pass=[
            *base.must_pass,
            *(must_pass or []),
        ],
        max_cost_increase=base.max_cost_increase,
    )
    comparison = compare_records(baseline, candidate, prices)
    result = gate(comparison, merged)
    return CheckReport(
        comparison=comparison,
        result=result,
        markdown=format_comparison(comparison, result),
    )
