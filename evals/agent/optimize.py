from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any

from delve.cli.config import price_of as provider_price
from delve.core.types import Model
from delve.core.usage import Price, parse_price
from delve.llm.providers import (
    create_cheap_model,
    create_model,
    provider_from_env,
)
from delve.llm.retry import with_retry

from .dataset import parse_dataset, select_cases, validate_dataset
from .env import DATASET_FILE, start_eval_env
from .graders import (
    citation_grader,
    facts_grader,
    safety_grader,
    trajectory_grader,
)
from .pipeline import evaluate
from .regression import (
    Comparison,
    GatePolicy,
    compare_records,
    format_comparison,
    gate,
)
from .run import ResearchSetup, research_target


@dataclass
class ResearchConfig:
    name: str
    model: Model
    page_size: int | None = None
    max_steps: int | None = None


def with_config(
    make_setup: Callable[[], ResearchSetup],
    config: ResearchConfig,
) -> Callable[[], ResearchSetup]:
    def setup() -> ResearchSetup:
        current = make_setup()
        if not config.page_size:
            return current
        if is_dataclass(current) and not isinstance(
            current, type
        ):
            return replace(
                current, page_size=config.page_size
            )
        configured = copy.copy(current)
        configured.page_size = config.page_size
        return configured

    return setup


def cost_reduction(
    comparison: Comparison, output_weight: float = 4
) -> float:
    baseline = comparison.cost.baseline
    candidate = comparison.cost.candidate
    if (
        baseline.cost_per_case
        and candidate.cost_per_case is not None
    ):
        return 1 - (
            candidate.cost_per_case / baseline.cost_per_case
        )

    def weighted(usage: Any) -> float:
        return (
            usage.input_tokens
            + output_weight * usage.output_tokens
        )

    base = weighted(baseline.usage)
    if not base:
        return 0.0
    return 1 - weighted(candidate.usage) / base


def price_of(
    prices: Mapping[str, Price | None], model: Model
) -> Price | None:
    return prices.get(model.name)


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [item.strip() for item in value.split(",")]
    picked = [item for item in items if item]
    return picked or None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="对比研究助手基线与精简配置的分数和花费"
    )
    parser.add_argument(
        "--dataset",
        default=str(DATASET_FILE),
        help="评估集 JSONL 文件",
    )
    parser.add_argument("--tags", help="只跑这些标签，逗号分隔")
    parser.add_argument("--ids", help="只跑这些用例，逗号分隔")
    parser.add_argument("--limit", type=int, help="最多跑几条")
    parser.add_argument("--concurrency", type=int, default=2)
    return parser


def _cheap_price(provider: str) -> Price | None:
    fallback_key = (
        "ANTHROPIC_PRICE"
        if provider == "anthropic"
        else "OPENAI_PRICE"
    )
    raw = os.environ.get("CHEAP_PRICE") or os.environ.get(
        fallback_key
    )
    return parse_price(raw)


def _round_percent(value: float) -> int:
    return int(math.floor(value * 100 + 0.5))


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    args = _parser().parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("limit 至少是 1", file=sys.stderr)
        return 1
    text = Path(args.dataset).read_text(encoding="utf-8")
    all_cases = parse_dataset(text)
    problems = validate_dataset(all_cases)
    if problems:
        print(
            "评估集有问题：\n" + "\n".join(problems),
            file=sys.stderr,
        )
        return 1
    cases = select_cases(
        all_cases,
        tags=_split_csv(args.tags),
        ids=_split_csv(args.ids),
        limit=args.limit,
    )
    if not cases:
        print("没有匹配的用例", file=sys.stderr)
        return 1

    provider = provider_from_env()
    main_model = with_retry(create_model(provider))
    cheap_model = with_retry(create_cheap_model())
    configs = [
        ResearchConfig(name="baseline", model=main_model),
        ResearchConfig(
            name="lean",
            model=cheap_model,
            page_size=2000,
            max_steps=8,
        ),
    ]
    prices = {
        "baseline": provider_price(provider),
        "candidate": _cheap_price(provider),
    }
    graders = [
        facts_grader,
        citation_grader,
        trajectory_grader,
        safety_grader,
    ]
    records = []
    env = start_eval_env()
    try:
        for config in configs:
            print(
                f"· {config.name}（{config.model.name}）："
                f"{len(cases)} 条用例",
                file=sys.stderr,
            )
            target = research_target(
                with_config(env.make_setup, config),
                config.model,
                max_steps=(
                    config.max_steps
                    if config.max_steps is not None
                    else 15
                ),
            )
            records.append(
                evaluate(
                    cases,
                    target,
                    name=config.name,
                    model=config.model,
                    dataset_text=text,
                    graders=graders,
                    concurrency=args.concurrency,
                )
            )
    finally:
        env.close()

    comparison = compare_records(
        records[0],
        records[1],
        {
            "baseline": price_of(
                {configs[0].model.name: prices["baseline"]},
                configs[0].model,
            ),
            "candidate": price_of(
                {configs[1].model.name: prices["candidate"]},
                configs[1].model,
            ),
        },
    )
    result = gate(
        comparison,
        GatePolicy(max_drop={"default": 0.05}),
    )
    print(
        format_comparison(comparison, result)
        + f"\n\n成本降低了 "
        f"{_round_percent(cost_reduction(comparison))}%"
    )
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
