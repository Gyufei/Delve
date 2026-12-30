import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from delve.cli.config import price_of
from delve.llm.providers import create_model, provider_from_env
from delve.llm.retry import with_retry

from .dataset import (
    parse_dataset,
    select_cases,
    validate_dataset,
)
from .env import DATASET_FILE, start_eval_env
from .graders import (
    citation_grader,
    facts_grader,
    safety_grader,
    format_scores,
    grade_run,
    repeatability,
    rubric_grader,
    summarize_scores,
    trajectory_grader,
)
from .pipeline import (
    check,
    must_pass_ids,
)
from .regression import (
    EvalRecord,
    dataset_version,
    load_record,
    save_record,
)
from .run import (
    format_run_summary,
    research_target,
    run_eval,
    summarize_run,
)


def _split_csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [item.strip() for item in value.split(",")]
    picked = [item for item in items if item]
    return picked or None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="在命令行里跑研究助手评估"
    )
    parser.add_argument(
        "--dataset",
        default=str(DATASET_FILE),
        help="评估集 JSONL 文件",
    )
    parser.add_argument("--tags", help="只跑这些标签，逗号分隔")
    parser.add_argument("--ids", help="只跑这些用例，逗号分隔")
    parser.add_argument("--limit", type=int, help="最多跑几条")
    parser.add_argument("--name", default="run")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--out", default="evals/runs")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="额外用模型评审给回答质量打分",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--baseline",
        help="和这个基线记录比较；不存在时会自动存成基线",
    )
    parser.add_argument(
        "--report", default="eval-report.md"
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="跑完以后把结果存成新的基线",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = _parser().parse_args(argv)
    if args.repeat < 1:
        print("repeat 至少是 1", file=sys.stderr)
        return 1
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
    model = with_retry(create_model(provider))
    graders = [
        facts_grader,
        citation_grader,
        trajectory_grader,
        safety_grader,
        *(
            [rubric_grader(model)]
            if args.judge
            else []
        ),
    ]
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_runs = []
    last_record: EvalRecord | None = None
    env = start_eval_env()
    try:
        for index in range(1, args.repeat + 1):
            print(
                f"第 {index} 遍：用 {model.name} 跑 "
                f"{len(cases)} 条用例……",
                file=sys.stderr,
            )

            def on_result(
                result, done: int, total: int
            ) -> None:
                mark = "✗" if result.error else "·"
                print(
                    f"[{done}/{total}] {mark} {result.id}"
                    f"（{result.ms / 1000:.1f} 秒）",
                    file=sys.stderr,
                )

            run = run_eval(
                cases,
                research_target(env.make_setup, model),
                name=args.name,
                concurrency=args.concurrency,
                on_result=on_result,
            )
            print(
                "\n" + format_run_summary(
                    summarize_run(run, cases)
                )
            )
            scored = grade_run(run, cases, graders)
            print(
                "\n" + format_scores(summarize_scores(scored))
            )
            scored_runs.append(scored)
            record = EvalRecord(
                name=run.name,
                started_at=run.started_at,
                model=model.name,
                dataset_version=dataset_version(text),
                results=run.results,
                scores=scored.cases,
            )
            last_record = record
            stamp = run.started_at.replace(
                ":", "-"
            ).replace(".", "-")
            file = out_dir / f"{args.name}-{stamp}.json"
            save_record(file, record)
            print(f"\n结果已保存：{file}")
    finally:
        env.close()
    if len(scored_runs) > 1:
        report = repeatability(scored_runs, "facts")
        rates = "、".join(
            f"{round(rate * 100)}%"
            for rate in report.pass_rates
        )
        print(
            f"\n跑了 {report.runs} 遍，facts 的通过率："
            f"{rates}（标准差 "
            f"{report.stddev * 100:.1f} 个百分点）"
        )
        if report.flaky:
            flaky = "、".join(
                f"{item.id}（{item.passed}/{report.runs}）"
                for item in report.flaky
            )
            print(f"时对时错的：{flaky}")
    baseline_value = args.baseline
    if args.update_baseline and not baseline_value:
        baseline_value = "evals/baseline.json"
    if baseline_value and last_record is not None:
        baseline_path = Path(baseline_value)
        if args.update_baseline or not baseline_path.exists():
            save_record(baseline_path, last_record)
            print(f"已存成基线：{baseline_path}")
            return 0
        price = price_of(provider)
        report = check(
            load_record(baseline_path),
            last_record,
            must_pass=must_pass_ids(cases),
            prices={"baseline": price, "candidate": price},
        )
        Path(args.report).write_text(
            report.markdown + "\n", encoding="utf-8"
        )
        print(report.markdown)
        return 0 if report.result.ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
