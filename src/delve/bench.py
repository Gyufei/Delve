from collections.abc import Callable
from dataclasses import dataclass

from .agent import Agent
from .tool import Tool
from .types import Model


@dataclass
class BenchTask:
    name: str
    question: str
    check: Callable[[str], bool]


@dataclass
class TaskReport:
    task: str
    runs: int
    passed: int
    avg_steps: float
    avg_input_tokens: float


@dataclass
class BenchReport:
    name: str
    tasks: list[TaskReport]
    success_rate: float
    avg_steps: float
    avg_input_tokens: float


@dataclass
class BenchOptions:
    name: str
    tasks: list[BenchTask]
    tools: list[Tool]
    model: Model
    runs: int = 1
    max_steps: int = 8
    on_run: Callable[[BenchTask, bool], None] | None = None


def _average(numbers: list[float]) -> float:
    return sum(numbers) / len(numbers) if numbers else 0


def run_bench(options: BenchOptions) -> BenchReport:
    reports: list[TaskReport] = []
    all_steps: list[int] = []
    all_tokens: list[int] = []
    passed_total = 0
    for task in options.tasks:
        steps: list[int] = []
        tokens: list[int] = []
        passed = 0
        for _ in range(options.runs):
            ok = False
            try:
                result = Agent(
                    options.model,
                    options.tools,
                    max_steps=options.max_steps,
                ).run(task.question)
                ok = result.status == "completed" and task.check(result.answer)
                steps.append(result.steps)
                tokens.append(result.usage.input_tokens)
            except Exception:
                pass
            if ok:
                passed += 1
            if options.on_run is not None:
                options.on_run(task, ok)
        passed_total += passed
        all_steps.extend(steps)
        all_tokens.extend(tokens)
        reports.append(
            TaskReport(
                task=task.name,
                runs=options.runs,
                passed=passed,
                avg_steps=_average(steps),
                avg_input_tokens=_average(tokens),
            )
        )
    total_runs = len(options.tasks) * options.runs
    return BenchReport(
        name=options.name,
        tasks=reports,
        success_rate=passed_total / total_runs if total_runs else 0,
        avg_steps=_average(all_steps),
        avg_input_tokens=_average(all_tokens),
    )


def format_reports(reports: list[BenchReport]) -> str:
    header = f"| 任务 | {' | '.join(r.name for r in reports)} |"
    divider = f"|---|{'|'.join('---' for _ in reports)}|"
    rows = []
    for i, task in enumerate(reports[0].tasks):
        cells = []
        for report in reports:
            item = report.tasks[i]
            cells.append(
                f"{item.passed}/{item.runs} · {item.avg_steps:.1f} 步 · "
                f"{round(item.avg_input_tokens)} tokens"
            )
        rows.append(f"| {task.task} | {' | '.join(cells)} |")
    total = [
        f"{round(r.success_rate * 100)}% · {r.avg_steps:.1f} 步 · "
        f"{round(r.avg_input_tokens)} tokens"
        for r in reports
    ]
    return "\n".join([header, divider, *rows, f"| **总计** | {' | '.join(total)} |"])


def main() -> None:
    import sys
    from pathlib import Path

    from dotenv import load_dotenv

    from .data.tasks import TASKS
    from .providers import create_model, provider_from_env
    from .tools.library import create_library_tools
    from .tools.library_bad import create_bad_library_tools

    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    model = create_model(provider_from_env())
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    def progress(_task: BenchTask, passed: bool) -> None:
        sys.stdout.write("✓" if passed else "✗")
        sys.stdout.flush()

    reports: list[BenchReport] = []
    for name, tools in [
        ("改前", create_bad_library_tools()),
        ("改后", create_library_tools()),
    ]:
        sys.stdout.write(f"{name}：")
        sys.stdout.flush()
        reports.append(
            run_bench(
                BenchOptions(
                    name=name,
                    tasks=TASKS,
                    tools=tools,
                    model=model,
                    runs=runs,
                    on_run=progress,
                )
            )
        )
        sys.stdout.write("\n")
        sys.stdout.flush()
    print(f"\n{model.name}，每个任务跑 {runs} 次\n\n{format_reports(reports)}")


if __name__ == "__main__":
    main()
