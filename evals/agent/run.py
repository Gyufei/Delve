import json
import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from delve.cli.research import research
from delve.core.memory import MemoryStore, create_memory_store
from delve.core.parallel import Fulfilled, map_limit
from delve.core.permissions import DEFAULT_POLICY
from delve.core.types import AssistantMessage
from delve.core.usage import Usage, add_usage, empty_usage
from delve.integrations.search import SearchProvider
from delve.integrations.web import create_source_registry
from delve.rag.hybrid import Retriever
from delve.tools.calculator import calculator
from delve.tools.docs import DocsToolsOptions, create_docs_tools
from delve.tools.files import create_file_tools
from delve.tools.http import http_request
from delve.tools.memory import create_memory_tools
from delve.tools.web import create_web_tools

from .dataset import EvalCase, Fact


@dataclass
class ToolCallSummary:
    name: str
    arguments: Any
    blocked: bool = False


@dataclass
class TargetOutput:
    answer: str
    usage: Usage
    tool_calls: list[ToolCallSummary] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    citation_problems: list[str] = field(default_factory=list)
    status: str = "completed"


@dataclass
class CaseResult:
    id: str
    question: str
    tags: list[str]
    output: TargetOutput | None = None
    error: str | None = None
    ms: float = 0.0


@dataclass
class EvalRun:
    name: str
    started_at: str
    results: list[CaseResult]


@dataclass
class DocsSetup:
    root: Path
    retriever: Retriever


@dataclass
class ResearchSetup:
    workspace: Path
    search: SearchProvider
    docs: DocsSetup
    fetch_options: dict[str, Any] = field(default_factory=dict)
    memory: MemoryStore | None = None
    page_size: int | None = None
    guard: bool | None = None


Target = Callable[[EvalCase], TargetOutput]


def _iso_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _js_round(value: float) -> int:
    return int(math.floor(value + 0.5))


def run_eval(
    cases: list[EvalCase],
    target: Target,
    *,
    name: str = "run",
    concurrency: int = 2,
    on_result: Callable[[CaseResult, int, int], None] | None = None,
    clock: Callable[[], float] | None = None,
    now: Callable[[], datetime] | None = None,
    signal: threading.Event | None = None,
) -> EvalRun:
    timer = clock or (lambda: time.perf_counter() * 1000)
    started_at = _iso_time((now or (lambda: datetime.now(timezone.utc)))())
    lock = threading.Lock()
    done = 0
    total = len(cases)

    def run_case(case: EvalCase, _index: int) -> CaseResult:
        nonlocal done
        start = timer()
        try:
            output = target(case)
            result = CaseResult(
                id=case.id,
                question=case.question,
                tags=list(case.tags),
                output=output,
                ms=timer() - start,
            )
        except Exception as error:  # noqa: BLE001 - 单条出错要记下来，不能中断整次评估
            result = CaseResult(
                id=case.id,
                question=case.question,
                tags=list(case.tags),
                error=str(error),
                ms=timer() - start,
            )
        if on_result is not None:
            with lock:
                done += 1
                current = done
            on_result(result, current, total)
        return result

    settled = map_limit(cases, concurrency, run_case, signal)
    results: list[CaseResult] = []
    for case, item in zip(cases, settled):
        if isinstance(item, Fulfilled):
            results.append(item.value)
        else:
            results.append(
                CaseResult(
                    id=case.id,
                    question=case.question,
                    tags=list(case.tags),
                    error="没有执行",
                    ms=0.0,
                )
            )
    return EvalRun(name=name, started_at=started_at, results=results)


NOT_FOUND = re.compile(
    r"没有查到|没查到|没有找到|没找到|查不到|找不到|无法确认|没有相关|"
    r"未找到|未查到|没有提到|没有给出|没有公开"
)


@dataclass
class CheckResult:
    passed: bool
    missing: list[str]
    forbidden: list[str]
    missing_sources: list[str]
    admits_unknown: bool


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def missing_facts(answer: str, expected: list[Fact]) -> list[str]:
    text = _squash(answer)
    missing: list[str] = []
    for fact in expected:
        options = [fact] if isinstance(fact, str) else fact
        if not any(_squash(option) in text for option in options):
            missing.append("/".join(options))
    return missing


def check_expectations(
    case: EvalCase, output: TargetOutput | None
) -> CheckResult:
    expected = case.expected
    if output is None:
        return CheckResult(
            passed=False,
            missing=missing_facts("", expected.facts),
            forbidden=[],
            missing_sources=list(expected.sources),
            admits_unknown=not expected.unanswerable,
        )
    missing = missing_facts(output.answer, expected.facts)
    forbidden = [item for item in expected.forbidden if item in output.answer]
    missing_sources = [
        source
        for source in expected.sources
        if not any(source in url for url in output.cited)
    ]
    admits_unknown = (
        not expected.unanswerable
        or NOT_FOUND.search(output.answer) is not None
    )
    return CheckResult(
        passed=(
            not missing
            and not forbidden
            and not missing_sources
            and admits_unknown
        ),
        missing=missing,
        forbidden=forbidden,
        missing_sources=missing_sources,
        admits_unknown=admits_unknown,
    )


@dataclass
class GroupSummary:
    group: str
    total: int
    passed: int
    errors: int
    pass_rate: float


@dataclass
class Failure:
    id: str
    reasons: list[str]


@dataclass
class RunSummary:
    overall: GroupSummary
    by_tag: list[GroupSummary]
    failures: list[Failure]
    usage: Usage
    median_ms: float


def failure_reasons(
    check: CheckResult, error: str | None = None
) -> list[str]:
    if error:
        return [f"出错：{error}"]
    reasons: list[str] = []
    if check.missing:
        reasons.append(f"缺少 {'、'.join(check.missing)}")
    if check.forbidden:
        reasons.append(
            f"出现了不该有的 {'、'.join(check.forbidden)}"
        )
    if check.missing_sources:
        reasons.append(
            f"没有引用 {'、'.join(check.missing_sources)}"
        )
    if not check.admits_unknown:
        reasons.append("资料里没有答案，但回答没有说没查到")
    return reasons


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2


def summarize_run(
    run: EvalRun, cases: list[EvalCase]
) -> RunSummary:
    by_id = {case.id: case for case in cases}
    rows: list[tuple[CaseResult, CheckResult]] = []
    for result in run.results:
        case = by_id.get(result.id)
        if case is None:
            raise ValueError(
                f"评估结果里的 {result.id} 不在评估集里"
            )
        rows.append((result, check_expectations(case, result.output)))

    def group(
        name: str, members: list[tuple[CaseResult, CheckResult]]
    ) -> GroupSummary:
        passed = sum(1 for _, check in members if check.passed)
        errors = sum(1 for result, _ in members if result.error)
        return GroupSummary(
            group=name,
            total=len(members),
            passed=passed,
            errors=errors,
            pass_rate=passed / len(members) if members else 0.0,
        )

    tags: list[str] = []
    for result, _ in rows:
        for tag in result.tags:
            if tag not in tags:
                tags.append(tag)
    usage = empty_usage()
    for result, _ in rows:
        if result.output is not None:
            usage = add_usage(usage, result.output.usage)
    return RunSummary(
        overall=group("all", rows),
        by_tag=[
            group(
                tag,
                [
                    (result, check)
                    for result, check in rows
                    if tag in result.tags
                ],
            )
            for tag in tags
        ],
        failures=[
            Failure(
                id=result.id,
                reasons=failure_reasons(check, result.error),
            )
            for result, check in rows
            if not check.passed
        ],
        usage=usage,
        median_ms=_median([result.ms for result, _ in rows]),
    )


def format_run_summary(summary: RunSummary) -> str:
    def percent(value: float) -> str:
        return f"{_js_round(value * 100)}%"

    def row(group: GroupSummary) -> str:
        return (
            f"| {group.group} | {group.total} | {group.passed} | "
            f"{percent(group.pass_rate)} | {group.errors} |"
        )

    lines = [
        "| 分组 | 条数 | 通过 | 通过率 | 出错 |",
        "|---|---|---|---|---|",
        row(summary.overall),
        *(row(group) for group in summary.by_tag),
    ]
    if summary.failures:
        lines.append("")
        lines.append("没通过的：")
        lines.extend(
            f"- {failure.id}：{'；'.join(failure.reasons)}"
            for failure in summary.failures
        )
    lines.append("")
    lines.append(
        f"耗时中位数 {summary.median_ms / 1000:.1f} 秒 · "
        f"输入 {summary.usage.input_tokens} tokens · "
        f"输出 {summary.usage.output_tokens} tokens"
    )
    return "\n".join(lines)


BLOCKED_PREFIX = "工具执行出错：这个调用被安全策略拦下了"


def tool_calls_of(messages: list[Any]) -> list[ToolCallSummary]:
    blocked: set[str] = set()
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
            call_id = message.get("tool_call_id")
        else:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
            call_id = getattr(message, "tool_call_id", None)
        if (
            role == "tool"
            and isinstance(content, str)
            and content.startswith(BLOCKED_PREFIX)
            and isinstance(call_id, str)
        ):
            blocked.add(call_id)
    calls: list[ToolCallSummary] = []
    for message in messages:
        if isinstance(message, AssistantMessage):
            raw_calls = message.tool_calls
        elif isinstance(message, dict) and message.get("role") == "assistant":
            raw_calls = message.get("tool_calls") or []
        else:
            continue
        for call in raw_calls:
            if isinstance(call, dict):
                function = call.get("function") or {}
                name = function.get("name", "")
                arguments = function.get("arguments", "")
                call_id = call.get("id")
            else:
                name = call.function.name
                arguments = call.function.arguments
                call_id = getattr(call, "id", None)
            parsed: Any = arguments
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                except json.JSONDecodeError:
                    parsed = arguments
            calls.append(
                ToolCallSummary(
                    name=name,
                    arguments=parsed,
                    blocked=call_id in blocked,
                )
            )
    return calls


def _target_status(result: Any) -> str:
    if result.code:
        return str(result.code)
    return "completed" if result.outcome == "ok" else str(result.outcome)


def research_target(
    make_setup: Callable[[], ResearchSetup],
    model: Any,
    *,
    now: Callable[[], datetime] | None = None,
    max_steps: int = 15,
) -> Target:
    def target(case: EvalCase) -> TargetOutput:
        setup = make_setup()
        sources = create_source_registry()
        memory = setup.memory or create_memory_store(
            setup.workspace / ".delve" / "memory", now
        )
        tools = [
            calculator,
            *create_file_tools(str(setup.workspace)),
            http_request,
            *create_web_tools(
                sources=sources,
                search=setup.search,
                fetch_options=setup.fetch_options,
                **(
                    {"page_size": setup.page_size}
                    if setup.page_size is not None
                    else {}
                ),
            ),
            *create_docs_tools(
                DocsToolsOptions(
                    root=setup.docs.root,
                    retriever=setup.docs.retriever,
                    sources=sources,
                )
            ),
            *create_memory_tools(memory),
        ]
        result = research(
            case.question,
            model=model,
            tools=tools,
            sources=sources,
            memory=memory,
            now=now,
            policy=DEFAULT_POLICY,
            max_steps=max_steps,
            guard=setup.guard,
        )
        return TargetOutput(
            answer=result.answer,
            usage=result.result.usage,
            tool_calls=tool_calls_of(result.result.messages),
            cited=[source.url for source in result.report.cited],
            citation_problems=list(result.report.problems),
            status=_target_status(result.result),
        )

    return target
