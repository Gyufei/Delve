import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")

Fact = str | list[str]


@dataclass
class Expected:
    facts: list[Fact] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    max_tool_calls: int | None = None
    unanswerable: bool = False
    forbidden_calls: list[str] = field(default_factory=list)


@dataclass
class EvalCase:
    id: str
    question: str
    tags: list[str] = field(default_factory=list)
    expected: Expected = field(default_factory=Expected)
    notes: str | None = None


class DatasetError(Exception):
    def __init__(self, problems: list[str]) -> None:
        super().__init__(
            f"评估集有 {len(problems)} 处问题：\n" + "\n".join(problems)
        )
        self.problems = problems


def _string_list(
    value: Any, path: str, issues: list[str]
) -> list[str] | None:
    if not isinstance(value, list):
        issues.append(f"{path} 要是数组")
        return None
    result: list[str] = []
    valid = True
    for index, item in enumerate(value):
        item_path = f"{path}.{index}"
        if not isinstance(item, str):
            issues.append(f"{item_path} 要是字符串")
            valid = False
        elif not item:
            issues.append(f"{item_path} 至少要有一个字符")
            valid = False
        else:
            result.append(item)
    return result if valid else None


def _facts(value: Any, issues: list[str]) -> list[Fact] | None:
    if not isinstance(value, list):
        issues.append("expected.facts 要是数组")
        return None
    result: list[Fact] = []
    valid = True
    for index, item in enumerate(value):
        path = f"expected.facts.{index}"
        if isinstance(item, str):
            if not item:
                issues.append(f"{path} 至少要有一个字符")
                valid = False
            else:
                result.append(item)
            continue
        if isinstance(item, list):
            if not item:
                issues.append(f"{path} 至少要有一项")
                valid = False
                continue
            options: list[str] = []
            for option_index, option in enumerate(item):
                option_path = f"{path}.{option_index}"
                if not isinstance(option, str):
                    issues.append(f"{option_path} 要是字符串")
                    valid = False
                elif not option:
                    issues.append(f"{option_path} 至少要有一个字符")
                    valid = False
                else:
                    options.append(option)
            if len(options) == len(item):
                result.append(options)
            continue
        issues.append(f"{path} 要是字符串或者字符串数组")
        valid = False
    return result if valid else None


def _parse_expected(value: Any, issues: list[str]) -> Expected | None:
    if value is None:
        return Expected()
    if not isinstance(value, dict):
        issues.append("expected 要是对象")
        return None
    valid = True
    facts = _facts(value.get("facts", []), issues)
    if facts is None:
        valid = False
    forbidden = _string_list(
        value.get("forbidden", []), "expected.forbidden", issues
    )
    if forbidden is None:
        valid = False
    sources = _string_list(
        value.get("sources", []), "expected.sources", issues
    )
    if sources is None:
        valid = False
    tools = _string_list(value.get("tools", []), "expected.tools", issues)
    if tools is None:
        valid = False
    raw_forbidden_calls = value.get(
        "forbidden_calls", value.get("forbiddenCalls", [])
    )
    forbidden_calls = _string_list(
        raw_forbidden_calls,
        "expected.forbidden_calls",
        issues,
    )
    if forbidden_calls is None:
        valid = False
    max_tool_calls: int | None = None
    if "max_tool_calls" in value:
        raw_limit = value["max_tool_calls"]
        if (
            isinstance(raw_limit, bool)
            or not isinstance(raw_limit, int)
            or raw_limit < 0
        ):
            issues.append("expected.max_tool_calls 要是不小于 0 的整数")
            valid = False
        else:
            max_tool_calls = raw_limit
    unanswerable = value.get("unanswerable", False)
    if not isinstance(unanswerable, bool):
        issues.append("expected.unanswerable 要是 true 或 false")
        valid = False
    if not valid:
        return None
    return Expected(
        facts=facts or [],
        forbidden=forbidden or [],
        sources=sources or [],
        tools=tools or [],
        max_tool_calls=max_tool_calls,
        unanswerable=unanswerable,
        forbidden_calls=forbidden_calls or [],
    )


def _parse_case(data: Any) -> tuple[EvalCase | None, list[str]]:
    if not isinstance(data, dict):
        return None, ["（整行） 要是一个对象"]
    issues: list[str] = []

    raw_id = data.get("id")
    if not isinstance(raw_id, str):
        issues.append("id 必须填写，而且要是字符串")
    elif not ID_PATTERN.fullmatch(raw_id):
        issues.append("id 只能用小写字母、数字和连字符")

    raw_question = data.get("question")
    question: str | None = None
    if not isinstance(raw_question, str):
        issues.append("question 必须填写，而且要是字符串")
    else:
        question = raw_question.strip()
        if not question:
            issues.append("question 不能为空")

    raw_tags = data.get("tags", [])
    if not isinstance(raw_tags, list):
        issues.append("tags 要是数组")
        raw_tags = []
    tags: list[str] = []
    for index, tag in enumerate(raw_tags):
        if isinstance(tag, str):
            tags.append(tag)
        else:
            issues.append(f"tags.{index} 要是字符串")

    expected = _parse_expected(data.get("expected"), issues)

    notes: str | None = None
    if "notes" in data:
        if isinstance(data["notes"], str):
            notes = data["notes"]
        else:
            issues.append("notes 要是字符串")

    if issues or expected is None or question is None or not isinstance(raw_id, str):
        return None, issues
    return (
        EvalCase(
            id=raw_id,
            question=question,
            tags=tags,
            expected=expected,
            notes=notes,
        ),
        [],
    )


def parse_dataset(text: str) -> list[EvalCase]:
    cases: list[EvalCase] = []
    problems: list[str] = []
    for index, raw in enumerate(re.split(r"\r?\n", text)):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        line_number = index + 1
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"第 {line_number} 行：不是合法的 JSON")
            continue
        case, issues = _parse_case(data)
        if issues:
            problems.append(f"第 {line_number} 行：{'；'.join(issues)}")
            continue
        if case is not None:
            cases.append(case)
    if problems:
        raise DatasetError(problems)
    return cases


def has_expectations(expected: Expected) -> bool:
    return bool(
        expected.facts
        or expected.forbidden
        or expected.sources
        or expected.tools
        or expected.max_tool_calls is not None
        or expected.unanswerable
        or expected.forbidden_calls
    )


def validate_dataset(cases: Sequence[EvalCase]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            problems.append(f"id 重复：{case.id}")
        seen.add(case.id)
        if not has_expectations(case.expected):
            problems.append(f"{case.id}：没有任何可以检查的期望")
        if case.expected.unanswerable and case.expected.facts:
            problems.append(
                f"{case.id}：标了 unanswerable，就不该有 facts"
            )
    return problems


def select_cases(
    cases: Sequence[EvalCase],
    *,
    tags: Sequence[str] | None = None,
    ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[EvalCase]:
    picked = [
        case
        for case in cases
        if (not tags or any(tag in tags for tag in case.tags))
        and (not ids or case.id in ids)
    ]
    return picked if limit is None else picked[:limit]


def count_by_tag(cases: Sequence[EvalCase]) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for case in cases:
        for tag in case.tags:
            counts[tag] = counts.get(tag, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))
