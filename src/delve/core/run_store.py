import json
import os
import re
import secrets
import string
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .agent import Agent, AgentResult, PausedRun, Resolution, resume_agent
from .clock import format_timestamp, to_utc
from .permissions import DEFAULT_POLICY, PermissionPolicy, describe_risk
from .prompts import SYSTEM_PROMPT
from .tool import Interrupt, Tool
from .types import Model

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class SavedRun:
    id: str
    question: str
    created: str
    updated: str
    paused: PausedRun
    grants: list[str]


@dataclass
class WaitingItem:
    call_id: str
    kind: str
    description: str


def describe_interrupt(interrupt: Interrupt) -> str:
    if interrupt.kind == "input":
        options = (
            f"（可选：{' / '.join(interrupt.options)}）"
            if interrupt.options
            else ""
        )
        return f"回答问题：{interrupt.question}{options}"
    text = json.dumps(
        interrupt.input, ensure_ascii=False, separators=(",", ":")
    )
    if len(text) > 200:
        text = f"{text[:200]}……"
    return (
        f"批准执行 {interrupt.tool}（{describe_risk(interrupt.risk)}）：{text}"
    )


def waiting_of(paused: PausedRun) -> list[WaitingItem]:
    items: list[WaitingItem] = []
    for item in paused.calls:
        if item.interrupt is not None:
            items.append(
                WaitingItem(
                    call_id=item.call.id,
                    kind=item.interrupt.kind,
                    description=describe_interrupt(item.interrupt),
                )
            )
    return items


def new_run_id(now: datetime | None = None) -> str:
    current = to_utc(now or datetime.now().astimezone())
    stamp = current.strftime("%Y%m%dT%H%M%S")
    suffix = "".join(
        secrets.choice(string.ascii_lowercase + string.digits) for _ in range(4)
    )
    return f"run-{stamp}-{suffix}"


class RunStore:
    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.dir = str(directory)

    def _file(self, run_id: str) -> Path:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(f"运行的 id 不合法：{run_id}")
        return Path(self.dir) / f"{run_id}.json"

    def save(self, run: SavedRun) -> None:
        path = self._file(run.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "id": run.id,
            "question": run.question,
            "created": run.created,
            "updated": run.updated,
            "paused": run.paused.model_dump(mode="json"),
            "grants": list(run.grants),
        }
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, path)

    def load(self, run_id: str) -> SavedRun:
        path = self._file(run_id)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise RuntimeError(f"没有这次运行：{run_id}") from error
        try:
            data = json.loads(text)
            return SavedRun(
                id=str(data["id"]),
                question=str(data["question"]),
                created=str(data["created"]),
                updated=str(data["updated"]),
                paused=PausedRun.model_validate(data["paused"]),
                grants=[str(item) for item in (data.get("grants") or [])],
            )
        except (
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise RuntimeError(f"运行 {run_id} 的文件坏了：{error}") from error

    def list(self) -> list[SavedRun]:
        directory = Path(self.dir)
        try:
            paths = [
                path
                for path in directory.iterdir()
                if path.name.endswith(".json") and path.is_file()
            ]
        except FileNotFoundError:
            return []
        runs: list[SavedRun] = []
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                runs.append(
                    SavedRun(
                        id=str(data["id"]),
                        question=str(data["question"]),
                        created=str(data["created"]),
                        updated=str(data["updated"]),
                        paused=PausedRun.model_validate(data["paused"]),
                        grants=[
                            str(item) for item in (data.get("grants") or [])
                        ],
                    )
                )
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ):
                continue
        runs.sort(key=lambda run: run.updated, reverse=True)
        return runs

    def remove(self, run_id: str) -> None:
        self._file(run_id).unlink(missing_ok=True)


def create_run_store(directory: str | os.PathLike[str]) -> RunStore:
    return RunStore(directory)


@dataclass
class ResumableOptions:
    store: RunStore
    model: Model
    tools: list[Tool]
    system_prompt: str = SYSTEM_PROMPT
    max_steps: int = 10
    policy: PermissionPolicy = field(default_factory=lambda: DEFAULT_POLICY)
    grants: set[str] | None = None
    now: Callable[[], datetime] | None = None


@dataclass
class ResumableResult:
    id: str
    result: AgentResult
    waiting: list[WaitingItem]


def _make_agent(options: ResumableOptions, grants: set[str]) -> Agent:
    return Agent(
        options.model,
        options.tools,
        system_prompt=options.system_prompt,
        max_steps=options.max_steps,
        policy=options.policy,
        grants=grants,
        pausable=True,
    )


def _checkpoint(
    run_id: str,
    question: str,
    created: str,
    grants: set[str],
    result: AgentResult,
    options: ResumableOptions,
) -> ResumableResult:
    if result.paused is None:
        options.store.remove(run_id)
        return ResumableResult(id=run_id, result=result, waiting=[])
    now_fn = options.now or (lambda: datetime.now().astimezone())
    options.store.save(
        SavedRun(
            id=run_id,
            question=question,
            created=created,
            updated=format_timestamp(now_fn()),
            paused=result.paused,
            grants=list(grants),
        )
    )
    return ResumableResult(
        id=run_id,
        result=result,
        waiting=waiting_of(result.paused),
    )


def run_resumable(
    question: str, options: ResumableOptions
) -> ResumableResult:
    grants = options.grants if options.grants is not None else set()
    now_fn = options.now or (lambda: datetime.now().astimezone())
    current = now_fn()
    run_id = new_run_id(current)
    created = format_timestamp(current)
    result = _make_agent(options, grants).run(question)
    return _checkpoint(run_id, question, created, grants, result, options)


def resume_run(
    run_id: str,
    resolutions: dict[str, Resolution],
    options: ResumableOptions,
) -> ResumableResult:
    saved = options.store.load(run_id)
    grants = set(saved.grants)
    if options.grants is not None:
        grants |= options.grants
    result = resume_agent(
        saved.paused, resolutions, _make_agent(options, grants)
    )
    return _checkpoint(
        saved.id, saved.question, saved.created, grants, result, options
    )
