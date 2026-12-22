from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from .clock import format_timestamp, parse_timestamp, to_utc
from .context import DynamicSection

MEMORY_TYPES = ("user", "feedback", "project", "reference")
MemoryType = Literal["user", "feedback", "project", "reference"]

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "API Key",
        re.compile(r"(?<![A-Za-z0-9_])(sk|tvly|ghp|gho|xox[bp])[-_][A-Za-z0-9_-]{16,}"),
    ),
    (
        "AWS 密钥",
        re.compile(r"(?<![A-Za-z0-9_])AKIA[0-9A-Z]{16}(?![A-Za-z0-9_])"),
    ),
    (
        "令牌",
        re.compile(
            r"(?<![A-Za-z0-9_])Bearer\s+[A-Za-z0-9._~+/-]{16,}", re.IGNORECASE
        ),
    ),
    ("私钥", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("身份证号", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    ("银行卡号", re.compile(r"(?<!\d)\d{16,19}(?![\dXx])")),
    ("手机号", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
]

NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MEMORY_FILE_PATTERN = re.compile(r"^---\n([\s\S]*?)\n---\n\n?([\s\S]*)\Z")
MAX_MEMORY_CHARS = 500


@dataclass
class Memory:
    name: str
    type: MemoryType
    content: str
    created: str
    updated: str
    expires: str | None = None


@dataclass
class RememberResult:
    memory: Memory
    updated: bool


def find_secrets(text: str) -> list[str]:
    return [name for name, pattern in SECRET_PATTERNS if pattern.search(text)]


def serialize_memory(memory: Memory) -> str:
    meta = [
        f"type: {memory.type}",
        f"created: {memory.created}",
        f"updated: {memory.updated}",
    ]
    if memory.expires:
        meta.append(f"expires: {memory.expires}")
    metadata = "\n".join(meta)
    return f"---\n{metadata}\n---\n\n{memory.content}\n"


def parse_memory(name: str, text: str) -> Memory | None:
    match = MEMORY_FILE_PATTERN.match(text)
    if match is None:
        return None
    meta: dict[str, str] = {}
    for line in match.group(1).split("\n"):
        key, separator, value = line.partition(":")
        if separator:
            meta[key.strip()] = value.strip()
    if (
        meta.get("type") not in MEMORY_TYPES
        or not meta.get("created")
        or not meta.get("updated")
    ):
        return None
    return Memory(
        name=name,
        type=meta["type"],  # type: ignore[arg-type]
        content=match.group(2).strip(),
        created=meta["created"],
        updated=meta["updated"],
        expires=meta.get("expires") or None,
    )


class MemoryStore:
    def __init__(
        self,
        directory: str | os.PathLike[str],
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.dir = str(directory)
        self._now = now or (lambda: datetime.now().astimezone())

    def _file(self, name: str) -> Path:
        return Path(self.dir) / f"{name}.md"

    def _current_time(self) -> datetime:
        return to_utc(self._now())

    def _write_index(self, memories: list[Memory]) -> None:
        directory = Path(self.dir)
        directory.mkdir(parents=True, exist_ok=True)
        lines = [
            f"- [{memory.name}]({memory.name}.md)（{memory.type}）"
            f"{(memory.content.splitlines() or [''])[0][:80]}"
            for memory in memories
        ]
        body = "\n".join(lines)
        (directory / "MEMORY.md").write_text(
            f"# 记忆\n\n{body}\n", encoding="utf-8"
        )

    def list(self) -> list[Memory]:
        directory = Path(self.dir)
        try:
            files = [
                path
                for path in directory.iterdir()
                if path.name.endswith(".md") and path.name != "MEMORY.md"
            ]
        except FileNotFoundError:
            return []
        memories: list[Memory] = []
        expired = False
        current = self._current_time()
        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            memory = parse_memory(path.name[:-3], text)
            if memory is None:
                continue
            if memory.expires:
                expires_at = parse_timestamp(memory.expires)
                if expires_at is not None and expires_at <= current:
                    path.unlink(missing_ok=True)
                    expired = True
                    continue
            memories.append(memory)
        memories.sort(key=lambda memory: memory.name)
        memories.sort(key=lambda memory: memory.updated, reverse=True)
        if expired:
            self._write_index(memories)
        return memories

    def remember(
        self,
        name: str,
        type: MemoryType,
        content: str,
        ttl_days: int | None = None,
    ) -> RememberResult:
        if not NAME_PATTERN.fullmatch(name):
            raise ValueError(
                f"记忆的名字「{name}」不行：只能用小写字母、数字和短横线，"
                "比如 prefers-short-answers"
            )
        if type not in MEMORY_TYPES:
            raise ValueError(f"记忆的类型只能是 {'、'.join(MEMORY_TYPES)}")
        text = content.strip()
        if not text:
            raise ValueError("记忆的内容是空的")
        if len(text) > MAX_MEMORY_CHARS:
            raise ValueError(
                f"记忆太长了（{len(text)} 个字符，最多 {MAX_MEMORY_CHARS}）。"
                "只记要点；长的内容写进文件，记忆里只记文件在哪"
            )
        secrets = find_secrets(text)
        if secrets:
            raise ValueError(
                f"内容里像是有{'、'.join(secrets)}，这类敏感信息不能写进记忆。"
                "告诉用户你没有记下它，建议用户自己妥善保管"
            )
        memories = self.list()
        existing = next((memory for memory in memories if memory.name == name), None)
        current = self._current_time()
        timestamp = format_timestamp(current)
        memory = Memory(
            name=name,
            type=type,
            content=text,
            created=existing.created if existing is not None else timestamp,
            updated=timestamp,
            expires=(
                format_timestamp(current + timedelta(days=ttl_days))
                if ttl_days
                else None
            ),
        )
        Path(self.dir).mkdir(parents=True, exist_ok=True)
        self._file(name).write_text(serialize_memory(memory), encoding="utf-8")
        self._write_index(
            [memory, *[item for item in memories if item.name != name]]
        )
        return RememberResult(memory=memory, updated=existing is not None)

    def forget(self, name: str) -> bool:
        memories = self.list()
        if not any(memory.name == name for memory in memories):
            return False
        self._file(name).unlink(missing_ok=True)
        self._write_index([memory for memory in memories if memory.name != name])
        return True

    def search(self, query: str) -> list[Memory]:
        terms = query.lower().split()
        return [
            memory
            for memory in self.list()
            if all(
                term in f"{memory.name} {memory.content}".lower()
                for term in terms
            )
        ]


def create_memory_store(
    directory: str | os.PathLike[str],
    now: Callable[[], datetime] | None = None,
) -> MemoryStore:
    return MemoryStore(directory, now)


def memory_section(
    store: MemoryStore, max_chars: int = 2000
) -> DynamicSection | None:
    memories = store.list()
    if not memories:
        return None
    lines: list[str] = []
    skipped: list[str] = []
    total = 0
    for memory in memories:
        content = re.sub(r"\n+", " ", memory.content)
        line = f"- {memory.name}（{memory.type}）：{content}"
        if total + len(line) > max_chars:
            skipped.append(memory.name)
        else:
            lines.append(line)
            total += len(line)
    if skipped:
        lines.append(
            f"（还有 {len(skipped)} 条没列出：{'、'.join(skipped)}。需要时用 recall 查）"
        )
    body = "\n".join(lines)
    return DynamicSection(
        label="memory",
        content=f"你记得的关于用户和项目的事：\n{body}",
        priority=5,
    )
