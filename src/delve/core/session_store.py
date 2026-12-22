import json
import os
import re
import secrets
import string
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from .clock import format_timestamp, to_utc
from .types import Message, ToolMessage
from .usage import Usage

VERSION = 1
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
DYNAMIC_TAG_PATTERN = re.compile(r"<(\w+)>[\s\S]*?</\1>\s*")
MESSAGE_ADAPTER = TypeAdapter(Message)


@dataclass
class SavedSession:
    id: str
    title: str
    model: str
    messages: list[Message]
    usage: Usage
    turns: int
    created: str
    updated: str


@dataclass
class SessionSummary:
    id: str
    title: str
    turns: int
    updated: str


def new_session_id(now: datetime | None = None) -> str:
    now = to_utc(now or datetime.now().astimezone())
    stamp = now.strftime("%Y%m%d-%H%M%S")
    suffix = "".join(
        secrets.choice(string.ascii_lowercase + string.digits) for _ in range(4)
    )
    return f"{stamp}-{suffix}"


def title_of(messages: list[Message]) -> str:
    first = next(
        (
            message.content
            for message in messages
            if message.role == "user" and isinstance(message.content, str)
        ),
        "",
    )
    question = re.sub(r"\s+", " ", DYNAMIC_TAG_PATTERN.sub("", first)).strip()
    if len(question) > 30:
        return f"{question[:30]}…"
    return question or "（空会话）"


def repair_history(messages: list[Message]) -> list[Message]:
    repaired = list(messages)
    answered = {
        message.tool_call_id
        for message in repaired
        if isinstance(message, ToolMessage)
    }
    last_assistant = next(
        (
            index
            for index in range(len(repaired) - 1, -1, -1)
            if repaired[index].role == "assistant"
        ),
        -1,
    )
    if last_assistant == -1:
        return repaired
    last = repaired[last_assistant]
    calls = getattr(last, "tool_calls", None) or []
    for call in calls:
        if call.id not in answered:
            repaired.append(
                ToolMessage(
                    tool_call_id=call.id,
                    content="没有执行：会话在执行工具时中断了",
                )
            )
    return repaired


def _read_usage(raw: Any) -> Usage:
    if not isinstance(raw, dict):
        return Usage()
    return Usage(
        input_tokens=int(raw.get("input_tokens") or 0),
        cached_tokens=int(raw.get("cached_tokens") or 0),
        output_tokens=int(raw.get("output_tokens") or 0),
        reasoning_tokens=int(raw.get("reasoning_tokens") or 0),
    )


class SessionStore:
    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.dir = str(directory)

    def _file(self, session_id: str) -> Path:
        return Path(self.dir) / f"{session_id}.json"

    @staticmethod
    def _check_id(session_id: str) -> None:
        if not SESSION_ID_PATTERN.fullmatch(session_id):
            raise ValueError(f"会话 id「{session_id}」的格式不对")

    def save(self, session: SavedSession) -> None:
        self._check_id(session.id)
        path = self._file(session.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": VERSION,
            "id": session.id,
            "title": session.title,
            "model": session.model,
            "messages": [
                message.model_dump(exclude_none=True)
                for message in session.messages
            ],
            "usage": asdict(session.usage),
            "turns": session.turns,
            "created": session.created,
            "updated": session.updated,
        }
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
        os.replace(temporary, path)

    def load(self, session_id: str) -> SavedSession:
        self._check_id(session_id)
        path = self._file(session_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as error:
            raise RuntimeError(
                f"没有 id 为 {session_id} 的会话。用 /sessions 看看有哪些"
            ) from error
        except (OSError, UnicodeDecodeError) as error:
            raise RuntimeError(
                f"会话 {session_id} 的文件坏了：{error}"
            ) from error
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"会话 {session_id} 的文件坏了：{error}"
            ) from error
        if not isinstance(data, dict):
            raise RuntimeError(f"会话 {session_id} 的文件坏了：格式不对")
        version = data.get("version")
        if version != VERSION:
            raise RuntimeError(
                f"会话 {session_id} 的文件格式是第 {version} 版，"
                f"这个程序只认第 {VERSION} 版"
            )
        try:
            messages = [
                MESSAGE_ADAPTER.validate_python(message)
                for message in (data.get("messages") or [])
            ]
            return SavedSession(
                id=str(data["id"]),
                title=str(data["title"]),
                model=str(data["model"]),
                messages=repair_history(messages),
                usage=_read_usage(data.get("usage")),
                turns=int(data["turns"]),
                created=str(data["created"]),
                updated=str(data["updated"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"会话 {session_id} 的文件坏了：{error}"
            ) from error

    def list(self) -> list[SessionSummary]:
        directory = Path(self.dir)
        try:
            files = [
                path
                for path in directory.iterdir()
                if path.name.endswith(".json") and path.is_file()
            ]
        except FileNotFoundError:
            return []
        summaries: list[SessionSummary] = []
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                summaries.append(
                    SessionSummary(
                        id=str(data["id"]),
                        title=str(data["title"]),
                        turns=int(data["turns"]),
                        updated=str(data["updated"]),
                    )
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        summaries.sort(key=lambda summary: summary.updated, reverse=True)
        return summaries

    def remove(self, session_id: str) -> None:
        self._check_id(session_id)
        self._file(session_id).unlink(missing_ok=True)


def create_session_store(
    directory: str | os.PathLike[str],
) -> SessionStore:
    return SessionStore(directory)
