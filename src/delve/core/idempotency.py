from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from .permissions import risk_of
from .tool import Tool

CACHED_PREFIX = "（这个操作已经执行过，没有重复执行）\n"


class IdempotencyStore(Protocol):
    def get(self, key: str) -> str | None: ...

    def set(self, key: str, value: str) -> None: ...


class MemoryIdempotencyStore:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._lock = threading.RLock()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._data)

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        with self._lock:
            self._data[key] = value


class FileIdempotencyStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, str] = {}
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise RuntimeError(f"幂等缓存文件不是合法 JSON：{self.path}") from error
            if not isinstance(loaded, dict):
                raise RuntimeError(f"幂等缓存文件内容必须是对象：{self.path}")
            self._data = {str(k): str(v) for k, v in loaded.items()}

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._data)

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.tmp")
        tmp.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        with self._lock:
            self._data[key] = value
            self._save_locked()


def memory_idempotency_store() -> MemoryIdempotencyStore:
    return MemoryIdempotencyStore()


def file_idempotency_store(path: str | Path) -> FileIdempotencyStore:
    return FileIdempotencyStore(path)


def _normalize(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _normalize(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(key): _normalize(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


def default_key(tool: str | Tool, input: Any) -> str:
    name = tool.name if isinstance(tool, Tool) else str(tool)
    payload = json.dumps(
        _normalize(input),
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return f"{name}:{payload}"


def _serialize_output(output: Any) -> str:
    if output is None:
        return "执行完成"
    if isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    try:
        return json.dumps(output, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        return str(output)


def idempotent(
    tools: list[Tool],
    store: IdempotencyStore | None = None,
    key_of: Callable[[str | Tool, Any], str] = default_key,
) -> list[Tool]:
    target = store or memory_idempotency_store()
    wrapped: list[Tool] = []
    for tool in tools:
        if tool.risk == "read" or (
            tool.risk is None and tool.requires_approval is False
        ):
            wrapped.append(tool)
            continue

        def make_execute(original: Tool) -> Callable[[Any, Any], Any]:
            def execute(input: Any, context: Any) -> Any:
                if risk_of(original, input) == "read":
                    return original.execute(input, context)
                key = key_of(original, input)
                cached = target.get(key)
                if cached is not None:
                    return CACHED_PREFIX + cached
                output = original.execute(input, context)
                target.set(key, _serialize_output(output))
                return output

            return execute

        guarded = Tool(
            name=tool.name,
            description=tool.description,
            schema=tool.schema,
            execute=make_execute(tool),
            requires_approval=tool.requires_approval,
            parameters=tool.parameters,
            risk=tool.risk,
        )
        guarded._taint_guard = getattr(tool, "_taint_guard", None)  # type: ignore[attr-defined]
        wrapped.append(guarded)
    return wrapped
