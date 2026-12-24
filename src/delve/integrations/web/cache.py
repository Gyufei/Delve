import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Cache(Generic[T]):
    def __init__(
        self,
        *,
        ttl_ms: int,
        max_entries: int = 100,
        now: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_ms = ttl_ms
        self._max_entries = max_entries
        self._now = now or (lambda: time.time() * 1000)
        self._entries: OrderedDict[str, tuple[T, float]] = OrderedDict()
        # 并行工具调用和子 Agent 共享同一个缓存
        self._lock = threading.Lock()

    def get(self, key: str) -> T | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if self._now() >= expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: str, value: T) -> None:
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = (value, self._now() + self._ttl_ms)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._entries)


def create_cache(
    *,
    ttl_ms: int,
    max_entries: int = 100,
    now: Callable[[], float] | None = None,
) -> Cache[Any]:
    return Cache(ttl_ms=ttl_ms, max_entries=max_entries, now=now)
