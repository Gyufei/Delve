import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .chunk import Chunk


@dataclass
class VectorRecord:
    chunk: Chunk
    vector: list[float]


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


@dataclass
class SearchOptions:
    k: int = 5
    filter: Callable[[Chunk], bool] | None = None
    min_score: float = float("-inf")


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(
            f"向量的维数不一样：{len(a)} 和 {len(b)}。"
            "是不是换了 embedding 模型，没有重建索引？"
        )
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for left, right in zip(a, b):
        dot += left * right
        norm_a += left * left
        norm_b += right * right
    if norm_a and norm_b:
        return dot / math.sqrt(norm_a * norm_b)
    return 0.0


class VectorStore:
    def __init__(self, embedder: str) -> None:
        self.embedder = embedder
        self.hashes: dict[str, str] = {}
        self._records: list[VectorRecord] = []

    @property
    def size(self) -> int:
        return len(self._records)

    def add(self, records: list[VectorRecord]) -> None:
        self._records.extend(records)

    def remove_path(self, path: str) -> None:
        self._records = [
            record for record in self._records if record.chunk.path != path
        ]
        self.hashes.pop(path, None)

    def paths(self) -> list[str]:
        return list(dict.fromkeys(record.chunk.path for record in self._records))

    def chunks(self) -> list[Chunk]:
        return [record.chunk for record in self._records]

    def search(
        self, query: list[float], options: SearchOptions | None = None
    ) -> list[SearchHit]:
        options = options or SearchOptions()
        hits: list[SearchHit] = []
        for record in self._records:
            if options.filter is not None and not options.filter(record.chunk):
                continue
            score = cosine(query, record.vector)
            if score >= options.min_score:
                hits.append(SearchHit(chunk=record.chunk, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[: options.k]

    def save(self, file: str | Path) -> None:
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "embedder": self.embedder,
            "hashes": self.hashes,
            "records": [asdict(record) for record in self._records],
        }
        path.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )


def create_vector_store(embedder: str) -> VectorStore:
    return VectorStore(embedder)


def _store_from_data(data: dict[str, Any], file: str | Path) -> VectorStore:
    try:
        records = [
            VectorRecord(
                chunk=Chunk(
                    id=str(item["chunk"]["id"]),
                    path=str(item["chunk"]["path"]),
                    heading=str(item["chunk"]["heading"]),
                    text=str(item["chunk"]["text"]),
                ),
                vector=[float(value) for value in item["vector"]],
            )
            for item in data.get("records", [])
        ]
        hashes = {
            str(key): str(value)
            for key, value in (data.get("hashes") or {}).items()
        }
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"索引文件 {file} 坏了：{error}。删掉它重新建索引"
        ) from error
    store = VectorStore(str(data["embedder"]))
    store.hashes = hashes
    store._records = records
    return store


def load_vector_store(file: str | Path, embedder: str) -> VectorStore:
    try:
        text = Path(file).read_text(encoding="utf-8")
    except FileNotFoundError:
        return create_vector_store(embedder)
    except OSError as error:
        raise RuntimeError(
            f"索引文件 {file} 坏了：{error}。删掉它重新建索引"
        ) from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"索引文件 {file} 坏了：{error}。删掉它重新建索引"
        ) from error
    if not isinstance(data, dict) or data.get("embedder") != embedder:
        return create_vector_store(embedder)
    return _store_from_data(data, file)
