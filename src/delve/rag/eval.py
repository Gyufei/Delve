import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from ..llm.providers import create_model, provider_from_env
from .embeddings import create_openai_embedder, embedding_config_from_env
from .hybrid import create_retriever
from .indexer import index_directory
from .rerank import create_llm_reranker
from .rewrite import multi_query_search, rewrite_query
from .vector_store import SearchHit, create_vector_store


@dataclass
class RelevantChunk:
    path: str
    heading: str
    kind: str | None = None


@dataclass
class QAItem:
    question: str
    path: str
    heading: str
    answer: str = ""
    kind: str | None = None


@dataclass
class RetrievalScore:
    recall: float
    mrr: float
    by_kind: dict[str, float]


@dataclass
class ScoreRow:
    name: str
    score: RetrievalScore


def is_relevant(hit: SearchHit, target: Any) -> bool:
    last_heading = hit.chunk.heading.split(" > ")[-1] if hit.chunk.heading else ""
    return (
        hit.chunk.path == target.path and last_heading == target.heading
    )


def evaluate_retrieval(
    questions: Sequence[Any],
    search: Callable[[str], list[SearchHit]],
    k: int = 3,
) -> RetrievalScore:
    found = 0
    reciprocal = 0.0
    kinds: dict[str, dict[str, int]] = {}
    for item in questions:
        hits = search(item.question)[:k]
        rank = next(
            (
                index
                for index, hit in enumerate(hits, start=1)
                if is_relevant(hit, item)
            ),
            0,
        )
        kind = "全部" if item.kind is None else item.kind
        stats = kinds.setdefault(kind, {"total": 0, "found": 0})
        stats["total"] += 1
        if rank > 0:
            found += 1
            reciprocal += 1 / rank
            stats["found"] += 1
    count = len(questions) or 1
    return RetrievalScore(
        recall=found / count,
        mrr=reciprocal / count,
        by_kind={
            name: stats["found"] / stats["total"]
            for name, stats in kinds.items()
        },
    )


def format_scores(rows: list[ScoreRow], k: int) -> str:
    kinds = list(rows[0].score.by_kind.keys()) if rows else []
    header = (
        f"| 方式 | recall@{k} | MRR | "
        f"{' | '.join(kinds)} |"
    )
    divider = f"|---|---|---|{'|'.join('---' for _ in kinds)}|"
    percent = lambda value: f"{int(value * 100 + 0.5)}%"
    lines = [
        f"| {row.name} | {percent(row.score.recall)} | "
        f"{row.score.mrr:.2f} | "
        f"{' | '.join(percent(row.score.by_kind.get(kind, 0.0)) for kind in kinds)} |"
        for row in rows
    ]
    return "\n".join([header, divider, *lines])


def load_qa(file: str | Path) -> list[QAItem]:
    try:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
    except OSError as error:
        raise RuntimeError(f"读不了问答集文件 {file}：{error}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"问答集文件 {file} 不是合法的 JSON：{error}") from error
    if not isinstance(data, list):
        raise RuntimeError("问答集必须是 JSON 数组，每项包含 question、path、heading")
    items: list[QAItem] = []
    for index, raw in enumerate(data, start=1):
        if not isinstance(raw, dict):
            raise RuntimeError(f"问答集第 {index} 项不是对象")
        for key in ("question", "path", "heading"):
            if not isinstance(raw.get(key), str):
                raise RuntimeError(f"问答集第 {index} 项缺少字符串字段 {key}")
        items.append(
            QAItem(
                question=raw["question"],
                path=raw["path"],
                heading=raw["heading"],
                answer=str(raw.get("answer", "")),
                kind=raw.get("kind") if isinstance(raw.get("kind"), str) else None,
            )
        )
    return items


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print(
            "用法：python -m delve.rag.eval <文档目录> <问答集.json> [k]",
            file=sys.stderr,
        )
        raise SystemExit(1)
    root = args[0]
    qa = load_qa(args[1])
    k = int(args[2]) if len(args) > 2 else 3
    embedder = create_openai_embedder(embedding_config_from_env())
    store = create_vector_store(embedder.name)
    index_directory(root, store, embedder)
    retriever = create_retriever(store, embedder)
    model = create_model(provider_from_env())
    reranker = create_llm_reranker(model)
    rows = [
        ScoreRow(
            "向量",
            evaluate_retrieval(
                qa,
                lambda question: retriever.search(question, mode="vector", k=k),
                k,
            ),
        ),
        ScoreRow(
            "关键词",
            evaluate_retrieval(
                qa,
                lambda question: retriever.search(question, mode="keyword", k=k),
                k,
            ),
        ),
        ScoreRow(
            "混合",
            evaluate_retrieval(
                qa,
                lambda question: retriever.search(question, mode="hybrid", k=k),
                k,
            ),
        ),
        ScoreRow(
            "混合 + 重排",
            evaluate_retrieval(
                qa,
                lambda question: reranker.rerank(
                    question, retriever.search(question, k=k * 4), k
                ),
                k,
            ),
        ),
        ScoreRow(
            "改写 + 混合",
            evaluate_retrieval(
                qa,
                lambda question: multi_query_search(
                    retriever, rewrite_query(model, question), k=k
                ),
                k,
            ),
        ),
    ]
    print(f"{embedder.name}，{len(qa)} 个问题\n\n{format_scores(rows, k)}")


if __name__ == "__main__":
    main()
