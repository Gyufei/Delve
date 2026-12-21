import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .chunk import ChunkOptions, chunk_markdown, embedding_text
from .embeddings import (
    Embedder,
    create_openai_embedder,
    embedding_config_from_env,
)
from .vector_store import (
    SearchHit,
    SearchOptions,
    VectorRecord,
    VectorStore,
    load_vector_store,
)

DOC_EXTENSIONS = [".md", ".markdown", ".txt"]


@dataclass
class IndexStats:
    added: int = 0
    updated: int = 0
    removed: int = 0
    skipped: int = 0
    embedded: int = 0


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def list_docs(
    root: str | Path, extensions: list[str] = DOC_EXTENSIONS
) -> list[str]:
    root_path = Path(root)
    docs: list[str] = []
    for current_root, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [name for name in dirnames if not name.startswith(".")]
        relative_dir = os.path.relpath(current_root, root_path)
        for filename in filenames:
            if filename.startswith("."):
                continue
            parts = (
                [filename]
                if relative_dir == "."
                else [*relative_dir.split(os.sep), filename]
            )
            if any(part.startswith(".") for part in parts):
                continue
            if os.path.splitext(filename)[1].lower() not in extensions:
                continue
            docs.append("/".join(parts))
    return sorted(docs)


def index_directory(
    root: str | Path,
    store: VectorStore,
    embedder: Embedder,
    *,
    extensions: list[str] | None = None,
    max_chars: int = 800,
    overlap: int = 100,
) -> IndexStats:
    stats = IndexStats()
    docs = list_docs(root, DOC_EXTENSIONS if extensions is None else extensions)
    doc_set = set(docs)
    for path in list(store.hashes.keys()):
        if path not in doc_set:
            store.remove_path(path)
            stats.removed += 1

    options = ChunkOptions(max_chars=max_chars, overlap=overlap)
    for path in docs:
        text = Path(root).joinpath(*path.split("/")).read_text(encoding="utf-8")
        digest = _sha256(text)
        old = store.hashes.get(path)
        if old == digest:
            stats.skipped += 1
            continue
        chunks = chunk_markdown(text, path, options)
        # 先算向量再删旧的：embedding 出错时，索引里还是旧的、能用的内容
        vectors = (
            embedder.embed([embedding_text(chunk) for chunk in chunks])
            if chunks
            else []
        )
        if old is not None:
            store.remove_path(path)
        store.add(
            [
                VectorRecord(chunk=chunk, vector=vectors[index])
                for index, chunk in enumerate(chunks)
            ]
        )
        store.hashes[path] = digest
        stats.embedded += len(chunks)
        if old is None:
            stats.added += 1
        else:
            stats.updated += 1
    return stats


def retrieve(
    question: str,
    store: VectorStore,
    embedder: Embedder,
    options: SearchOptions | None = None,
) -> list[SearchHit]:
    vectors = embedder.embed([question])
    if not vectors:
        raise RuntimeError("embedding 接口没有返回结果")
    return store.search(vectors[0], options)


def format_hits(hits: list[SearchHit]) -> str:
    lines: list[str] = []
    for index, hit in enumerate(hits, start=1):
        heading = f" · {hit.chunk.heading}" if hit.chunk.heading else ""
        lines.append(
            f"[{index}] {hit.chunk.path}{heading}（相似度 {hit.score:.2f}）\n"
            f"{hit.chunk.text}"
        )
    return "\n\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    args = sys.argv[1:] if argv is None else argv
    command = args[0] if args else ""
    root = args[1] if len(args) > 1 else ""
    rest = args[2:]
    if not command or not root or (command == "search" and not rest):
        print(
            "用法：python -m delve.rag.indexer index <文档目录>  或  "
            "python -m delve.rag.indexer search <文档目录> <问题>",
            file=sys.stderr,
        )
        raise SystemExit(1)
    embedder = create_openai_embedder(embedding_config_from_env())
    file = os.path.join(root, ".rag", "index.json")
    store = load_vector_store(file, embedder.name)
    if command == "index":
        stats = index_directory(root, store, embedder)
        store.save(file)
        print(
            f"新增 {stats.added} 篇，更新 {stats.updated} 篇，"
            f"删除 {stats.removed} 篇，跳过 {stats.skipped} 篇；"
            f"这次做了 {stats.embedded} 块的 embedding，"
            f"索引里一共 {store.size} 块"
        )
    else:
        print(
            format_hits(
                retrieve(" ".join(rest), store, embedder, SearchOptions(k=5))
            )
        )


if __name__ == "__main__":
    main()
