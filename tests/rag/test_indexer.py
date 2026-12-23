import re

import pytest

from delve.rag.embeddings import create_openai_embedder, embedding_config_from_env
from delve.rag.indexer import format_hits, index_directory, list_docs, retrieve
from delve.rag.vector_store import SearchOptions, create_vector_store
from tests.rag.helpers import make_docs


class CountingEmbedder:
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.count = 0

    def embed(self, texts):
        self.count += len(texts)
        return self.inner.embed(texts)


def make_embedder():
    return CountingEmbedder(create_openai_embedder(embedding_config_from_env()))


def test_list_docs_skips_hidden_dirs_and_non_docs(tmp_path):
    root = make_docs(tmp_path)
    assert list_docs(root) == ["faq.md", "guide/config.md", "guide/deploy.md", "notes.txt"]


def test_incremental_index_skips_unchanged(tmp_path, mock_llm):
    root = make_docs(tmp_path)
    embedder = make_embedder()
    store = create_vector_store(embedder.name)
    first = index_directory(root, store, embedder)
    assert (first.added, first.updated, first.removed, first.skipped) == (4, 0, 0, 0)
    assert first.embedded == store.size
    assert sorted({chunk.path for chunk in store.chunks()}) == [
        "faq.md",
        "guide/config.md",
        "guide/deploy.md",
        "notes.txt",
    ]
    before = embedder.count
    second = index_directory(root, store, embedder)
    assert (second.added, second.skipped, second.embedded) == (0, 4, 0)
    assert embedder.count == before


def test_incremental_index_updates_and_removes(tmp_path, mock_llm):
    root = make_docs(tmp_path)
    embedder = make_embedder()
    store = create_vector_store(embedder.name)
    index_directory(root, store, embedder)
    (root / "notes.txt").write_text("会议记录：端口不改了。", encoding="utf-8")
    (root / "faq.md").unlink()
    stats = index_directory(root, store, embedder)
    assert (stats.added, stats.updated, stats.removed, stats.skipped, stats.embedded) == (
        0,
        1,
        1,
        2,
        1,
    )
    assert "faq.md" not in {chunk.path for chunk in store.chunks()}
    notes = store.search(
        [0.01] * 256, SearchOptions(k=100, filter=lambda chunk: chunk.path == "notes.txt")
    )
    assert [hit.chunk.text for hit in notes] == ["会议记录：端口不改了。"]


def test_embedding_failure_keeps_old_document(tmp_path, mock_llm):
    root = make_docs(tmp_path)
    embedder = make_embedder()
    store = create_vector_store(embedder.name)
    index_directory(root, store, embedder)
    (root / "notes.txt").write_text("新的内容", encoding="utf-8")

    class BrokenEmbedder:
        name = embedder.name

        def embed(self, texts):
            raise RuntimeError("网络断了")

    with pytest.raises(RuntimeError, match="网络断了"):
        index_directory(root, store, BrokenEmbedder())
    notes = store.search(
        [0.01] * 256, SearchOptions(k=100, filter=lambda chunk: chunk.path == "notes.txt")
    )
    assert "8443" in notes[0].chunk.text


def test_retrieve_top_k_with_sources(tmp_path, mock_llm):
    root = make_docs(tmp_path)
    embedder = make_embedder()
    store = create_vector_store(embedder.name)
    index_directory(root, store, embedder)
    hits = retrieve("handshake.retries 默认重试几次", store, embedder, SearchOptions(k=3))
    assert len(hits) == 3
    assert hits[0].chunk.path == "guide/config.md"
    assert re.match(r"^\[1\] guide/config\.md · 配置 > 握手（相似度 0\.\d\d）", format_hits(hits))
