import pytest

from delve.rag.chunk import Chunk
from delve.rag.embeddings import create_openai_embedder, embedding_config_from_env
from delve.rag.hybrid import create_retriever, reciprocal_rank_fusion
from delve.rag.indexer import index_directory
from delve.rag.vector_store import SearchHit, create_vector_store
from tests.rag.helpers import DOCS, make_docs


def hit(chunk_id, score=0):
    return SearchHit(
        chunk=Chunk(id=chunk_id, path=f"{chunk_id}.md", heading="", text=chunk_id),
        score=score,
    )


def test_reciprocal_rank_fusion_uses_ranks_only():
    fused = reciprocal_rank_fusion([[hit("a", 0.9), hit("b", 0.8)], [hit("b", 15), hit("c", 9)]], 60)
    assert [item.chunk.id for item in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)

    equal = reciprocal_rank_fusion([[hit("a", 0.01)], [hit("b", 1000)]])
    assert equal[0].score == pytest.approx(equal[1].score)


def test_retriever_supports_keyword_vector_and_hybrid(docs_dir, mock_llm):
    embedder = create_openai_embedder(embedding_config_from_env())
    store = create_vector_store(embedder.name)
    index_directory(docs_dir, store, embedder)
    retriever = create_retriever(store, embedder)

    keyword = retriever.search("TIDE_E2077", mode="keyword", k=3)
    assert keyword[0].chunk.path == "ops/errors.md"

    vector = retriever.search("握手", mode="vector", k=2)
    assert len(vector) == 2

    hybrid = retriever.search("handshake.retries 默认值", mode="hybrid", k=3)
    assert hybrid[0].chunk.path == "guide/config.md"
