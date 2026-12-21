from typing import Literal

from .bm25 import create_bm25_index
from .embeddings import Embedder
from .vector_store import SearchHit, SearchOptions, VectorStore

SearchMode = Literal["vector", "keyword", "hybrid"]
SEARCH_MODES: list[SearchMode] = ["vector", "keyword", "hybrid"]


def reciprocal_rank_fusion(
    rankings: list[list[SearchHit]], k: int = 60
) -> list[SearchHit]:
    fused: dict[str, SearchHit] = {}
    for ranking in rankings:
        for index, hit in enumerate(ranking):
            previous = fused.get(hit.chunk.id)
            score = (previous.score if previous is not None else 0.0) + 1 / (
                k + index + 1
            )
            fused[hit.chunk.id] = SearchHit(chunk=hit.chunk, score=score)
    return sorted(fused.values(), key=lambda hit: hit.score, reverse=True)


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self._bm25 = create_bm25_index(store.chunks())

    def refresh(self) -> None:
        self._bm25 = create_bm25_index(self.store.chunks())

    def search(
        self, query: str, *, mode: SearchMode = "hybrid", k: int = 5
    ) -> list[SearchHit]:
        if mode == "keyword":
            return self._bm25.search(query, k)
        vectors = self.embedder.embed([query])
        if not vectors:
            raise RuntimeError("embedding 接口没有返回结果")
        vector = vectors[0]
        if mode == "vector":
            return self.store.search(vector, SearchOptions(k=k))
        candidates = k * 3
        return reciprocal_rank_fusion(
            [
                self.store.search(vector, SearchOptions(k=candidates)),
                self._bm25.search(query, candidates),
            ]
        )[:k]


def create_retriever(store: VectorStore, embedder: Embedder) -> Retriever:
    return Retriever(store, embedder)
