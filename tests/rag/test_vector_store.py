import pytest

from delve.rag.chunk import Chunk
from delve.rag.vector_store import (
    SearchOptions,
    VectorRecord,
    cosine,
    create_vector_store,
    load_vector_store,
)


def chunk(chunk_id, path="a.md"):
    return Chunk(id=chunk_id, path=path, heading="", text=chunk_id)


def test_cosine_directions_and_dimension_error():
    assert cosine([1, 0], [3, 0]) == pytest.approx(1)
    assert cosine([1, 0], [0, 2]) == pytest.approx(0)
    assert cosine([1, 1], [-1, -1]) == pytest.approx(-1)
    assert cosine([0, 0], [1, 0]) == 0
    with pytest.raises(ValueError, match="重建索引"):
        cosine([1, 0], [1, 0, 0])


def test_vector_store_search_filter_and_min_score():
    store = create_vector_store("m")
    store.add(
        [
            VectorRecord(chunk=chunk("x", "docs/x.md"), vector=[1, 0]),
            VectorRecord(chunk=chunk("xy", "docs/xy.md"), vector=[1, 1]),
            VectorRecord(chunk=chunk("y", "other/y.md"), vector=[0, 1]),
        ]
    )
    assert [hit.chunk.id for hit in store.search([1, 0.1], SearchOptions(k=2))] == ["x", "xy"]
    assert [
        hit.chunk.id
        for hit in store.search(
            [1, 0.1], SearchOptions(filter=lambda item: item.path.startswith("other/"))
        )
    ] == ["y"]
    assert [
        hit.chunk.id
        for hit in store.search([1, 0], SearchOptions(min_score=0.5))
    ] == ["x", "xy"]
    assert store.search([1, 0])[0].score == pytest.approx(1)


def test_vector_store_save_load_and_embedder_change(tmp_path):
    file = tmp_path / "sub" / "index.json"
    store = create_vector_store("model-a")
    store.add([VectorRecord(chunk=chunk("x"), vector=[1, 0])])
    store.hashes["a.md"] = "h1"
    store.save(file)
    loaded = load_vector_store(file, "model-a")
    assert loaded.size == 1
    assert loaded.hashes["a.md"] == "h1"
    assert load_vector_store(file, "model-b").size == 0
    assert load_vector_store(tmp_path / "no-such.json", "m").size == 0
