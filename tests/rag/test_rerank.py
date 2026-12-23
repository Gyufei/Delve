import pytest

from delve.rag.chunk import Chunk
from delve.rag.rerank import LLMReranker, apply_ranking, create_llm_reranker, extract_json
from delve.rag.vector_store import SearchHit
from tests.helpers.fake_model import ScriptedModel, make_reply

hits = [
    SearchHit(
        chunk=Chunk(id=chunk_id, path=f"{chunk_id}.md", heading=chunk_id, text=f"内容 {chunk_id}"),
        score=1 - index / 10,
    )
    for index, chunk_id in enumerate(["a", "b", "c", "d"])
]


def test_extract_json_from_text_and_code_block():
    assert extract_json('好的，结果是：\n```json\n{"ranking":[2,1]}\n```') == {"ranking": [2, 1]}
    with pytest.raises(ValueError):
        extract_json("没有 JSON")


def test_apply_ranking_orders_filters_and_limits():
    assert [hit.chunk.id for hit in apply_ranking(hits, '{"ranking":[3,1]}', 3)] == ["c", "a"]
    assert [hit.chunk.id for hit in apply_ranking(hits, '{"ranking":[4,3,2,1]}', 2)] == ["d", "c"]


def test_apply_ranking_ignores_invalid_and_falls_back():
    assert [
        hit.chunk.id for hit in apply_ranking(hits, '{"ranking":[2,2,9,0,1.5,"1",4]}', 5)
    ] == ["b", "d"]
    assert [hit.chunk.id for hit in apply_ranking(hits, "我觉得第三个最好", 2)] == ["a", "b"]
    assert [hit.chunk.id for hit in apply_ranking(hits, '{"order":[3]}', 2)] == ["a", "b"]


def test_llm_reranker_sends_numbered_passages_with_zero_temperature():
    model = ScriptedModel().queue(make_reply('{"ranking":[4]}'))
    result = create_llm_reranker(model).rerank("问题", hits, 2)
    assert [hit.chunk.id for hit in result] == ["d"]
    assert model.requests[0].temperature == 0
    assert "[4] d\n内容 d" in model.requests[0].messages[1].content
