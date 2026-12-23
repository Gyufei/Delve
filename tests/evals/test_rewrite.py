from evals.rag.rewrite import multi_query_search, rewrite_query
from tests.helpers.fake_model import ScriptedModel, make_reply


def test_rewrite_query_keeps_original_first_and_falls_back():
    model = ScriptedModel().queue(
        make_reply('{"queries":["故障 应急 回滚","值班手册"]}'),
        make_reply("改写不了"),
    )
    assert rewrite_query(model, "半夜出事了咋办") == ["半夜出事了咋办", "故障 应急 回滚", "值班手册"]
    assert rewrite_query(model, "你好") == ["你好"]


def test_multi_query_search_fuses_results():
    class Retriever:
        def search(self, query, *, mode="hybrid", k=5):
            from delve.rag.chunk import Chunk
            from delve.rag.vector_store import SearchHit

            if query == "一":
                return [SearchHit(Chunk("a", "a.md", "", "a"), 1.0), SearchHit(Chunk("b", "b.md", "", "b"), 0.0)]
            return [SearchHit(Chunk("b", "b.md", "", "b"), 1.0), SearchHit(Chunk("c", "c.md", "", "c"), 0.0)]

    fused = multi_query_search(Retriever(), ["一", "二"], k=2)
    assert [hit.chunk.id for hit in fused] == ["b", "a"]
