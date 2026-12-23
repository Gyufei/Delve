from delve.rag.bm25 import create_bm25_index, tokenize
from delve.rag.chunk import Chunk


def chunk(chunk_id, text):
    return Chunk(id=chunk_id, path=f"{chunk_id}.md", heading="", text=text)


def test_tokenize_keeps_identifiers_and_splits_chinese():
    assert tokenize("TIDE_E2077 是什么？") == ["tide_e2077", "是", "什么"]
    assert tokenize("handshake.retries 默认 3 次") == ["handshake.retries", "默认", "3", "次"]
    assert "检索" in tokenize("向量检索和关键词检索")


def test_bm25_scores_only_matching_chunks_and_orders_by_score():
    index = create_bm25_index(
        [chunk("a", "握手 重试"), chunk("b", "证书 过期"), chunk("c", "握手 握手 超时")]
    )
    hits = index.search("握手", 5)
    assert [hit.chunk.id for hit in hits] == ["c", "a"]
    assert hits[0].score > hits[1].score
    assert index.search("量子", 5) == []


def test_bm25_rare_terms_weigh_more():
    index = create_bm25_index(
        [chunk("a", "网关 熔断"), chunk("b", "网关 部署"), chunk("c", "网关 配置")]
    )
    top = index.search("网关 熔断", 3)[0]
    assert top.chunk.id == "a"
    common = index.search("网关", 3)
    assert common[0].score < top.score / 2


def test_bm25_shorter_chunks_score_higher():
    index = create_bm25_index(
        [chunk("long", f"证书 {'其他内容 ' * 30}"), chunk("short", "证书 轮换")]
    )
    assert [hit.chunk.id for hit in index.search("证书", 2)] == ["short", "long"]


def test_bm25_includes_path_and_heading_tokens():
    index = create_bm25_index(
        [Chunk(id="x", path="ops/oncall.md", heading="值班手册", text="先看监控")]
    )
    assert len(index.search("值班", 1)) == 1
