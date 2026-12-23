from pathlib import Path

import pytest

from delve.rag.bm25 import create_bm25_index
from delve.rag.chunk import Chunk, chunk_markdown
from evals.rag.eval import (
    QAItem,
    ScoreRow,
    evaluate_retrieval,
    format_scores,
    is_relevant,
    load_qa,
)
from delve.rag.indexer import list_docs
from delve.rag.vector_store import SearchHit

ROOT = Path(__file__).resolve().parents[2]
QA_FILE = ROOT / "evals" / "rag" / "qa.json"
DOCS_DIR = ROOT / "evals" / "rag" / "docs"


def hit(path: str, heading: str) -> SearchHit:
    return SearchHit(chunk=Chunk(id=path, path=path, heading=heading, text=""), score=0.0)


QUESTIONS = [
    QAItem(question="甲", path="a.md", heading="A", kind="原词"),
    QAItem(question="乙", path="b.md", heading="B", kind="换说法"),
    QAItem(question="丙", path="c.md", heading="C", kind="换说法"),
]


def test_is_relevant_matches_path_and_last_heading():
    assert is_relevant(hit("a.md", "总览 > A"), QUESTIONS[0])
    assert not is_relevant(hit("a.md", "A > 别的"), QUESTIONS[0])


def test_evaluate_retrieval_recall_mrr_and_by_kind():
    results = {
        "甲": [hit("a.md", "A"), hit("x.md", "X")],
        "乙": [hit("x.md", "X"), hit("b.md", "B")],
        "丙": [hit("x.md", "X"), hit("y.md", "Y"), hit("z.md", "Z"), hit("c.md", "C")],
    }
    score = evaluate_retrieval(QUESTIONS, lambda question: results[question], 3)
    assert score.recall == pytest.approx(2 / 3)
    assert score.mrr == pytest.approx((1 + 0.5 + 0) / 3)
    assert score.by_kind == {"原词": 1.0, "换说法": 0.5}


def test_format_scores_renders_one_row_per_method():
    score = evaluate_retrieval(QUESTIONS, lambda question: [], 3)
    table = format_scores([ScoreRow("向量", score)], 3)
    assert "| 方式 | recall@3 | MRR | 原词 | 换说法 |" in table
    assert "| 向量 | 0% | 0.00 | 0% | 0% |" in table


def test_load_qa_reads_migrated_dataset():
    items = load_qa(QA_FILE)
    assert len(items) == 8
    assert items[0].question == "handshake.retries 的默认值是多少？"
    assert items[0].path == "guide/config.md"
    assert items[0].heading == "握手"
    assert {item.kind for item in items} == {"原词", "编号", "换说法"}


def test_load_qa_rejects_missing_fields(tmp_path):
    file = tmp_path / "qa.json"
    file.write_text('[{"question": "缺路径"}]', encoding="utf-8")
    with pytest.raises(RuntimeError, match="缺少字符串字段 path"):
        load_qa(file)


def test_keyword_retrieval_finds_exact_identifiers():
    chunks = [
        chunk
        for path in list_docs(DOCS_DIR)
        for chunk in chunk_markdown(
            (DOCS_DIR / path).read_text(encoding="utf-8"), path
        )
    ]
    index = create_bm25_index(chunks)
    items = [item for item in load_qa(QA_FILE) if item.kind == "编号"]
    score = evaluate_retrieval(items, lambda question: index.search(question, 3), 3)
    assert score.recall == 1.0
