from delve.integrations.web.references import (
    append_references,
    check_citations,
    cited_ids,
    format_source_line,
    split_sentences,
)
from delve.integrations.web.sources import create_source_registry

sources = create_source_registry()
sources.add("https://tide.example/news/3.0.html", "潮汐协议 3.0 发布说明")
sources.add("doc:guide/deploy.md", "guide/deploy.md")


def test_cited_ids_and_split_sentences():
    assert cited_ids("甲 [2]。乙 [1, 2]，见 [文档](https://x.example) [3][1]。") == [2, 1, 3]
    assert split_sentences("第一句。第二句！\n- 列表项 3 个\n1. 第一步\n```\n代码 123\n```") == [
        "第一句。",
        "第二句！",
        "列表项 3 个",
        "第一步",
    ]
    assert split_sentences(
        "# 潮汐协议 3.0 升级评估\n\n## 结论\n延迟 18 毫秒 [1]。"
    ) == ["延迟 18 毫秒 [1]。"]


def test_format_source_line_web_and_doc():
    assert format_source_line(sources.get(1)) == "[1] 潮汐协议 3.0 发布说明 https://tide.example/news/3.0.html"
    assert format_source_line(sources.get(2)) == "[2] 本地文档 guide/deploy.md"


def test_append_references():
    assert append_references("回答 [2]。", [sources.get(2)]) == "回答 [2]。\n\n来源：\n[2] 本地文档 guide/deploy.md"
    assert append_references("回答。", []) == "回答。"


def test_check_citations_valid_and_unknown_ids():
    report = check_citations(
        "潮汐协议 3.0 把握手减少到 1 次 [1]。上线前要检查证书 [2]。这很重要。",
        sources,
        researched=True,
    )
    assert report.ok is True
    assert report.cited == [sources.get(1), sources.get(2)]
    assert report.problems == []

    unknown = check_citations("据说如此 [9]。", sources, researched=True)
    assert unknown.ok is False
    assert "[9] 不是查到过的来源" in unknown.problems


def test_check_citations_required_only_after_research():
    assert "查过资料，但回答里没有任何引用" in check_citations(
        "潮汐协议很好用。", sources, researched=True
    ).problems
    assert check_citations("你好！今天有 3 件事要做吗？", sources, researched=False).ok is True


def test_check_citations_numbers_and_style_problems():
    report = check_citations(
        "握手减少到 1 次 [1]。默认端口是 7443。", sources, researched=True
    )
    assert report.problems == ["这句话有具体的数字，但没有标明来源：「默认端口是 7443。」"]

    assert "引用要写在句子的末尾，不要写在开头" in check_citations(
        "[1] 握手减少了。", sources, researched=True
    ).problems
    listed = check_citations(
        "握手减少了 [1]。\n\n来源：\n[1] https://tide.example", sources, researched=True
    )
    assert any("来源列表" in problem for problem in listed.problems)
