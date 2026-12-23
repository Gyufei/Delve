from delve.integrations.html import extract_main, html_to_markdown, remove_noise, to_markdown
from tests.helpers.web_fixture import ARTICLE

BASE = "https://tide.example/news/3.0.html"


def test_remove_noise_strips_scripts_nav_and_comments():
    cleaned = remove_noise(f"{ARTICLE}<!-- 统计代码 -->")
    for noise in ["噪音脚本", "color:red", "关于我们", "站点横幅广告", "十大热门文章", "备案号", "统计代码"]:
        assert noise not in cleaned, f"「{noise}」应该去掉"
    assert "潮汐协议 3.0 于 2026 年 3 月 14 日发布" in cleaned


def test_extract_main_prefers_article_then_main_then_body():
    assert extract_main("<body><p>外面</p><article><p>文章</p></article></body>") == "<p>文章</p>"
    assert extract_main("<body><p>外面</p><main><p>主体</p></main></body>") == "<p>主体</p>"
    assert extract_main("<html><body><p>只有 body</p></body></html>") == "<p>只有 body</p>"
    assert extract_main("<p>什么都没有</p>") == "<p>什么都没有</p>"


def test_to_markdown_headings_lists_and_links():
    md = to_markdown("<h1>大标题</h1><h3>小标题</h3><ul><li>一</li><li>二</li></ul>", BASE)
    assert "# 大标题" in md
    assert "### 小标题" in md
    assert "- 一\n- 二" in md

    md = to_markdown(
        '<a href="/docs/a.html">文档</a> <a href="b.html">同目录</a> <a href="javascript:void(0)">别点</a>',
        BASE,
    )
    assert "[文档](https://tide.example/docs/a.html)" in md
    assert "[同目录](https://tide.example/news/b.html)" in md
    assert "别点" in md
    assert "javascript" not in md


def test_html_to_markdown_full_article():
    page = html_to_markdown(ARTICLE, BASE)
    assert page.title == "潮汐协议 3.0 发布说明"
    assert "# 潮汐协议 3.0 发布" in page.markdown
    assert "## 主要变化" in page.markdown
    assert "- 握手只要 **1** 次" in page.markdown
    assert "[完整规范](https://example.com/spec?a=1&b=2)" in page.markdown
    assert "tide connect --port 7443 <host>" in page.markdown
    assert "周&王 © 2026 潮汐社区" in page.markdown
    for tag in ("p", "div", "a", "span", "li", "ul", "h1", "h2", "strong", "code", "article"):
        assert f"<{tag}" not in page.markdown
        assert f"</{tag}" not in page.markdown
    assert len(page.markdown) < len(ARTICLE) / 2
