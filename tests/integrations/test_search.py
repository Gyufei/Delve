import pytest

from delve.integrations.search import (
    SearchResult,
    create_bocha_search,
    create_brave_search,
    create_tavily_search,
    search_provider_from_env,
)
from tests.helpers.web_fixture import API_KEY


def test_tavily_search_posts_query_and_maps_results(web_fixture):
    tavily = create_tavily_search(API_KEY, base_url=f"{web_fixture.base}/tavily")
    result = tavily.search("潮汐协议", limit=3)
    assert result.outcome == "ok"
    web_fixture.searches[0]["body"] == {"query": "潮汐协议", "max_results": 3}
    assert web_fixture.searches[0]["auth"] == f"Bearer {API_KEY}"
    assert result.value[0] == SearchResult(
        title="潮汐协议 3.0 发布说明",
        url=f"{web_fixture.base}/article.html",
        snippet="潮汐协议 3.0 于 2026 年 3 月发布……",
        published_at="2026-03-14T08:00:00Z",
    )


def test_brave_search_strips_html_and_entities_in_snippet(web_fixture):
    brave = create_brave_search(API_KEY, base_url=f"{web_fixture.base}/brave")
    result = brave.search("潮汐协议")
    assert result.outcome == "ok"
    assert result.value[0].snippet == "潮汐协议 & 潮汐协议 3.0 于 2026 年 3 月发布……"


def test_search_wrong_key_reports_status_code(web_fixture):
    tavily = create_tavily_search("wrong", base_url=f"{web_fixture.base}/tavily")
    result = tavily.search("x")
    assert result.outcome == "error"
    assert "401" in result.message
    assert result.metadata["provider"] == "tavily"


def test_bocha_search_summary_fallback_and_provider_error(web_fixture):
    bocha = create_bocha_search(API_KEY, base_url=f"{web_fixture.base}/bocha")
    result = bocha.search("潮汐协议", limit=2)
    assert result.outcome == "ok"
    assert web_fixture.searches[0]["body"] == {"query": "潮汐协议", "count": 2, "summary": True}
    assert result.value == [
        SearchResult(
            title="潮汐协议 3.0 发布说明",
            url=f"{web_fixture.base}/article.html",
            snippet="潮汐协议 3.0 于 2026 年 3 月发布……",
            published_at="2026-03-14T08:00:00Z",
        ),
        SearchResult(
            title="很长的文章",
            url=f"{web_fixture.base}/long.html",
            snippet="短摘要",
        ),
    ]

    failed = bocha.search("余额不足")
    assert failed.outcome == "error"
    assert "余额不足" in failed.message

    empty = bocha.search("没有结果")
    assert empty.outcome == "ok"
    assert empty.value == []


def test_search_provider_from_env():
    assert search_provider_from_env({}) is None
    assert search_provider_from_env({"SEARCH_PROVIDER": "bocha", "BOCHA_API_KEY": "k"}).name == "bocha"

    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        search_provider_from_env({"SEARCH_PROVIDER": "tavily"})
    with pytest.raises(ValueError, match="tavily"):
        search_provider_from_env({"SEARCH_PROVIDER": "google"})
