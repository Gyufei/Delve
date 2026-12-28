from delve.core.types import OperationResult
from delve.integrations.search import (
    FailoverSearchProvider,
    SearchResult,
    with_search_failover,
)


def result_ok(title: str) -> OperationResult[list[SearchResult]]:
    return OperationResult(value=[SearchResult(title=title, url="https://a", snippet=title)])


def result_error(message: str, code: str = "http_error"):
    return OperationResult(outcome="error", code=code, message=message)


class FakeSearch:
    def __init__(self, name: str, results):
        self.name = name
        self.results = list(results)
        self.calls = 0

    def search(self, query, limit=5):
        self.calls += 1
        return self.results.pop(0)


def test_search_failover_switches_on_error_and_uses_backup():
    broken = FakeSearch("tavily", [result_error("余额不足")])
    healthy = FakeSearch("bocha", [result_ok("结果")])
    events = []
    search = with_search_failover(
        [broken, healthy],
        on_failover=lambda info: events.append((info.from_name, info.to_name)),
    )
    assert search.name == "tavily>bocha"
    result = search.search("潮汐")
    assert result.outcome == "ok"
    assert result.value[0].title == "结果"
    assert broken.calls == 1
    assert healthy.calls == 1
    assert events == [("tavily", "bocha")]

    # 冷却期内直接跳到备用
    healthy.results.append(result_ok("第二次"))
    assert search.search("潮汐").value[0].title == "第二次"
    assert broken.calls == 1


def test_search_failover_returns_error_when_all_failed():
    first = FakeSearch("tavily", [result_error("坏了", code="timeout")])
    second = FakeSearch("bocha", [result_error("也坏了", code="http_error")])
    search = FailoverSearchProvider([first, second])
    result = search.search("潮汐")
    assert result.outcome == "error"
    assert result.code == "all_failed"
    assert "tavily" in result.message and "bocha" in result.message
    assert len(result.metadata["attempts"]) == 2


def test_search_failover_requires_at_least_one_provider():
    try:
        with_search_failover([])
    except ValueError as error:
        assert "至少要有一个搜索服务" in str(error)
    else:
        raise AssertionError("应该抛错")
