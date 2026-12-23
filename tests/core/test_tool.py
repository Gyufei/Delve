import time
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from delve.core.tool import (
    ToolContext,
    ToolFailure,
    closest,
    define_tool,
    describe_parameters,
    offload_large_results,
    run_tool_call,
    run_tool_calls,
    to_tool_definition,
)
from delve.core.types import ToolCall, ToolCallFunction
from delve.tools.calculator import calculator
from tests.helpers.fake_model import make_tool_call


class WeatherInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str = Field(description="城市名，比如杭州")
    unit: Literal["celsius", "fahrenheit"] = Field(description="温度单位")


weather = define_tool(
    name="get_weather",
    description="查询某个城市现在的天气",
    schema=WeatherInput,
    execute=lambda input, context: {"city": input.city, "temperature": 21 if input.unit == "celsius" else 70},
)


def broken_fn(input, context):
    raise RuntimeError("数据库连接失败")


broken = define_tool(name="broken", description="一个总是出错的工具", schema=type("Empty", (BaseModel,), {}), execute=broken_fn)


def test_tool_definition_and_describe_parameters():
    definition = to_tool_definition(weather)
    assert definition["type"] == "function"
    assert definition["function"]["name"] == "get_weather"
    assert definition["function"]["description"] == "查询某个城市现在的天气"
    parameters = definition["function"]["parameters"]
    assert parameters["properties"]["city"]["description"] == "城市名，比如杭州"
    assert "city" in parameters["required"]
    assert "$schema" not in parameters

    class SearchInput(BaseModel):
        query: str = Field(description="关键词")
        limit: int | None = Field(default=None, description="最多返回几篇")
        method: str = Field(description="请求方法", json_schema_extra={"enum": ["GET", "POST"]})

    search = define_tool(name="search_articles", description="搜索文章", schema=SearchInput, execute=lambda i, c: "好的")
    lines = describe_parameters(search).split("\n")
    assert lines[0] == "- query（字符串，必填）：关键词"
    assert lines[1] == "- limit（整数 或 null，可选）：最多返回几篇"
    assert lines[2] == '- method（"GET" 或 "POST"，必填）：请求方法'


def test_run_tool_call_success_and_errors():
    result = run_tool_call([calculator], make_tool_call("calculator", {"expression": "1 + 2 * 3"}))
    assert result.content == "7"
    assert result.outcome == "ok"
    assert not result.is_error

    result = run_tool_call([weather], make_tool_call("get_weather", {"city": "杭州", "unit": "celsius"}))
    assert result.content == '{"city":"杭州","temperature":21}'

    result = run_tool_call([calculator, weather], make_tool_call("search_web", {"q": "天气"}))
    assert result.is_error
    assert result.code == "tool_not_found"
    assert "search_web" in result.content
    assert "get_weather" in result.content

    result = run_tool_call([weather], ToolCall(id="c", function=ToolCallFunction(name="get_weather", arguments='{"city": "杭州"')))
    assert result.is_error
    assert "JSON" in result.content

    executed = []

    def spy(input, context):
        executed.append(True)
        return "x"

    spy_tool = define_tool(name="get_weather", description="", schema=WeatherInput, execute=spy)
    result = run_tool_call([spy_tool], make_tool_call("get_weather", {"city": "杭州", "unit": "kelvin"}))
    assert result.is_error
    assert result.code == "invalid_arguments"
    assert "unit" in result.content
    assert not executed

    result = run_tool_call([broken], make_tool_call("broken", {}))
    assert result.is_error
    assert "数据库连接失败" in result.content

    result = run_tool_call([calculator], make_tool_call("calculator", {"expression": "1 / 0"}))
    assert result.is_error

    ping = define_tool(name="ping", description="测试连通性", schema=type("Empty2", (BaseModel,), {}), execute=lambda i, c: "pong")
    result = run_tool_call([ping], ToolCall(id="c", function=ToolCallFunction(name="ping", arguments="")))
    assert result.content == "pong"


def test_tool_failure_preserves_blocked_failure():
    def blocked(input, context):
        raise ToolFailure("不行", outcome="blocked", code="nope")

    tool = define_tool(name="blocked", description="", schema=type("E3", (BaseModel,), {}), execute=blocked)
    result = run_tool_call([tool], make_tool_call("blocked", {}))
    assert result.outcome == "blocked"
    assert result.code == "nope"


def test_run_tool_calls_parallel_preserves_order_and_isolates_errors():
    class SlowInput(BaseModel):
        ms: int
        label: str

    def slow(input, context):
        time.sleep(input.ms / 1000)
        return input.label

    tool = define_tool(name="slow", description="等一会儿", schema=SlowInput, execute=slow)
    calls = [
        make_tool_call("slow", {"ms": 150, "label": "第一个"}),
        make_tool_call("slow", {"ms": 50, "label": "第二个"}),
        make_tool_call("slow", {"ms": 100, "label": "第三个"}),
    ]
    started = time.monotonic()
    results = run_tool_calls([tool], calls)
    elapsed = time.monotonic() - started
    assert [result.content for result in results] == ["第一个", "第二个", "第三个"]
    assert elapsed < 0.27

    results = run_tool_calls([calculator, broken], [make_tool_call("broken", {}), make_tool_call("calculator", {"expression": "2^10"})])
    assert [result.is_error for result in results] == [True, False]
    assert results[1].content == "1024"


def test_approval_rules_and_validation_order(workspace):
    from delve.tools import create_tools

    tools = create_tools(workspace)
    asked = []

    def confirm(request):
        asked.append(request)
        return True

    result = run_tool_call(tools, make_tool_call("write_file", {"path": "a.txt", "content": "你好"}), ToolContext(confirm=confirm))
    assert not result.is_error
    assert (workspace / "a.txt").exists()
    assert len(asked) == 1
    assert asked[0].tool == "write_file"
    assert asked[0].input.path == "a.txt"

    asked.clear()
    denied = run_tool_call(
        tools,
        make_tool_call("write_file", {"path": "b.txt", "content": "x"}),
        ToolContext(confirm=lambda request: (asked.append(request), False)[1]),
    )
    assert denied.is_error
    assert denied.outcome == "blocked"
    assert denied.code == "permission_denied"
    assert "没有同意" in denied.content
    assert not (workspace / "b.txt").exists()

    no_confirm = run_tool_call(tools, make_tool_call("write_file", {"path": "c.txt", "content": "x"}))
    assert no_confirm.is_error
    assert not (workspace / "c.txt").exists()

    asked.clear()
    readonly = run_tool_call(tools, make_tool_call("calculator", {"expression": "1 + 1"}), ToolContext(confirm=lambda r: (asked.append(r), False)[1]))
    assert readonly.content == "2"
    assert asked == []

    post = run_tool_call(
        tools,
        make_tool_call("http_request", {"url": "http://127.0.0.1:9/api", "method": "POST", "body": "{}"}),
        ToolContext(confirm=lambda r: False),
    )
    assert "没有同意" in post.content
    get = run_tool_call(
        tools,
        make_tool_call("http_request", {"url": "http://127.0.0.1:9/api", "method": "GET", "body": None}),
        ToolContext(confirm=lambda r: False),
    )
    assert "没有同意" not in get.content

    asked.clear()
    invalid = run_tool_call(
        tools,
        make_tool_call("write_file", {"path": "a.txt"}),
        ToolContext(confirm=lambda r: (asked.append(r), True)[1]),
    )
    assert "content" in invalid.content
    assert asked == []


def test_closest_and_describe_validation_order():
    names = ["search_articles", "read_article", "calculator"]
    assert closest("search_article", names) == "search_articles"
    assert closest("Read-Article", names) == "read_article"
    assert closest("calculater", names) == "calculator"
    assert closest("send_email", ["search_articles", "read_article"]) is None
    assert closest("x", ["calculator"]) is None


def test_offload_large_results(workspace):
    class BigInput(BaseModel):
        n: int

    big = define_tool(name="big", description="", schema=BigInput, execute=lambda i, c: "x" * i.n)
    tools = offload_large_results([big], str(workspace), max_chars=1000, preview_chars=100)
    assert tools[0].name == "big"
    short = run_tool_call(tools, make_tool_call("big", {"n": 500}))
    assert short.content == "x" * 500
    result = run_tool_call(tools, make_tool_call("big", {"n": 5000}))
    assert len(result.content) < 400
    assert "共 5000 个字符" in result.content
    assert "read_file" in result.content
    import re
    relative = re.search(r"(\.context/results/\S+\.md)", result.content).group(1)
    path = workspace / relative
    assert path.exists()
    assert path.read_text(encoding="utf-8") == "x" * 5000
