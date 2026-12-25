from pydantic import BaseModel

from delve.core.agent import Agent
from delve.core.tool import ToolContext, define_tool, run_tool_call
from delve.tools.tool_search import create_tool_search, score_tool
from tests.helpers.fake_model import ScriptedModel, make_reply, make_tool_call


class Empty(BaseModel):
    pass


def tool(name: str, description: str):
    return define_tool(
        name=name,
        description=description,
        schema=Empty,
        execute=lambda _input, _context: f"{name} 的结果",
    )


ALL = [
    tool("web_search", "在网上搜索"),
    tool("fetch_page", "打开一个网页，读正文"),
    tool("browser_open", "在浏览器里打开网页，可以点击和输入"),
    tool("browser_click", "点击页面上的按钮或者链接"),
    tool("update_plan", "列出或更新研究计划"),
    tool("calculator", "计算数学表达式"),
]


def search_call(query: str):
    return make_tool_call("search_tools", {"query": query})


def test_score_tool_weights_name_and_description():
    assert score_tool(ALL[2], "browser") == 2
    assert score_tool(ALL[2], "浏览器 browser") == 3
    assert score_tool(ALL[3], "点击 按钮") == 2
    assert score_tool(ALL[5], "浏览器") == 0


def test_tool_search_starts_with_core_tools_and_search():
    search = create_tool_search(ALL, core=["web_search", "fetch_page"])
    assert [item.name for item in search.tools] == [
        "web_search",
        "fetch_page",
        "search_tools",
    ]
    assert search.deferred() == [
        "browser_open",
        "browser_click",
        "update_plan",
        "calculator",
    ]


def test_tool_search_appends_ranked_results_at_end():
    search = create_tool_search(ALL, core=["web_search"], max_results=2)
    result = run_tool_call(
        search.tools, search_call("浏览器 点击 browser"), ToolContext()
    )
    assert result.content == (
        "已加载 2 个工具，下一步可以直接调用：\n"
        "- browser_open：在浏览器里打开网页，可以点击和输入\n"
        "- browser_click：点击页面上的按钮或者链接"
    )
    assert [item.name for item in search.tools] == [
        "web_search",
        "search_tools",
        "browser_open",
        "browser_click",
    ]
    assert search.deferred() == ["fetch_page", "update_plan", "calculator"]


def test_tool_search_does_not_reload_and_lists_remaining_when_missing():
    search = create_tool_search(ALL, core=[])
    context = ToolContext()
    run_tool_call(search.tools, search_call("计划"), context)
    again = run_tool_call(search.tools, search_call("计划"), context)
    assert "没有找到和「计划」相关的工具" in again.content
    assert (
        "web_search、fetch_page、browser_open、browser_click、calculator"
        in again.content
    )
    assert [item.name for item in search.tools].count("update_plan") == 1


def test_agent_regenerates_tool_definitions_each_step():
    search = create_tool_search(ALL, core=["web_search"])
    model = ScriptedModel().queue(
        make_reply(tool_calls=[make_tool_call("search_tools", {"query": "计算"})]),
        make_reply(tool_calls=[make_tool_call("calculator", {})]),
        make_reply("算好了。"),
    )
    result = Agent(model, search.tools).run("算一下")
    assert [
        [tool["function"]["name"] for tool in request.tools]
        for request in model.requests
    ] == [
        ["web_search", "search_tools"],
        ["web_search", "search_tools", "calculator"],
        ["web_search", "search_tools", "calculator"],
    ]
    assert any(
        message.role == "tool" and message.content == "calculator 的结果"
        for message in result.messages
    )
