import json
from datetime import datetime, timezone
from types import SimpleNamespace

from pydantic import BaseModel

from delve.cli.research import research, unique_tools
from delve.core.memory import create_memory_store
from delve.core.prompts import ORCHESTRATOR_PROMPT, SUBAGENT_PROMPT
from delve.core.tool import define_tool
from delve.integrations.search import create_tavily_search
from delve.integrations.web import create_source_registry
from delve.llm.providers import create_model
from delve.rag.embeddings import create_openai_embedder, embedding_config_from_env
from delve.rag.hybrid import create_retriever
from delve.rag.indexer import index_directory
from delve.rag.vector_store import create_vector_store
from delve.tools import create_tools
from delve.tools.browser import BrowserToolsOptions, create_browser_tools
from delve.tools.calculator import calculator
from delve.tools.docs import DocsToolsOptions, create_docs_tools
from delve.tools.files import create_file_tools
from delve.tools.http import http_request
from delve.tools.memory import create_memory_tools
from delve.tools.web import create_web_tools
from tests.helpers.fake_browser import FakeBrowser, spa_states
from tests.helpers.web_fixture import API_KEY

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)
URL = "https://community.tide.example/qa"


def build_setup(tmp_path, web_fixture, docs_dir):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    sources = create_source_registry()
    search = create_tavily_search(
        API_KEY, base_url=f"{web_fixture.base}/tavily"
    )
    embedder = create_openai_embedder(embedding_config_from_env())
    store = create_vector_store(embedder.name)
    index_directory(docs_dir, store, embedder)
    docs_tools = create_docs_tools(
        DocsToolsOptions(
            root=docs_dir,
            retriever=create_retriever(store, embedder),
            sources=sources,
        )
    )
    memory = create_memory_store(tmp_path / "memory", lambda: NOW)
    tools = unique_tools(
        [
            calculator,
            *create_file_tools(str(workspace)),
            http_request,
            *create_web_tools(
                search=search,
                sources=sources,
                fetch_options={"allow_private": True},
            ),
            *docs_tools,
            *create_memory_tools(memory),
        ]
    )
    return SimpleNamespace(
        tools=tools, sources=sources, memory=memory, workspace=workspace
    )


def test_unique_tools_keeps_first_and_bare_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bare = create_tools(str(workspace), search=None, sources=create_source_registry())
    names = [tool.name for tool in bare]
    assert "web_search" not in names
    assert "search_docs" not in names
    assert "remember" not in names
    assert "fetch_page" in names

    class Empty(BaseModel):
        pass

    impostor = define_tool(
        name="calculator",
        description="假的",
        schema=Empty,
        execute=lambda _input, _context: "假的",
    )
    deduped = unique_tools([*bare, impostor])
    assert len([tool for tool in deduped if tool.name == "calculator"]) == 1
    assert next(tool for tool in deduped if tool.name == "calculator").description != "假的"


def test_research_searches_web_and_docs_and_cites(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    setup.memory.remember("prefers-short", "user", "用户喜欢简短的回答")
    mock_llm.reply(
        tool_calls=[{"name": "web_search", "arguments": {"query": "潮汐协议 3.0"}}]
    ).reply(
        tool_calls=[
            {
                "name": "fetch_page",
                "arguments": {"url": f"{web_fixture.base}/article.html"},
            }
        ]
    ).reply(
        tool_calls=[
            {
                "name": "search_docs",
                "arguments": {"query": "上线前的检查 证书", "mode": "keyword", "k": 1},
            }
        ]
    ).reply(
        content="潮汐协议 3.0 的默认端口改为 7443 [1]。上线前要确认证书没有过期 [3]。"
    )
    outcome = research(
        "潮汐协议 3.0 的默认端口是多少？上线前要检查什么？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
    )

    question = mock_llm.requests[0]["messages"][1]["content"]
    assert "今天是 2026-11-02" in question
    assert "用户喜欢简短的回答" in question
    assert "研究助手" in mock_llm.requests[0]["messages"][0]["content"]
    assert outcome.researched is True
    assert outcome.result.outcome == "ok"
    assert outcome.report.problems == []
    assert all(
        tool["function"]["name"] != "delegate_research"
        for tool in mock_llm.requests[0]["tools"]
    )
    assert (
        "来源：\n"
        f"[1] 潮汐协议 3.0 发布说明 {web_fixture.base}/article.html\n"
        "[3] 本地文档 guide/deploy.md" in outcome.text
    )


def supported(quote: str) -> str:
    return json.dumps(
        {"verdict": "supported", "quote": quote, "reason": "原文写了"},
        ensure_ascii=False,
    )


def test_research_uses_browser_tools_and_checks_citations(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    browser = FakeBrowser(spa_states(URL))
    browser_tools = create_browser_tools(
        BrowserToolsOptions(open=browser.open, sources=setup.sources)
    )
    tools = unique_tools([*setup.tools, *browser_tools.tools])
    mock_llm.reply(
        tool_calls=[{"name": "browser_open", "arguments": {"url": URL}}]
    ).reply(
        tool_calls=[{"name": "browser_click", "arguments": {"ref": "e3"}}]
    ).reply(content="默认最大连接数是多少？答：10000 [1]。")
    outcome = research(
        "默认最大连接数是多少？",
        model=create_model("openai"),
        tools=tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
    )
    names = [
        tool["function"]["name"] for tool in mock_llm.requests[0]["tools"]
    ]
    for expected in [
        "browser_open",
        "browser_click",
        "browser_type",
        "browser_read",
    ]:
        assert expected in names
    assert outcome.researched is True
    assert outcome.report.problems == []
    assert f"[1] 潮汐社区问答 {URL}" in outcome.text
    browser_tools.close()
    assert browser.log[-1] == "close"


def test_research_reports_bad_citations(tmp_path, mock_llm, web_fixture, docs_dir):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    mock_llm.reply(
        tool_calls=[{"name": "web_search", "arguments": {"query": "潮汐协议"}}]
    ).reply(content="默认端口是 7443。另见 [8]。")
    outcome = research(
        "默认端口是多少？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        now=lambda: NOW,
    )
    assert outcome.report.ok is False
    assert "[8] 不是查到过的来源" in outcome.report.problems
    assert any("7443" in problem for problem in outcome.report.problems)


def test_research_verify_revises_and_appends_references(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    mock_llm.reply(
        tool_calls=[
            {
                "name": "web_search",
                "arguments": {"query": "潮汐协议 3.0 性能"},
            }
        ]
    ).reply(content="3.0 的平均延迟是 15 毫秒 [1]。").reply(
        content="3.0 的平均延迟是 18 毫秒 [1]。"
    ).reply(content=supported("3.0 的平均延迟是 18 毫秒"))
    result = research(
        "3.0 快了多少？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
        verify={},
    )
    assert result.result.answer == "3.0 的平均延迟是 15 毫秒 [1]。"
    assert result.answer == "3.0 的平均延迟是 18 毫秒 [1]。"
    assert result.verification is not None
    assert result.verification.stopped == "verified"
    assert (
        result.usage.main.input_tokens
        == result.result.usage.input_tokens
        + result.verification.usage.input_tokens
    )
    assert result.text == (
        "3.0 的平均延迟是 18 毫秒 [1]。\n\n来源：\n"
        f"[1] 潮汐协议 3.0 性能测试报告 {web_fixture.base}/benchmark.html"
    )


def test_research_skips_verify_without_sources_or_option(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    mock_llm.reply(content="你好！")
    greeting = research(
        "你好",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
        verify={},
    )
    assert greeting.verification is None

    mock_llm.reply(
        tool_calls=[{"name": "web_search", "arguments": {"query": "潮汐"}}]
    ).reply(content="发布了 [1]。")
    outcome = research(
        "潮汐",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
    )
    assert outcome.verification is None
    assert len(mock_llm.requests) == 3


def test_research_with_subagents_shares_sources_and_usage(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    mock_llm.reply(
        tool_calls=[
            {
                "name": "delegate_research",
                "arguments": {
                    "tasks": [
                        {"question": "潮汐协议 3.0 的性能"},
                        {"question": "潮汐云托管 价格"},
                    ]
                },
            }
        ],
        usage={"prompt_tokens": 1000, "completion_tokens": 50},
    ).reply(
        tool_calls=[
            {
                "name": "web_search",
                "arguments": {"query": "潮汐协议 3.0 性能"},
            }
        ],
        match="子问题：潮汐协议 3.0",
        usage={"prompt_tokens": 300, "completion_tokens": 10},
    ).reply(
        content="3.0 的平均延迟是 18 毫秒 [1]。",
        match="子问题：潮汐协议 3.0",
        usage={"prompt_tokens": 600, "completion_tokens": 10},
    ).reply(
        tool_calls=[
            {
                "name": "web_search",
                "arguments": {"query": "潮汐云托管 价格"},
            }
        ],
        match="子问题：潮汐云托管",
        delay_ms=80,
        usage={"prompt_tokens": 300, "completion_tokens": 10},
    ).reply(
        content="专业版每月 499 元 [3]。",
        match="子问题：潮汐云托管",
        usage={"prompt_tokens": 600, "completion_tokens": 10},
    ).reply(
        content="3.0 的平均延迟是 18 毫秒 [1]，专业版每月 499 元 [3]。",
        usage={"prompt_tokens": 1500, "completion_tokens": 30},
    )
    outcome = research(
        "潮汐协议 3.0 的性能和托管价格？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
        subagents={},
    )

    main = [
        request
        for request in mock_llm.requests
        if request["messages"][0]["content"] == ORCHESTRATOR_PROMPT
    ]
    assert len(main) == 2
    assert "delegate_research" in [
        tool["function"]["name"] for tool in main[0]["tools"]
    ]
    subs = [
        request
        for request in mock_llm.requests
        if request["messages"][0]["content"] == SUBAGENT_PROMPT
    ]
    assert len(subs) == 4
    for request in subs:
        names = [tool["function"]["name"] for tool in request["tools"]]
        for excluded in [
            "write_file",
            "http_request",
            "remember",
            "forget",
            "delegate_research",
        ]:
            assert excluded not in names
    final_main = main[1]["messages"][-1]["content"]
    assert (
        "## 子问题 1：潮汐协议 3.0 的性能\n3.0 的平均延迟是 18 毫秒 [1]。"
        in final_main
    )
    assert (
        "## 子问题 2：潮汐云托管 价格\n专业版每月 499 元 [3]。" in final_main
    )
    assert "潮汐协议 3.0 于 2026 年 3 月发布……" not in final_main
    assert [item.status for item in outcome.subagents] == [
        "completed",
        "completed",
    ]
    assert outcome.usage.main.input_tokens == 2500
    assert outcome.usage.main.output_tokens == 80
    assert outcome.usage.subagents.input_tokens == 1800
    assert outcome.usage.subagents.output_tokens == 40
    assert outcome.usage.total.input_tokens == 4300
    assert outcome.usage.total.output_tokens == 120
    assert outcome.report.problems == []
    assert "[1] 潮汐协议 3.0 性能测试报告" in outcome.text
    assert "[3] 很长的文章" in outcome.text


def test_research_with_subagents_simple_question_stays_single(
    tmp_path, mock_llm, web_fixture, docs_dir
):
    setup = build_setup(tmp_path, web_fixture, docs_dir)
    mock_llm.reply(
        tool_calls=[
            {"name": "web_search", "arguments": {"query": "潮汐协议 3.0"}}
        ]
    ).reply(content="发布了 [1]。")
    outcome = research(
        "潮汐协议 3.0 发布了吗？",
        model=create_model("openai"),
        tools=setup.tools,
        sources=setup.sources,
        memory=setup.memory,
        now=lambda: NOW,
        subagents=True,
    )
    assert mock_llm.requests[0]["messages"][0]["content"] == ORCHESTRATOR_PROMPT
    assert outcome.subagents == []
    assert outcome.usage.subagents.input_tokens == 0
    assert outcome.usage.total == outcome.usage.main
