import json
from datetime import datetime, timezone
from types import SimpleNamespace

from pydantic import BaseModel

from delve.cli.research import research, unique_tools
from delve.core.memory import create_memory_store
from delve.core.tool import define_tool
from delve.integrations.search import create_tavily_search
from delve.integrations.web import create_source_registry
from delve.llm.providers import create_model
from delve.rag.embeddings import create_openai_embedder, embedding_config_from_env
from delve.rag.hybrid import create_retriever
from delve.rag.indexer import index_directory
from delve.rag.vector_store import create_vector_store
from delve.tools import create_tools
from delve.tools.calculator import calculator
from delve.tools.docs import DocsToolsOptions, create_docs_tools
from delve.tools.files import create_file_tools
from delve.tools.http import http_request
from delve.tools.memory import create_memory_tools
from delve.tools.web import create_web_tools
from tests.helpers.web_fixture import API_KEY

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)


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
