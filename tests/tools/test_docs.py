import pytest

from delve.core.agent import Agent
from delve.core.tool import ToolContext, run_tool_call, to_tool_definition
from delve.llm.providers import create_model
from delve.rag.embeddings import create_openai_embedder, embedding_config_from_env
from delve.rag.hybrid import create_retriever
from delve.rag.indexer import index_directory
from delve.rag.rerank import create_llm_reranker
from delve.rag.vector_store import create_vector_store
from delve.integrations.web import create_source_registry
from delve.tools.docs import DocsToolsOptions, create_docs_tools
from tests.helpers.fake_model import ScriptedModel, make_reply, make_tool_call


def build_retriever(docs_dir):
    embedder = create_openai_embedder(embedding_config_from_env())
    store = create_vector_store(embedder.name)
    index_directory(docs_dir, store, embedder)
    return create_retriever(store, embedder)


def runner(tools):
    def run(name, args):
        return run_tool_call(tools, make_tool_call(name, args), ToolContext())

    return run


def test_search_docs_returns_numbered_snippets(docs_dir, mock_llm):
    retriever = build_retriever(docs_dir)
    run = runner(create_docs_tools(DocsToolsOptions(root=docs_dir, retriever=retriever)))
    result = run("search_docs", {"query": "TIDE_E2077", "mode": "keyword", "k": 2})
    assert result.outcome == "ok"
    assert result.content.startswith("找到 1 段：")
    assert "[1] ops/errors.md · 错误码" in result.content
    assert "熔断" in result.content
    assert "read_doc" in result.content


def test_search_docs_registers_sources(docs_dir, mock_llm):
    retriever = build_retriever(docs_dir)
    sources = create_source_registry()
    sources.add("https://example.com", "先登记的网页")
    run = runner(create_docs_tools(DocsToolsOptions(root=docs_dir, retriever=retriever, sources=sources)))
    result = run("search_docs", {"query": "握手 重试 超时", "k": 3})
    config = next(item for item in sources.list() if item.url == "doc:guide/config.md")
    assert config.id > 1
    assert f"[{config.id}] guide/config.md" in result.content


def test_search_docs_no_results_and_fixed_mode(docs_dir, mock_llm):
    retriever = build_retriever(docs_dir)
    tools = create_docs_tools(DocsToolsOptions(root=docs_dir, retriever=retriever))
    result = runner(tools)("search_docs", {"query": "zzzz", "mode": "keyword"})
    assert "grep_docs" in result.content

    search = create_docs_tools(DocsToolsOptions(root=docs_dir, retriever=retriever, mode="keyword"))[0]
    assert list(to_tool_definition(search)["function"]["parameters"]["properties"].keys()) == ["query", "k"]


def test_search_docs_uses_reranker_when_configured(docs_dir, mock_llm):
    retriever = build_retriever(docs_dir)
    reranker = create_llm_reranker(ScriptedModel().queue(make_reply('{"ranking":[2]}')))
    tools = create_docs_tools(DocsToolsOptions(root=docs_dir, retriever=retriever, reranker=reranker))
    result = runner(tools)("search_docs", {"query": "证书", "k": 1})
    assert result.outcome == "ok"
    assert result.content.startswith("找到 1 段")


def test_grep_docs_and_read_doc(docs_dir, mock_llm):
    retriever = build_retriever(docs_dir)
    run = runner(create_docs_tools(DocsToolsOptions(root=docs_dir, retriever=retriever)))

    literal = run("grep_docs", {"pattern": "tide_e1042"})
    assert literal.content.startswith("ops/errors.md:") and "| TIDE_E1042" in literal.content
    regex = run("grep_docs", {"pattern": r"handshake\.\w+", "regex": True})
    assert "guide/config.md:" in regex.content and "handshake.retries" in regex.content
    assert run("grep_docs", {"pattern": "[", "regex": True}).is_error is True

    doc = run("read_doc", {"path": "ops/oncall.md"})
    assert "tide rollback" in doc.content
    assert run("read_doc", {"path": "../qa.ts"}).is_error is True
    assert "search_docs" in run("read_doc", {"path": "nope.md"}).content


def test_docs_register_source_content(docs_dir, mock_llm):
    retriever = build_retriever(docs_dir)
    sources = create_source_registry()
    run = runner(
        create_docs_tools(
            DocsToolsOptions(root=docs_dir, retriever=retriever, sources=sources)
        )
    )
    run("search_docs", {"query": "TIDE_E2077", "mode": "keyword", "k": 1})
    searched = next(
        item for item in sources.list() if item.url == "doc:ops/errors.md"
    )
    assert searched.content and "TIDE_E2077" in searched.content
    run("read_doc", {"path": "guide/config.md"})
    read = next(
        item for item in sources.list() if item.url == "doc:guide/config.md"
    )
    assert read.content and "handshake.retries" in read.content


def test_agent_can_search_then_grep_docs(docs_dir, mock_llm):
    retriever = build_retriever(docs_dir)
    tools = create_docs_tools(DocsToolsOptions(root=docs_dir, retriever=retriever))
    mock_llm.reset()
    mock_llm.reply(tool_calls=[{"name": "search_docs", "arguments": {"query": "熔断 错误码"}}])
    mock_llm.reply(tool_calls=[{"name": "grep_docs", "arguments": {"pattern": "TIDE_E2077"}}])
    mock_llm.reply(content="TIDE_E2077 表示熔断已打开。")
    result = Agent(create_model("openai"), tools).run("TIDE_E2077 是什么？")
    assert "熔断" in result.answer
    assert "ops/errors.md:" in mock_llm.requests[2]["messages"][-1]["content"]
