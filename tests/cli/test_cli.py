import io
import json
import re
import shutil
from datetime import datetime, timezone
from delve.cli.app import run_cli
from delve.integrations.search import create_tavily_search
from tests.helpers.fake_browser import FakeBrowser, spa_states
from tests.helpers.web_fixture import API_KEY

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)
URL = "https://community.tide.example/qa"


def run_cli_text(lines, workspace, *, search=None, **kwargs):
    input_stream = io.StringIO("\n".join(lines) + "\n")
    output_stream = io.StringIO()
    session = run_cli(
        input_stream,
        output_stream,
        str(workspace),
        provider="openai",
        search=search,
        now=lambda: NOW,
        **kwargs,
    )
    return output_stream.getvalue(), session


def test_multi_turn_streams_usage_and_exit_totals(workspace, mock_llm):
    mock_llm.reply(content="你好！有什么可以帮你？").reply(
        content="我记得你说了「你好」。"
    )
    text, session = run_cli_text(
        ["你好", "我刚才说了什么？", "/exit"], workspace
    )
    assert "delve · openai:mock-model" in text
    assert "你好！有什么可以帮你？" in text
    assert "我记得你说了「你好」。" in text
    assert re.search(r"输入 \d+ tokens", text)
    assert "再见" in text
    assert session.turns == 2
    assert [message["role"] for message in mock_llm.requests[1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


def test_eof_exits_cleanly(workspace, mock_llm):
    mock_llm.reply(content="好的。")
    text, _ = run_cli_text(["你好"], workspace)
    assert "再见" in text


def test_tool_calls_are_displayed(workspace, mock_llm):
    mock_llm.reply(
        tool_calls=[{"name": "calculator", "arguments": {"expression": "6 * 7"}}]
    ).reply(content="是 42。")
    text, _ = run_cli_text(["6 乘 7 是多少？", "/exit"], workspace)
    assert "✓ calculator" in text
    assert "42" in text


def test_help_and_unknown_command(workspace, mock_llm):
    text, _ = run_cli_text(["/help", "/foo", "/exit"], workspace)
    for command in ["/model", "/cost", "/plan", "/clear", "/verify", "/deep", "/exit"]:
        assert command in text
    assert "不认识的命令" in text
    assert mock_llm.requests == []


def test_cost_shows_turns_and_usage(workspace, mock_llm):
    mock_llm.reply(
        content="好的。", usage={"prompt_tokens": 120, "completion_tokens": 3}
    )
    text, _ = run_cli_text(["你好", "/cost", "/exit"], workspace)
    assert re.search(r"1 轮 · 输入 120 tokens", text)


def test_clear_starts_new_history(workspace, mock_llm):
    mock_llm.reply(content="一").reply(content="二")
    text, _ = run_cli_text(["第一个话题", "/clear", "第二个话题", "/exit"], workspace)
    assert "已开始新的对话" in text
    assert [message["role"] for message in mock_llm.requests[1]["messages"]] == [
        "system",
        "user",
    ]


def test_model_switches_protocol_and_keeps_history(workspace, mock_llm):
    mock_llm.reply(content="你好！").reply(content="换了协议，我还记得。")
    text, session = run_cli_text(
        [
            "/model",
            "你好",
            "/model anthropic",
            "你还记得吗？",
            "/model gemini",
            "/exit",
        ],
        workspace,
    )
    assert "openai:mock-model" in text
    assert "anthropic:mock-model" in text
    assert "不认识的协议" in text
    assert len(mock_llm.anthropic_requests) == 1
    assert len(mock_llm.anthropic_requests[0]["messages"]) == 3
    assert session.model.name == "anthropic:mock-model"


def test_write_file_approval_yes(workspace, mock_llm):
    mock_llm.reply(
        tool_calls=[
            {
                "name": "write_file",
                "arguments": {"path": "note.txt", "content": "买牛奶"},
            }
        ]
    ).reply(content="写好了。")
    text, _ = run_cli_text(["帮我记一下：买牛奶", "y", "/exit"], workspace)
    assert "write_file" in text
    assert "允许吗？" in text
    assert (workspace / "note.txt").read_text(encoding="utf-8") == "买牛奶"


def test_write_file_approval_no_or_enter(workspace, mock_llm):
    write_call = {
        "tool_calls": [
            {
                "name": "write_file",
                "arguments": {"path": "note.txt", "content": "买牛奶"},
            }
        ]
    }
    mock_llm.reply(write_call).reply(content="好的，没有写。").reply(
        write_call
    ).reply(content="好的，没有写。")
    run_cli_text(
        ["帮我记一下：买牛奶", "n", "再试一次", "", "/exit"], workspace
    )
    assert not (workspace / "note.txt").exists()
    tool_messages = [
        message
        for request in mock_llm.requests
        for message in request["messages"]
        if message["role"] == "tool"
    ]
    assert tool_messages
    assert all("没有同意" in message.get("content", "") for message in tool_messages)


def test_memory_persists_across_cli_runs(workspace, mock_llm):
    mock_llm.reply(
        tool_calls=[
            {
                "name": "remember",
                "arguments": {
                    "name": "prefers-k8s",
                    "type": "user",
                    "content": "用户用 Kubernetes 部署",
                },
            }
        ]
    ).reply(content="记住了。")
    first, _ = run_cli_text(
        ["我们用 Kubernetes 部署，记住", "/memory", "/exit"], workspace
    )
    assert "✓ remember" in first
    assert "- prefers-k8s（user）：用户用 Kubernetes 部署" in first

    mock_llm.reply(content="你们用 Kubernetes。")
    run_cli_text(["我们用什么部署？", "/exit"], workspace)
    question = mock_llm.requests[-1]["messages"][-1]["content"]
    assert "<memory>" in question
    assert "用户用 Kubernetes 部署" in question


def test_sessions_list_and_resume(workspace, mock_llm):
    mock_llm.reply(content="记住了，是 4729。")
    run_cli_text(["记住数字 4729", "/exit"], workspace)

    text, _ = run_cli_text(["/sessions", "/exit"], workspace)
    match = re.search(
        r"(\d{8}-\d{6}-[a-z0-9]+)\s+2026-11-02 10:00\s+1 轮\s+记住数字 4729",
        text,
    )
    assert match is not None
    session_id = match.group(1)

    mock_llm.reply(content="是 4729。")
    resumed, _ = run_cli_text(
        [f"/resume {session_id}", "我让你记住的数字是多少？", "/exit"],
        workspace,
    )
    assert "已恢复会话" in resumed
    sent = mock_llm.requests[-1]["messages"]
    assert any("记住数字 4729" in message.get("content", "") for message in sent)


def test_startup_resume_failure(workspace, mock_llm):
    text, _ = run_cli_text(["/exit"], workspace, resume="no-such-session")
    assert "恢复失败" in text
    assert "开始新的对话" in text


def test_context_and_cost_cache_hit_rate(workspace, mock_llm):
    mock_llm.reply(
        content="你好！",
        usage={
            "prompt_tokens": 1000,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 600},
        },
    )
    text, _ = run_cli_text(["你好", "/context", "/cost", "/exit"], workspace)
    assert "今天是 2026-11-02" in mock_llm.requests[0]["messages"][1]["content"]
    assert re.search(r"system prompt\s+\d+ tokens", text)
    assert re.search(r"工具定义\s+\d+ tokens", text)
    assert "缓存命中率 60%" in text


def test_compact_command(workspace, mock_llm):
    mock_llm.reply(content="一号回答").reply(content="二号回答").reply(
        content="三号回答"
    ).reply(content="## 用户的目标\n测试压缩")
    text, _ = run_cli_text(["一", "二", "三", "/compact", "/exit"], workspace)
    assert re.search(r"把较早的 1 轮对话压缩成了摘要", text)


def test_plan_updates_show_full_plan_and_plan_command(workspace, mock_llm):
    def steps(statuses):
        return [
            {"content": content, "status": status}
            for content, status in zip(["查端口", "查性能"], statuses)
        ]

    mock_llm.reply(
        tool_calls=[
            {
                "name": "update_plan",
                "arguments": {
                    "steps": steps(["in_progress", "pending"])
                },
            }
        ]
    ).reply(
        tool_calls=[
            {
                "name": "update_plan",
                "arguments": {
                    "steps": steps(["completed", "in_progress"])
                },
            }
        ]
    ).reply(content="好的。")
    text, _ = run_cli_text(
        ["潮汐协议 3.0 怎么样？", "/plan", "/exit"], workspace
    )
    assert "✓ 计划\n  [>] 查端口\n  [ ] 查性能\n  进度：0/2" in text
    assert "✓ 计划\n  [x] 查端口\n  [>] 查性能\n  进度：1/2" in text
    assert re.search(r"/plan\n\[x\] 查端口\n\[>\] 查性能\n进度：1/2", text)


def test_plan_command_without_plan(workspace, mock_llm):
    text, _ = run_cli_text(["/plan", "/exit"], workspace)
    assert "还没有计划" in text


def test_clear_resets_plan(workspace, mock_llm):
    mock_llm.reply(
        tool_calls=[
            {
                "name": "update_plan",
                "arguments": {
                    "steps": [
                        {"content": "查端口", "status": "in_progress"},
                        {"content": "查性能", "status": "pending"},
                    ]
                },
            }
        ]
    ).reply(content="好的。")
    text, _ = run_cli_text(
        ["潮汐协议 3.0 怎么样？", "/clear", "/plan", "/exit"], workspace
    )
    assert "还没有计划" in text


def test_web_search_references_and_sources(workspace, mock_llm, web_fixture):
    search = create_tavily_search(
        API_KEY, base_url=f"{web_fixture.base}/tavily"
    )
    mock_llm.reply(
        tool_calls=[{"name": "web_search", "arguments": {"query": "潮汐协议"}}]
    ).reply(content="潮汐协议 3.0 在 2026 年 3 月发布 [1]，另见 [7]。")
    text, _ = run_cli_text(
        ["潮汐协议什么时候发布的？", "/sources", "/exit"],
        workspace,
        search=search,
    )
    assert "搜索 tavily" in text
    assert (
        f"来源：\n[1] 潮汐协议 3.0 发布说明 {web_fixture.base}/article.html"
        in text
    )
    assert "[7] 不是查到过的来源" in text
    assert f"[2] 很长的文章 {web_fixture.base}/long.html" in text


def test_docs_and_web_sources_in_cli(
    workspace, tmp_path, monkeypatch, mock_llm, web_fixture, docs_dir
):
    docs = tmp_path / "docs"
    shutil.copytree(docs_dir, docs)
    monkeypatch.setenv("DOCS_DIR", str(docs))
    search = create_tavily_search(
        API_KEY, base_url=f"{web_fixture.base}/tavily"
    )
    mock_llm.reply(
        tool_calls=[{"name": "web_search", "arguments": {"query": "潮汐协议"}}]
    ).reply(
        tool_calls=[
            {"name": "grep_docs", "arguments": {"pattern": "tide reload"}},
            {"name": "read_doc", "arguments": {"path": "guide/config.md"}},
        ]
    ).reply(
        content="潮汐协议 3.0 已经发布 [1]，改完配置要执行 tide reload [3]。"
    )
    text, _ = run_cli_text(
        ["潮汐协议怎么样？", "/sources", "/exit"], workspace, search=search
    )
    assert "delve ·" in text
    assert "搜索 tavily" in text
    assert "本地文档" in text
    assert (
        f"来源：\n[1] 潮汐协议 3.0 发布说明 {web_fixture.base}/article.html\n"
        "[3] 本地文档 guide/config.md" in text
    )
    assert "引用检查" not in text


def test_research_command_checks_citations(
    workspace, tmp_path, monkeypatch, mock_llm, web_fixture, docs_dir
):
    docs = tmp_path / "docs"
    shutil.copytree(docs_dir, docs)
    monkeypatch.setenv("DOCS_DIR", str(docs))
    search = create_tavily_search(
        API_KEY, base_url=f"{web_fixture.base}/tavily"
    )
    mock_llm.reply(
        tool_calls=[{"name": "web_search", "arguments": {"query": "潮汐协议"}}]
    ).reply(content="默认端口是 7443。")
    text, _ = run_cli_text(
        ["/research 默认端口是多少？", "/exit"], workspace, search=search
    )
    assert "引用检查：" in text
    assert "没有任何引用" in text
    assert "本次研究：" in text


def test_research_without_research_tools_skips_citation_check(workspace, mock_llm):
    mock_llm.reply(content="你好！我有 3 种查资料的办法。")
    text, _ = run_cli_text(["/research 你好", "/exit"], workspace)
    assert "引用检查" not in text
    assert "本次研究：" in text


def test_research_subagents_command_reports_progress_and_usage(
    workspace, mock_llm, web_fixture
):
    search = create_tavily_search(
        API_KEY, base_url=f"{web_fixture.base}/tavily"
    )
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
    text, _ = run_cli_text(
        ["/research --subagents 潮汐协议 3.0 的性能和托管价格？", "/exit"],
        workspace,
        search=search,
    )
    assert "↳ 子 Agent 1：" in text
    assert "↳ 子 Agent 2 完成" in text
    assert "主 Agent：输入 2500 tokens" in text
    assert "子 Agent：输入 1800 tokens" in text
    assert "合计：输入 4300 tokens" in text
    assert "499" in text


def test_verify_command_checks_last_answer(workspace, mock_llm, web_fixture):
    search = create_tavily_search(
        API_KEY, base_url=f"{web_fixture.base}/tavily"
    )
    mock_llm.reply(
        tool_calls=[{"name": "web_search", "arguments": {"query": "潮汐协议 3.0"}}]
    ).reply(
        content="潮汐协议 3.0 于 2026 年 3 月发布 [1]。"
    ).reply(
        content=json.dumps(
            {
                "verdict": "supported",
                "quote": "潮汐协议 3.0 于 2026 年 3 月发布",
                "reason": "原文写了",
            },
            ensure_ascii=False,
        )
    )
    text, _ = run_cli_text(
        ["潮汐协议 3.0 什么时候发布？", "/verify", "/exit"],
        workspace,
        search=search,
    )
    assert "核查中……" in text
    assert (
        "✓ 潮汐协议 3.0 于 2026 年 3 月发布 [1]。\n"
        "核查了 1 句，1 句有来源支撑" in text
    )


def test_browser_tools_are_wired_and_closed(workspace, mock_llm):
    browser = FakeBrowser(spa_states(URL))
    mock_llm.reply(
        tool_calls=[{"name": "browser_open", "arguments": {"url": URL}}]
    ).reply(content="默认最大连接数是多少？答：10000 [1]。")
    text, _ = run_cli_text(
        ["默认最大连接数是多少？", "/exit"], workspace, browser=browser
    )
    assert "浏览器 本机 Chrome" in text
    assert "✓ browser_open" in text
    tool_messages = [
        message.get("content", "")
        for message in mock_llm.requests[-1]["messages"]
        if message["role"] == "tool"
    ]
    assert any("加载更多" in content for content in tool_messages)
    assert f"来源：\n[1] 潮汐社区问答 {URL}" in text
    assert browser.log == [f"goto {URL}", "close"]


def test_verify_command_without_answer(workspace, mock_llm):
    text, _ = run_cli_text(["/verify", "/exit"], workspace)
    assert "还没有可以核查的回答" in text
