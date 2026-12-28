from datetime import datetime, timezone

from delve.core.memory import create_memory_store
from delve.core.permissions import DEFAULT_POLICY
from delve.core.tool import ToolContext, run_tool_call
from delve.tools.memory import create_memory_tools
from tests.helpers.fake_model import make_tool_call


def setup(tmp_path):
    store = create_memory_store(
        tmp_path / "memory", lambda: datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)
    )
    tools = create_memory_tools(store)

    def run(name, args):
        return run_tool_call(
            tools,
            make_tool_call(name, args),
            ToolContext(policy=DEFAULT_POLICY),
        )

    return store, run


def test_remember_update_recall_forget(tmp_path):
    store, run = setup(tmp_path)
    assert run("remember", {"name": "prefers-short", "type": "user", "content": "回答要简短"}).content == "已记下记忆 prefers-short"
    assert store.list()[0].content == "回答要简短"

    assert run("remember", {"name": "prefers-short", "type": "user", "content": "用列表回答"}).content == "已更新记忆 prefers-short"
    recall = run("recall", {"query": "列表"})
    assert "- prefers-short（user，更新于 2026-11-02）：用列表回答" in recall.content
    assert "prefers-short" in run("recall", {"query": ""}).content

    assert run("forget", {"name": "prefers-short"}).content == "已忘掉 prefers-short"
    missing = run("forget", {"name": "prefers-short"})
    assert missing.content == "没有名为 prefers-short 的记忆。用 recall 看看有哪些"
    assert run("recall", {"query": ""}).content == "还没有任何记忆"
    assert run("recall", {"query": "不存在"}).content == "没有和「不存在」相关的记忆"


def test_remember_validation_and_secrets(tmp_path):
    store, run = setup(tmp_path)
    bad_type = run("remember", {"name": "x", "type": "unknown", "content": "内容"})
    assert bad_type.is_error
    secret = run(
        "remember",
        {"name": "key", "type": "reference", "content": "API Key 是 sk-abcdefghijklmnopqrstuvwx"},
    )
    assert secret.is_error
    assert "API Key" in secret.content
    assert store.list() == []
