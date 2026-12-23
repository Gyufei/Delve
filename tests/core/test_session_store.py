from datetime import datetime, timezone

import pytest

from delve.core.session_store import (
    SavedSession,
    create_session_store,
    new_session_id,
    repair_history,
    title_of,
)
from delve.core.types import AssistantMessage, ToolCall, ToolCallFunction, ToolMessage, UserMessage
from delve.core.usage import Usage


def saved(session_id, updated, messages=None):
    messages = messages or [UserMessage(content="你好")]
    return SavedSession(
        id=session_id,
        title=title_of(messages),
        model="openai:m",
        messages=messages,
        usage=Usage(input_tokens=10, output_tokens=2),
        turns=1,
        created=updated,
        updated=updated,
    )


def call(call_id):
    return ToolCall(id=call_id, function=ToolCallFunction(name="calculator", arguments="{}"))


def test_new_session_id_and_title_of():
    assert new_session_id(datetime(2026, 11, 2, 10, 20, 30, tzinfo=timezone.utc)).startswith("20261102-102030-")
    import re
    assert re.match(r"^20261102-102030-[a-z0-9]{4}$", new_session_id(datetime(2026, 11, 2, 10, 20, 30, tzinfo=timezone.utc)))
    assert title_of(
        [
            UserMessage(content="<date>\n今天\n</date>\n\n潮汐协议是什么"),
        ]
    ) == "潮汐协议是什么"
    assert title_of([UserMessage(content="问" * 40)]) == f"{'问' * 30}…"
    assert title_of([]) == "（空会话）"


def test_save_load_list_and_errors(tmp_path):
    store = create_session_store(tmp_path / "sessions")
    session = saved("s1", "2026-11-02T10:00:00.000Z")
    store.save(session)
    assert store.load("s1") == session
    assert sorted(path.name for path in (tmp_path / "sessions").iterdir()) == ["s1.json"]

    list_store = create_session_store(tmp_path / "list")
    list_store.save(saved("old", "2026-11-01T00:00:00.000Z"))
    list_store.save(saved("new", "2026-11-02T00:00:00.000Z"))
    (tmp_path / "list" / "broken.json").write_text("{ 写到一半", encoding="utf-8")
    summaries = list_store.list()
    assert [item.id for item in summaries] == ["new", "old"]
    assert summaries[0].title == "你好"
    assert summaries[0].turns == 1
    assert summaries[0].updated == "2026-11-02T00:00:00.000Z"

    with pytest.raises(RuntimeError, match="/sessions"):
        store.load("nope")
    (tmp_path / "sessions" / "broken.json").write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError, match="文件坏了"):
        store.load("broken")
    with pytest.raises(ValueError, match="格式不对"):
        store.load("../../etc/passwd")


def test_repair_history_and_load_repairs(tmp_path):
    broken = [
        UserMessage(content="算一下"),
        AssistantMessage(tool_calls=[call("a"), call("b")]),
        ToolMessage(tool_call_id="a", content="1"),
    ]
    repaired = repair_history(broken)
    assert len(repaired) == 4
    assert repaired[3].role == "tool"
    assert repaired[3].tool_call_id == "b"
    assert "中断" in repaired[3].content
    assert len(broken) == 3
    complete = [*broken, ToolMessage(tool_call_id="b", content="2"), AssistantMessage(content="好了")]
    assert repair_history(complete) == complete

    store = create_session_store(tmp_path / "sessions")
    messages = [
        UserMessage(content="算一下"),
        AssistantMessage(tool_calls=[call("x")]),
    ]
    store.save(saved("crashed", "2026-11-02T00:00:00.000Z", messages))
    loaded = store.load("crashed")
    assert loaded.messages[-1].role == "tool"
    assert loaded.messages[-1].tool_call_id == "x"
