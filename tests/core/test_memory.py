from datetime import datetime, timedelta, timezone

import pytest

from delve.core.memory import (
    Memory,
    create_memory_store,
    find_secrets,
    memory_section,
    parse_memory,
    serialize_memory,
)


def make_clock():
    state = {"now": datetime(2026, 11, 2, 10, 0, 0, tzinfo=timezone.utc)}

    def now():
        return state["now"]

    def advance_days(days):
        state["now"] = state["now"] + timedelta(days=days)

    return now, advance_days


def test_find_secrets_detects_and_ignores_ordinary_content():
    assert find_secrets("我的 key 是 sk-abcdefghijklmnopqrstuvwx") == ["API Key"]
    assert find_secrets("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc") == ["令牌"]
    assert find_secrets("身份证 11010519491231002X") == ["身份证号"]
    assert find_secrets("卡号 6222021234567890123") == ["银行卡号"]
    assert find_secrets("电话 13812345678") == ["手机号"]
    assert (
        find_secrets("2026-11-02 发布 3.0 版本，端口 7443，每秒 12000 个请求，用户喜欢简短的回答")
        == []
    )


def test_serialize_and_parse_memory_roundtrip_and_invalid():
    memory = Memory(
        name="a",
        type="user",
        content="内容\n第二行",
        created="2026-11-01T00:00:00.000Z",
        updated="2026-11-02T00:00:00.000Z",
    )
    assert parse_memory("a", serialize_memory(memory)) == memory
    assert parse_memory("a", "没有元数据") is None
    assert parse_memory("a", "---\ntype: unknown\ncreated: x\nupdated: y\n---\n\n内容") is None


def test_remember_file_index_update_and_validation(tmp_path):
    now, advance = make_clock()
    store = create_memory_store(tmp_path / "memory", now)
    first = store.remember("prefers-short-answers", "user", "用户喜欢简短的回答")
    assert first.updated is False
    assert first.memory.created == "2026-11-02T10:00:00.000Z"
    assert "用户喜欢简短的回答" in (tmp_path / "memory" / "prefers-short-answers.md").read_text(encoding="utf-8")
    index = (tmp_path / "memory" / "MEMORY.md").read_text(encoding="utf-8")
    assert "- [prefers-short-answers](prefers-short-answers.md)（user）用户喜欢简短的回答" in index

    advance(3)
    second = store.remember("prefers-short-answers", "user", "改用更短的列表")
    assert second.updated is True
    assert second.memory.created == "2026-11-02T10:00:00.000Z"
    assert second.memory.updated == "2026-11-05T10:00:00.000Z"
    assert [item.content for item in store.list()] == ["改用更短的列表"]

    with pytest.raises(ValueError, match="短横线"):
        store.remember("Bad Name", "user", "x")
    with pytest.raises(ValueError, match="空"):
        store.remember("empty", "user", "  ")
    with pytest.raises(ValueError, match="太长"):
        store.remember("long", "user", "长" * 501)
    with pytest.raises(ValueError, match="API Key"):
        store.remember("key", "reference", "用户的 API Key 是 sk-abcdefghijklmnopqrstuvwx")
    assert not (tmp_path / "memory" / "key.md").exists()


def test_ttl_expiry_and_list_sort_and_broken_file(tmp_path):
    now, advance = make_clock()
    dir_path = tmp_path / "memory"
    store = create_memory_store(dir_path, now)
    store.remember("this-week", "project", "这周在准备发布", 7)
    store.remember("forever", "user", "用户叫小王")
    advance(6)
    assert [memory.name for memory in store.list()] == ["forever", "this-week"]
    advance(2)
    assert [memory.name for memory in store.list()] == ["forever"]
    assert not (dir_path / "this-week.md").exists()

    now2, advance2 = make_clock()
    dir2 = tmp_path / "memory2"
    store2 = create_memory_store(dir2, now2)
    store2.remember("first", "user", "第一条")
    advance2(1)
    store2.remember("second", "feedback", "第二条")
    (dir2 / "broken.md").write_text("被人改坏了", encoding="utf-8")
    assert [memory.name for memory in store2.list()] == ["second", "first"]
    assert create_memory_store(dir2 / "nope").list() == []


def test_search_forget_and_memory_section(tmp_path):
    now, _ = make_clock()
    store = create_memory_store(tmp_path / "memory", now)
    store.remember("deploy-k8s", "project", "项目用 Kubernetes 部署")
    store.remember("short", "user", "回答要简短")
    assert [memory.name for memory in store.search("kubernetes")] == ["deploy-k8s"]
    assert [memory.name for memory in store.search("k8s 部署")] == ["deploy-k8s"]
    assert store.search("python") == []

    assert store.forget("short") is True
    assert store.forget("short") is False
    assert "回答要简短" not in (tmp_path / "memory" / "MEMORY.md").read_text(encoding="utf-8")

    empty = create_memory_store(tmp_path / "empty", now)
    assert memory_section(empty) is None
    empty.remember("short", "user", "回答要简短")
    empty.remember("long", "project", "长" * 400)
    section = memory_section(empty, 100)
    assert section is not None
    assert section.label == "memory"
    assert section.priority == 5
    assert "- short（user）：回答要简短" in section.content
    assert "还有 1 条没列出：long" in section.content
