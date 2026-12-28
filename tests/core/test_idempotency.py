from pydantic import BaseModel, ConfigDict

from delve.core.idempotency import (
    CACHED_PREFIX,
    default_key,
    file_idempotency_store,
    idempotent,
    memory_idempotency_store,
)
from delve.core.tool import Tool


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = 0


def make_tool(name, execute, *, risk):
    return Tool(
        name=name,
        description=name,
        schema=Args,
        execute=execute,
        risk=risk,
    )


def test_idempotent_caches_only_successful_side_effect_tool_calls():
    store = memory_idempotency_store()
    calls = []

    def post(input, context):
        calls.append(("post", input.value))
        return f"已发送（第 {len(calls)} 次）"

    def read(input, context):
        calls.append(("read", input.value))
        return "读到"

    tools = idempotent(
        [
            make_tool("post", post, risk="irreversible"),
            make_tool("read", read, risk="read"),
        ],
        store,
    )
    post_tool, read_tool = tools
    first = post_tool.execute(Args(value=1), None)
    second = post_tool.execute(Args(value=1), None)
    assert first == "已发送（第 1 次）"
    assert second == CACHED_PREFIX + "已发送（第 1 次）"
    assert calls == [("post", 1)]

    assert post_tool.execute(Args(value=2), None) == "已发送（第 2 次）"
    assert read_tool.execute(Args(value=1), None) == "读到"
    assert read_tool.execute(Args(value=1), None) == "读到"
    assert store.size == 2
    assert [name for name, _ in calls].count("read") == 2


def test_idempotent_does_not_store_failed_calls_and_default_key_is_sorted():
    store = memory_idempotency_store()
    calls = []

    def maybe_fail(input, context):
        calls.append(input.value)
        if input.value == 1 and len(calls) == 1:
            raise RuntimeError("发送失败")
        return "已发送"

    tool = idempotent([make_tool("post", maybe_fail, risk="irreversible")], store)[0]
    try:
        tool.execute(Args(value=1), None)
    except RuntimeError:
        pass
    assert store.size == 0
    assert tool.execute(Args(value=1), None) == "已发送"
    assert store.size == 1

    assert default_key("t", {"b": 1, "a": {"d": 2, "c": 3}}) == 't:{"a":{"c":3,"d":2},"b":1}'
    assert default_key("t", Args(value=5)) == 't:{"value":5}'


def test_idempotent_skips_reads_for_tools_with_dynamic_risk():
    store = memory_idempotency_store()
    calls = []

    def request(input, context):
        calls.append(input.value)
        return f"响应 {len(calls)}"

    tool = idempotent(
        [
            make_tool(
                "http_request",
                request,
                risk=lambda input: "read" if input.value == 0 else "irreversible",
            )
        ],
        store,
    )[0]
    assert tool.execute(Args(value=0), None) == "响应 1"
    assert tool.execute(Args(value=0), None) == "响应 2"
    assert tool.execute(Args(value=1), None) == "响应 3"
    assert tool.execute(Args(value=1), None) == CACHED_PREFIX + "响应 3"
    assert store.size == 1


def test_file_idempotency_store_persists_across_processes(tmp_path):
    path = tmp_path / "nested" / "idempotency.json"
    first_store = file_idempotency_store(path)
    first_tool = idempotent(
        [make_tool("post", lambda input, context: "已发送", risk="irreversible")],
        first_store,
    )[0]
    assert first_tool.execute(Args(value=1), None) == "已发送"

    second_store = file_idempotency_store(path)
    second_tool = idempotent(
        [make_tool("post", lambda input, context: "不该执行", risk="irreversible")],
        second_store,
    )[0]
    assert second_tool.execute(Args(value=1), None) == CACHED_PREFIX + "已发送"
    assert second_store.size == 1
