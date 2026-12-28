from pydantic import BaseModel, ConfigDict, Field

from delve.core.memory import create_memory_store
from delve.core.permissions import (
    DEFAULT_POLICY,
    PermissionPolicy,
    decide,
    risk_of,
)
from delve.core.tool import (
    ToolContext,
    define_tool,
    run_tool_call,
)
from delve.tools.calculator import calculator
from delve.tools.files import create_file_tools
from delve.tools.http import HttpRequestInput, http_request
from delve.tools.memory import create_memory_tools
from tests.helpers.fake_model import make_tool_call


class ThingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str = Field(default="GET")


def make(name: str, **extra):
    return define_tool(
        name=name,
        description=name,
        schema=ThingInput,
        execute=lambda input, _context: f"{name} {input.method} 执行了",
        **extra,
    )


read = make("read_thing")
write = make("write_thing", risk="write")
send = make(
    "send_thing",
    risk=lambda input: "irreversible" if input.method == "POST" else "read",
)
legacy = make("legacy_thing", requires_approval=True)


def call(name: str, arguments: dict | None = None):
    return make_tool_call(name, arguments or {})


def test_risk_of_uses_declared_or_legacy_approval():
    assert risk_of(write, ThingInput()) == "write"
    assert risk_of(send, ThingInput(method="POST")) == "irreversible"
    assert risk_of(send, ThingInput(method="GET")) == "read"
    assert risk_of(legacy, ThingInput()) == "write"
    assert risk_of(read, ThingInput()) == "read"


def test_decide_prefers_tool_override_then_risk_level():
    policy = PermissionPolicy(
        read="allow",
        write="ask",
        irreversible="deny",
        tools={"write_thing": "allow"},
    )
    assert decide(policy, read, ThingInput()) == "allow"
    assert decide(policy, write, ThingInput()) == "allow"
    assert decide(policy, legacy, ThingInput()) == "ask"
    assert decide(policy, send, ThingInput(method="POST")) == "deny"


def test_decide_applies_grants_except_irreversible():
    grants = {"legacy_thing", "send_thing"}
    assert decide(DEFAULT_POLICY, legacy, ThingInput(), grants) == "allow"
    assert decide(DEFAULT_POLICY, send, ThingInput(method="POST"), grants) == "ask"


def test_builtin_tool_risks_and_default_policy(tmp_path):
    files = {tool.name: tool for tool in create_file_tools(str(tmp_path))}
    memory = {
        tool.name: tool
        for tool in create_memory_tools(
            create_memory_store(tmp_path / "memory")
        )
    }
    assert risk_of(files["write_file"], {}) == "write"
    assert (
        risk_of(
            http_request,
            HttpRequestInput(
                url="https://a.example", method="POST", body="{}"
            ),
        )
        == "irreversible"
    )
    assert (
        risk_of(
            http_request,
            HttpRequestInput(
                url="https://a.example", method="GET", body=None
            ),
        )
        == "read"
    )
    assert risk_of(calculator, {"expression": "1 + 1"}) == "read"
    assert risk_of(memory["remember"], {}) == "write"
    assert risk_of(memory["forget"], {}) == "write"
    assert risk_of(memory["recall"], {}) == "read"
    assert DEFAULT_POLICY.tools["remember"] == "allow"
    assert DEFAULT_POLICY.tools["forget"] == "allow"


def test_run_tool_call_handles_allow_ask_and_deny():
    tools = [read, write, send, legacy]
    asked: list[str] = []

    def confirm(request) -> bool:
        asked.append(f"{request.tool} {request.risk}")
        return True

    context = ToolContext(
        policy=PermissionPolicy(irreversible="deny", tools={"write_thing": "allow"}),
        confirm=confirm,
    )
    assert run_tool_call(tools, call("read_thing"), context).content == "read_thing GET 执行了"
    assert run_tool_call(tools, call("write_thing"), context).content == "write_thing GET 执行了"
    denied = run_tool_call(
        tools,
        call("send_thing", {"method": "POST"}),
        ToolContext(
            policy=PermissionPolicy(irreversible="deny"),
            confirm=confirm,
        ),
    )
    assert denied.outcome == "blocked"
    assert denied.code == "permission_denied"
    assert "权限策略不允许" in denied.content
    assert asked == []

    asked.clear()
    context = ToolContext(
        policy=PermissionPolicy(irreversible="deny"),
        confirm=confirm,
    )
    assert run_tool_call(tools, call("write_thing"), context).content == "write_thing GET 执行了"
    assert asked == ["write_thing write"]


def test_run_tool_call_without_policy_keeps_legacy_approval():
    asked: list[str] = []

    def confirm(request) -> bool:
        asked.append(request.tool)
        return False

    context = ToolContext(confirm=confirm)
    run_tool_call([legacy], call("legacy_thing"), context)
    run_tool_call([read], call("read_thing"), context)
    assert asked == ["legacy_thing"]


def test_run_tool_call_pauses_or_refuses_when_approval_missing():
    paused = run_tool_call(
        [write],
        call("write_thing"),
        ToolContext(policy=DEFAULT_POLICY, pausable=True),
    )
    assert paused.content == ""
    assert not paused.is_error
    assert paused.interrupt is not None
    assert paused.interrupt.kind == "approval"
    assert paused.interrupt.tool == "write_thing"
    assert paused.interrupt.input == {"method": "GET"}
    assert paused.interrupt.risk == "write"

    refused = run_tool_call(
        [write],
        call("write_thing"),
        ToolContext(policy=DEFAULT_POLICY),
    )
    assert refused.outcome == "blocked"
    assert refused.code == "permission_denied"
    assert "用户没有同意" in refused.content
