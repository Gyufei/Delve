import io
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from mcp import types as mcp_types

from delve.cli.app import run_cli
from delve.core.agent import Agent
from delve.core.tool import ToolContext, run_tool_call, to_tool_definition
from delve.integrations.mcp.config import expand_env, load_mcp_config, parse_mcp_config
from delve.integrations.mcp.host import connect_mcp_servers
from delve.integrations.mcp.tools import format_tool_result, tool_name, wrap_mcp_tool
from delve.llm.providers import create_model
from tests.helpers.fake_model import make_tool_call

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "mcp_server.py"


def stdio_server() -> dict:
    return {"command": sys.executable, "args": [str(FIXTURE)]}


def confirm_all(_request):
    return True


def test_expand_env_and_nested_parse():
    assert expand_env("Bearer ${TOKEN}", {"TOKEN": "abc"}) == "Bearer abc"
    with pytest.raises(ValueError, match="MISSING_TOKEN"):
        expand_env("${MISSING_TOKEN}", {})

    config = parse_mcp_config(
        {
            "mcpServers": {
                "local": {
                    "command": "node",
                    "args": ["server.js", "--key=${KEY}"],
                    "env": {"API_KEY": "${KEY}"},
                },
                "remote": {
                    "url": "https://mcp.example.com/mcp",
                    "headers": {"Authorization": "Bearer ${KEY}"},
                    "protocol": "legacy",
                },
            }
        },
        {"KEY": "k-1"},
    )
    local = config.mcp_servers["local"]
    assert local.args == ["server.js", "--key=k-1"]
    assert local.env == {"API_KEY": "k-1"}
    assert local.trust is False
    assert local.protocol == "auto"
    remote = config.mcp_servers["remote"]
    assert remote.headers == {"Authorization": "Bearer k-1"}
    assert remote.protocol == "legacy"


def test_parse_errors_and_load_config(tmp_path):
    with pytest.raises(ValueError, match="名字"):
        parse_mcp_config({"mcpServers": {"bad name": {"command": "x"}}})
    with pytest.raises(ValueError, match="mcpServers"):
        parse_mcp_config({"servers": {}})
    with pytest.raises(ValueError, match="protocol"):
        parse_mcp_config({"mcpServers": {"a": {"command": "x", "protocol": "new"}}})
    with pytest.raises(ValueError, match="url"):
        parse_mcp_config({"mcpServers": {"a": {"url": "ftp://example.com"}}})

    assert load_mcp_config(tmp_path / "mcp.json") is None
    broken = tmp_path / "broken.json"
    broken.write_text("{ mcpServers: ", encoding="utf-8")
    with pytest.raises(ValueError, match="不是合法的 JSON"):
        load_mcp_config(broken)
    valid = tmp_path / "valid.json"
    valid.write_text('{"mcpServers":{"a":{"command":"x"}}}', encoding="utf-8")
    assert load_mcp_config(valid).mcp_servers["a"].command == "x"


def test_tool_name_prefix_normalization_and_limit():
    assert tool_name("github", "create_issue") == "github__create_issue"
    assert tool_name("notes", "search.notes v2") == "notes__search_notes_v2"
    assert len(tool_name("s", "x" * 100)) == 64


def test_format_tool_result_blocks_and_structured_fallback():
    result = mcp_types.CallToolResult(
        content=[
            mcp_types.TextContent(text="第一段"),
            mcp_types.ImageContent(data="xx", mime_type="image/png"),
            mcp_types.ResourceLink(name="数据", uri="notes://a"),
            mcp_types.EmbeddedResource(
                resource=mcp_types.TextResourceContents(uri="notes://b", text="嵌入的文字")
            ),
            mcp_types.EmbeddedResource(
                resource=mcp_types.BlobResourceContents(uri="notes://c", blob="eA==")
            ),
            mcp_types.AudioContent(data="xx", mime_type="audio/wav"),
        ]
    )
    assert format_tool_result(result) == (
        "第一段\n"
        "[图片：image/png，没有显示]\n"
        "[资源链接：数据 notes://a]\n"
        "嵌入的文字\n"
        "[二进制资源：notes://c，没有显示]\n"
        "[音频：audio/wav，没有显示]"
    )
    assert format_tool_result(
        mcp_types.CallToolResult(content=[], structured_content={"notes": 2})
    ) == '{"notes":2}'
    assert format_tool_result(mcp_types.CallToolResult(content=[])) == ""


def test_wrap_mcp_tool_schema_approval_and_execution():
    result = mcp_types.CallToolResult(content=[mcp_types.TextContent(text="结果")])

    class Client:
        def __init__(self):
            self.calls = []

        def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            return result

    definition = mcp_types.Tool(
        name="search",
        description="搜索",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
    )
    client = Client()
    tool = wrap_mcp_tool(client, "notes", definition)
    assert tool.name == "notes__search"
    assert "notes" in tool.description
    assert to_tool_definition(tool)["function"]["parameters"] == definition.input_schema
    assert tool.requires_approval is True

    read_only = wrap_mcp_tool(
        client,
        "notes",
        definition.model_copy(
            update={"annotations": mcp_types.ToolAnnotations(read_only_hint=True)}
        ),
    )
    assert read_only.requires_approval is False
    assert wrap_mcp_tool(client, "notes", definition, trust=True).requires_approval is False

    call = make_tool_call("notes__search", {"q": "值班"})
    blocked = run_tool_call([tool], call, ToolContext())
    assert blocked.outcome == "blocked"
    assert client.calls == []

    ok = run_tool_call([tool], call, ToolContext(confirm=confirm_all))
    assert ok.outcome == "ok" and ok.content == "结果"
    assert client.calls == [("search", {"q": "值班"})]

    result.is_error = True
    result.content = [mcp_types.TextContent(text="数据库连接失败")]
    failed = run_tool_call([tool], call, ToolContext(confirm=confirm_all))
    assert failed.outcome == "error"
    assert failed.content == "工具执行出错：数据库连接失败"
    assert failed.metadata["server"] == "notes"
    assert failed.metadata["remote_tool"] == "search"


def test_stdio_connect_lists_and_calls_tools():
    result = connect_mcp_servers(
        parse_mcp_config({"mcpServers": {"notes": stdio_server()}})
    )
    host = result.value
    try:
        assert result.outcome == "ok"
        status = host.servers[0]
        assert status.name == "notes"
        assert status.status == "connected"
        assert status.protocol_version == "2026-07-28"
        assert status.server_info == "team-notes 1.2.0"
        assert [tool.name for tool in host.tools] == [
            "notes__search_notes",
            "notes__add_note",
            "notes__broken",
            "notes__chart",
            "notes__stats",
        ]
        found = run_tool_call(
            host.tools, make_tool_call("notes__search_notes", {"query": "值班"})
        )
        assert found.content == "值班表：十一月的值班负责人是蓝鲸组的老周。"
        assert found.outcome == "ok"
    finally:
        host.close()


def test_stdio_remote_errors_and_invalid_arguments():
    host = connect_mcp_servers(
        parse_mcp_config({"mcpServers": {"notes": stdio_server()}})
    ).value
    try:
        broken = run_tool_call(
            host.tools,
            make_tool_call("notes__broken", {}),
            ToolContext(confirm=confirm_all),
        )
        assert broken.outcome == "error"
        assert "数据库连接失败" in broken.content

        invalid = run_tool_call(
            host.tools, make_tool_call("notes__search_notes", {"query": 42})
        )
        assert invalid.outcome == "error"
    finally:
        host.close()


@pytest.fixture
def http_mcp_url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, str(FIXTURE), "--http", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("MCP HTTP 夹具提前退出")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("MCP HTTP 夹具启动超时")
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def test_streamable_http_headers_and_legacy_protocol(http_mcp_url):
    host = connect_mcp_servers(
        parse_mcp_config(
            {
                "mcpServers": {
                    "modern": {
                        "url": http_mcp_url,
                        "headers": {"Authorization": "Bearer ${NOTES_TOKEN}"},
                    },
                    "old": {"url": http_mcp_url, "protocol": "legacy"},
                }
            },
            {"NOTES_TOKEN": "secret"},
        )
    ).value
    try:
        assert [
            (server.name, server.protocol_version) for server in host.servers
        ] == [("modern", "2026-07-28"), ("old", "2025-11-25")]
        assert all(server.server_info == "team-notes 1.2.0" for server in host.servers)
        header = run_tool_call(
            host.tools,
            make_tool_call("modern__echo_header", {"key": "authorization"}),
        )
        assert header.content == "Bearer secret"
        chart = run_tool_call(
            host.tools,
            make_tool_call("old__chart", {}),
            ToolContext(confirm=confirm_all),
        )
        assert chart.content == "[图片：image/png，没有显示]"
    finally:
        host.close()


def test_one_failed_server_does_not_block_others(tmp_path):
    result = connect_mcp_servers(
        parse_mcp_config(
            {
                "mcpServers": {
                    "good": stdio_server(),
                    "missing": {"command": str(tmp_path / "no-such-command-mcp")},
                }
            }
        ),
        timeout_ms=10_000,
    )
    host = result.value
    try:
        assert result.outcome == "ok"
        missing = next(server for server in host.servers if server.name == "missing")
        assert missing.status == "failed"
        assert missing.error
        good = next(server for server in host.servers if server.name == "good")
        assert good.status == "connected"
        assert len(host.tools) == 5
        assert result.metadata["degraded"] is True
        assert result.metadata["failed_servers"][0]["name"] == "missing"
    finally:
        host.close()


def test_empty_config_returns_empty_host():
    result = connect_mcp_servers(parse_mcp_config({"mcpServers": {}}))
    assert result.outcome == "ok"
    assert result.value.tools == []
    assert result.value.servers == []
    result.value.close()


def test_agent_uses_mcp_tools(tmp_path, mock_llm):
    host = connect_mcp_servers(
        parse_mcp_config({"mcpServers": {"notes": stdio_server()}})
    ).value
    try:
        mock_llm.reset()
        mock_llm.reply(
            tool_calls=[
                {"name": "notes__search_notes", "arguments": {"query": "值班"}}
            ]
        ).reply(content="十一月的值班负责人是蓝鲸组的老周。")
        result = Agent(create_model("openai"), host.tools).run("谁值班？")
        assert "老周" in result.answer
        tool = next(
            item
            for item in mock_llm.requests[0]["tools"]
            if item["function"]["name"] == "notes__search_notes"
        )
        assert tool["function"]["parameters"]["properties"]["query"]["type"] == "string"
        assert "老周" in mock_llm.requests[1]["messages"][-1]["content"]
    finally:
        host.close()


def test_cli_mcp_command_and_approval(tmp_path, mock_llm):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = parse_mcp_config(
        {
            "mcpServers": {
                "notes": stdio_server(),
                "broken": {"command": str(tmp_path / "no-such-command-mcp")},
            }
        }
    )
    host = connect_mcp_servers(config, timeout_ms=10_000).value
    try:
        mock_llm.reset()
        mock_llm.reply(
            tool_calls=[
                {"name": "notes__add_note", "arguments": {"text": "内容"}}
            ]
        ).reply(content="好的，没有新建。")
        output = io.StringIO()
        run_cli(
            io.StringIO("/mcp\n记一条笔记\nn\n/exit\n"),
            output,
            str(workspace),
            provider="openai",
            search=None,
            mcp=host,
            now=lambda: datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc),
        )
        text = output.getvalue()
        assert "连上了 1/2 个" in text
        assert (
            "notes（team-notes 1.2.0，协议 2026-07-28）："
            "search_notes、add_note、broken、chart、stats" in text
        )
        assert "✗ broken：连接失败" in text
        assert "要执行 notes__add_note" in text
        assert "✗ notes__add_note" in text
    finally:
        host.close()
