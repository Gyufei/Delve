import io
from datetime import datetime, timezone

from delve.cli.app import run_cli
from delve.core.permissions import PermissionPolicy

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)


def run_cli_text(lines, workspace, **kwargs):
    input_stream = io.StringIO("\n".join(lines) + "\n")
    output_stream = io.StringIO()
    run_cli(
        input_stream,
        output_stream,
        str(workspace),
        provider="openai",
        search=None,
        now=lambda: NOW,
        **kwargs,
    )
    return output_stream.getvalue()


def test_permissions_command_shows_policy_and_grants(workspace, mock_llm):
    text = run_cli_text(["/permissions", "/exit"], workspace)
    assert "默认：只读：allow，可写：ask，不可逆：ask\n" in text
    assert "按工具：remember：allow，forget：allow\n" in text
    assert "这次会话里都允许的：（没有）\n" in text


def test_cli_ask_user_and_always_grant_skip_future_prompts(workspace, mock_llm):
    mock_llm.reply(
        tool_calls=[
            {
                "name": "ask_user",
                "arguments": {
                    "question": "存成什么文件名？",
                    "options": ["a.md", "b.md"],
                },
            }
        ]
    ).reply(
        tool_calls=[
            {
                "name": "write_file",
                "arguments": {"path": "a.md", "content": "1"},
            }
        ]
    ).reply(content="存好了。").reply(
        tool_calls=[
            {
                "name": "write_file",
                "arguments": {"path": "a.md", "content": "2"},
            }
        ]
    ).reply(content="又存好了。")
    text = run_cli_text(
        ["存一下笔记", "a.md", "a", "再存一次", "/permissions", "/exit"],
        workspace,
    )
    assert "存成什么文件名？（a.md / b.md）\n你的回答 > a.md" in text
    assert mock_llm.requests[1]["messages"][-1]["content"] == "用户回答：a.md"
    assert '要执行 write_file {"path":"a.md","content":"1"}（可写）' in text
    assert "允许吗？(y 允许 / a 这次会话里都允许 / N 不允许)" in text
    assert text.count("允许吗？") == 1
    assert (workspace / "a.md").read_text(encoding="utf-8") == "2"
    assert "这次会话里都允许的：write_file\n" in text


def test_cli_irreversible_tool_does_not_offer_always(workspace, mock_llm):
    mock_llm.reply(
        tool_calls=[
            {
                "name": "http_request",
                "arguments": {
                    "url": "https://example.com/api",
                    "method": "POST",
                    "body": "{}",
                },
            }
        ]
    ).reply(content="好，不发了。")
    text = run_cli_text(
        ["发个请求", "a", "/permissions", "/exit"], workspace
    )
    assert "（不可逆）" in text
    assert "允许吗？(y/N) " in text
    assert "a 这次会话里都允许" not in text
    assert "这次会话里都允许的：（没有）\n" in text
    assert "用户没有同意" in mock_llm.requests[1]["messages"][-1]["content"]


def test_cli_policy_denies_write_without_asking(workspace, mock_llm):
    mock_llm.reply(
        tool_calls=[
            {
                "name": "write_file",
                "arguments": {"path": "note.txt", "content": "买牛奶"},
            }
        ]
    ).reply(content="好，不写了。")
    text = run_cli_text(
        ["写一下", "/permissions", "/exit"],
        workspace,
        policy=PermissionPolicy(write="deny"),
    )
    assert "允许吗？" not in text
    assert "可写：deny" in text
    assert not (workspace / "note.txt").exists()
    assert "权限策略不允许" in mock_llm.requests[1]["messages"][-1]["content"]
