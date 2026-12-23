import pytest

from delve.core.tool import ToolContext, run_tool_call
from delve.tools.files import MAX_READ_CHARS, create_file_tools
from delve.tools.math import evaluate, tokenize
from delve.tools.http import create_http_tool
from tests.helpers.fake_model import make_tool_call

ALLOW = ToolContext(confirm=lambda request: True)


def test_read_file_inside_and_blocks_escape(workspace):
    (workspace / "a.txt").write_text("第一行\n第二行", encoding="utf-8")
    read_tool, write_tool = create_file_tools(str(workspace))
    assert read_tool.name == "read_file"
    result = run_tool_call([read_tool], make_tool_call("read_file", {"path": "a.txt"}), ALLOW)
    assert result.content == "第一行\n第二行"
    assert run_tool_call([read_tool, write_tool], make_tool_call("write_file", {"path": "notes/b.md", "content": "# 笔记"}), ALLOW).outcome == "ok"
    assert run_tool_call([read_tool], make_tool_call("read_file", {"path": "notes/b.md"}), ALLOW).content == "# 笔记"

    for path in ("../secret.txt", "/etc/passwd", "notes/../../secret.txt"):
        result = run_tool_call([read_tool], make_tool_call("read_file", {"path": path}))
        assert result.outcome == "blocked"
        assert "工作目录" in result.content

    missing = run_tool_call([read_tool], make_tool_call("read_file", {"path": "missing.txt"}))
    assert missing.is_error
    assert "missing.txt" in missing.content

    (workspace / "big.txt").write_text("字" * (MAX_READ_CHARS + 500), encoding="utf-8")
    truncated = run_tool_call([read_tool], make_tool_call("read_file", {"path": "big.txt"})).content
    assert len(truncated) < MAX_READ_CHARS + 100
    assert str(MAX_READ_CHARS + 500) in truncated


def test_write_file_creates_dirs_and_overwrites_and_blocks_escape(workspace):
    _, write_tool = create_file_tools(str(workspace))
    result = run_tool_call([write_tool], make_tool_call("write_file", {"path": "out/deep/result.txt", "content": "答案是 42"}), ALLOW)
    assert result.outcome == "ok"
    assert (workspace / "out/deep/result.txt").read_text(encoding="utf-8") == "答案是 42"
    assert "out/deep/result.txt" in result.content

    run_tool_call([write_tool], make_tool_call("write_file", {"path": "a.txt", "content": "旧内容"}), ALLOW)
    run_tool_call([write_tool], make_tool_call("write_file", {"path": "a.txt", "content": "新内容"}), ALLOW)
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "新内容"

    escaped = run_tool_call([write_tool], make_tool_call("write_file", {"path": "../evil.txt", "content": "x"}), ALLOW)
    assert escaped.outcome == "blocked"
    assert "工作目录" in escaped.content


def test_math_evaluate_and_calculator():
    assert evaluate("1 + 2 * 3") == 7
    assert evaluate("(1 + 2) * 3") == 9
    assert evaluate("2^10") == 1024
    assert evaluate("10 % 3") == 1
    assert evaluate("-2^2") == -4
    assert tokenize("1 + 2") == ["1", "+", "2"]
    with pytest.raises(ValueError):
        evaluate("1 / 0")
    with pytest.raises(ValueError):
        evaluate("")
    with pytest.raises(ValueError):
        evaluate("(1 + 2")


def test_http_tool_get_post_404_timeout_truncation(web_fixture):
    tool = create_http_tool(timeout_ms=200, max_chars=1000)
    result = run_tool_call([tool], make_tool_call("http_request", {"url": f"{web_fixture.base}/hello", "method": "GET", "body": None}))
    assert result.outcome == "ok"
    assert "200" in result.content
    assert "你请求的是 /hello" in result.content

    result = run_tool_call([tool], make_tool_call("http_request", {"url": f"{web_fixture.base}/api", "method": "POST", "body": '{"name":"潮汐"}'}), ALLOW)
    assert result.outcome == "ok"

    result = run_tool_call([tool], make_tool_call("http_request", {"url": f"{web_fixture.base}/missing", "method": "GET", "body": None}))
    assert result.outcome == "ok"
    assert "404" in result.content

    result = run_tool_call([tool], make_tool_call("http_request", {"url": "file:///etc/passwd", "method": "GET", "body": None}))
    assert result.outcome == "blocked"

    result = run_tool_call([tool], make_tool_call("http_request", {"url": f"{web_fixture.base}/slow", "method": "GET", "body": None}))
    assert result.is_error
    assert "超时" in result.content

    result = run_tool_call([tool], make_tool_call("http_request", {"url": f"{web_fixture.base}/long", "method": "GET", "body": None}))
    assert len(result.content) < 1100
    assert "5000" in result.content
