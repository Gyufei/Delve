import io
from datetime import datetime, timezone

from delve.cli.app import run_cli
from tests.tools.test_skills import write_skill

NOW = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)


def run_cli_text(lines, workspace, **kwargs):
    input_stream = io.StringIO("\n".join(lines) + "\n")
    output_stream = io.StringIO()
    session = run_cli(
        input_stream,
        output_stream,
        str(workspace),
        provider="openai",
        search=None,
        now=lambda: NOW,
        **kwargs,
    )
    return output_stream.getvalue(), session


def test_cli_loads_skills_and_agents_md_into_system_prompt(
    workspace, tmp_path, monkeypatch, mock_llm
):
    external = tmp_path / "skills"
    write_skill(external, "fact-check", "外部 skill 的说明", "外部正文")
    embedded = workspace / ".delve" / "skills"
    write_skill(embedded, "fact-check", "项目里的重名 skill", "项目正文")
    write_skill(embedded, "my-helper", "项目自己的 helper", "按步骤做")
    (workspace / "AGENTS.md").write_text(
        "# 项目\n回答一律用简体中文。\n", encoding="utf-8"
    )
    monkeypatch.setenv("SKILLS_DIR", str(external))

    mock_llm.reply(
        tool_calls=[{"name": "load_skill", "arguments": {"name": "fact-check"}}]
    ).reply(content="好的。")
    text, _ = run_cli_text(["你好", "/skills", "/exit"], workspace)

    system = mock_llm.requests[0]["messages"][0]["content"]
    assert "# 项目说明（来自 AGENTS.md）\n# 项目\n回答一律用简体中文。" in system
    assert "# Skills" in system
    assert "- fact-check：外部 skill 的说明" in system
    assert "- my-helper：项目自己的 helper" in system
    assert "外部正文" not in system
    assert (
        "（skill 没有加载：fact-check：和前面的 skill 重名，用前面那个）" in text
    )
    assert "✓ load_skill" in text
    assert "- fact-check：外部 skill 的说明\n- my-helper：项目自己的 helper" in text
    tool_contents = [
        message.get("content", "")
        for message in mock_llm.requests[1]["messages"]
        if message["role"] == "tool"
    ]
    assert any("外部正文" in content for content in tool_contents)


def test_cli_help_and_skills_command_without_skills(workspace, mock_llm):
    text, _ = run_cli_text(["/help", "/skills", "/exit"], workspace)
    assert "/skills" in text
    assert "没有可以用的 skill" in text
    assert mock_llm.requests == []


def test_research_command_uses_skills_tools_and_catalog(workspace, mock_llm):
    embedded = workspace / ".delve" / "skills"
    write_skill(embedded, "my-helper", "项目自己的 helper", "按步骤做")
    mock_llm.reply(
        tool_calls=[{"name": "load_skill", "arguments": {"name": "my-helper"}}]
    ).reply(content="完成了。")
    text, _ = run_cli_text(["/research 用一下 helper", "/exit"], workspace)
    request = mock_llm.requests[0]
    system = request["messages"][0]["content"]
    assert "# Skills" in system
    assert "- my-helper：项目自己的 helper" in system
    assert any(
        tool["function"]["name"] == "load_skill" for tool in request["tools"]
    )
    assert "✓ load_skill" in text
