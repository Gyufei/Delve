from pathlib import Path

from delve.cli.research import research
from delve.core.prompts import RESEARCH_PROMPT
from delve.core.tool import ToolContext, run_tool_call
from delve.integrations.web import create_source_registry
from delve.llm.providers import create_model
from delve.tools.skills import (
    compose_system_prompt,
    create_skill_tools,
    format_skill_catalog,
    load_agents_md,
    load_skills,
    parse_frontmatter,
    validate_skill,
)
from tests.helpers.fake_model import make_tool_call

ROOT = Path(__file__).resolve().parents[2]
REPO_SKILLS = ROOT / "skills"


def skill_md(name: str, description: str, body: str = "正文") -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n"


def write_skill(root: Path, name: str, description: str, body: str = "正文") -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        skill_md(name, description, body), encoding="utf-8"
    )


def call(name: str, arguments: dict):
    return make_tool_call(name, arguments)


def test_parse_frontmatter_reads_fields_strips_quotes_and_body():
    assert parse_frontmatter(
        '---\nname: fact-check\ndescription: "核实一个说法"\nlicense: MIT\n---\n\n# 标题\n正文\n'
    ) == {
        "data": {
            "name": "fact-check",
            "description": "核实一个说法",
            "license": "MIT",
        },
        "body": "# 标题\n正文",
    }
    assert parse_frontmatter("# 没有 frontmatter") is None


def test_validate_skill_accepts_valid_skill():
    assert validate_skill({"name": "pdf-tools-2", "description": "处理 PDF"}, "pdf-tools-2") == []


def test_validate_skill_reports_name_problems():
    assert validate_skill({"description": "x"}, "a") == ["缺少 name"]
    assert validate_skill({"name": "PDF_Tools", "description": "x"}, "PDF_Tools") == [
        "name 只能有小写字母、数字和连字符：PDF_Tools"
    ]
    assert validate_skill({"name": "-pdf", "description": "x"}, "-pdf") == [
        "name 不能以连字符开头或结尾：-pdf"
    ]
    assert validate_skill({"name": "pdf--tools", "description": "x"}, "pdf--tools") == [
        "name 不能有连续的连字符：pdf--tools"
    ]
    assert validate_skill({"name": "pdf", "description": "x"}, "pdf-tools") == [
        "name 要和目录名一样：name 是 pdf，目录是 pdf-tools"
    ]
    long = "a" * 65
    assert validate_skill({"name": long, "description": "x"}, long) == [
        "name 最多 64 个字符，现在有 65 个"
    ]


def test_validate_skill_reports_description_problems():
    assert validate_skill({"name": "a"}, "a") == ["缺少 description"]
    description = "字" * 1025
    assert validate_skill({"name": "a", "description": description}, "a") == [
        "description 最多 1024 个字符，现在有 1025 个"
    ]


def test_load_skills_finds_repo_skills():
    loaded = load_skills([REPO_SKILLS])
    assert loaded.problems == []
    assert [skill.name for skill in loaded.skills] == ["fact-check", "vendor-comparison"]
    assert "对比" in loaded.skills[1].description


def test_load_skills_skips_bad_keeps_first_duplicate_and_ignores_missing(tmp_path):
    project = tmp_path / "project"
    write_skill(project, "fact-check", "项目自己的核实方法")
    (project / "Bad Skill").mkdir(parents=True)
    (project / "Bad Skill" / "SKILL.md").write_text(
        skill_md("Bad Skill", "x"), encoding="utf-8"
    )
    (project / "notes").mkdir()
    (project / "notes" / "SKILL.md").write_text("没有 frontmatter", encoding="utf-8")
    (project / "empty").mkdir()

    loaded = load_skills([project, REPO_SKILLS, "/no/such/dir"])
    assert [
        (skill.name, skill.description[:6]) for skill in loaded.skills
    ] == [("fact-check", "项目自己的核"), ("vendor-comparison", "对比几家产品")]
    assert loaded.problems == [
        "Bad Skill：name 只能有小写字母、数字和连字符：Bad Skill",
        "notes：SKILL.md 开头没有 frontmatter",
        "fact-check：和前面的 skill 重名，用前面那个",
    ]


def test_catalog_only_lists_names_and_descriptions():
    skills = load_skills([REPO_SKILLS]).skills
    catalog = format_skill_catalog(skills)
    assert "- fact-check：核实一个具体的说法" in catalog
    assert "找原始出处" not in catalog
    assert format_skill_catalog([]) == ""


def test_skill_tools_load_body_files_and_guard_paths():
    skills = load_skills([REPO_SKILLS]).skills
    tools = create_skill_tools(skills)
    context = ToolContext()

    result = run_tool_call(
        tools, call("load_skill", {"name": "vendor-comparison"}), context
    )
    assert result.content.startswith("# skill：vendor-comparison\n\n# 对比调研")
    assert "description:" not in result.content
    assert result.content.endswith(
        "这个 skill 带的文件（用到时用 read_skill_file 读）：\n"
        "- references/report-template.md"
    )

    template = run_tool_call(
        tools,
        call(
            "read_skill_file",
            {"name": "vendor-comparison", "path": "references/report-template.md"},
        ),
        context,
    )
    assert "# 对比报告的模板" in template.content

    escape = run_tool_call(
        tools,
        call(
            "read_skill_file",
            {"name": "vendor-comparison", "path": "../fact-check/SKILL.md"},
        ),
        context,
    )
    assert escape.is_error

    missing = run_tool_call(
        tools,
        call("read_skill_file", {"name": "fact-check", "path": "scripts/run.sh"}),
        context,
    )
    assert "fact-check 里没有 scripts/run.sh" in missing.content

    unknown = run_tool_call(tools, call("load_skill", {"name": "pdf"}), context)
    assert (
        "没有名为 pdf 的 skill。可以用的：fact-check、vendor-comparison"
        in unknown.content
    )


def test_load_agents_md_and_compose_system_prompt(tmp_path):
    assert load_agents_md(tmp_path) is None
    (tmp_path / "AGENTS.md").write_text(
        "# 项目\n回答一律用简体中文。\n", encoding="utf-8"
    )
    agents_md = load_agents_md(tmp_path)
    assert agents_md == "# 项目\n回答一律用简体中文。"
    assert load_agents_md(tmp_path, max_chars=3) == (
        "# 项\n……（AGENTS.md 太长，只保留了前 3 个字符）"
    )

    skills = load_skills([REPO_SKILLS]).skills
    prompt = compose_system_prompt(
        "基础的 prompt", agents_md=agents_md, skills=skills
    )
    assert prompt.startswith(
        "基础的 prompt\n\n# 项目说明（来自 AGENTS.md）\n"
        "# 项目\n回答一律用简体中文。\n\n# Skills"
    )
    assert compose_system_prompt("基础的 prompt") == "基础的 prompt"


def test_research_tools_load_skill_then_read_referenced_file(mock_llm):
    skills = load_skills([REPO_SKILLS]).skills
    mock_llm.reply(
        tool_calls=[{"name": "load_skill", "arguments": {"name": "vendor-comparison"}}]
    ).reply(
        tool_calls=[
            {
                "name": "read_skill_file",
                "arguments": {
                    "name": "vendor-comparison",
                    "path": "references/report-template.md",
                },
            }
        ]
    ).reply(content="## 结论\n……")

    research(
        "对比一下潮汐云托管的基础版和专业版",
        model=create_model("openai"),
        tools=create_skill_tools(skills),
        sources=create_source_registry(),
        system_prompt=compose_system_prompt(RESEARCH_PROMPT, skills=skills),
    )
    first_names = [
        tool["function"]["name"] for tool in mock_llm.requests[0]["tools"]
    ]
    assert "load_skill" in first_names
    assert "# Skills" in mock_llm.requests[0]["messages"][0]["content"]
    assert "只用一手资料" in mock_llm.requests[1]["messages"][-1]["content"]
    assert "## 对比表" in mock_llm.requests[2]["messages"][-1]["content"]
