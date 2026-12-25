import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..core.text import paginate
from ..core.tool import Tool, ToolContext, ToolFailure, define_tool
from .files import ensure_real_inside, resolve_inside

_FRONTMATTER = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", re.DOTALL)
_FIELD = re.compile(r"^([A-Za-z0-9_-]+):\s*(.*)$")


@dataclass
class Skill:
    name: str
    description: str
    dir: str


@dataclass
class LoadedSkills:
    skills: list[Skill] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def parse_frontmatter(text: str) -> dict[str, object] | None:
    """解析 SKILL.md 开头的 frontmatter：两行 --- 之间每行一个「键: 值」。没有 frontmatter 返回 None"""
    match = _FRONTMATTER.match(text)
    if match is None:
        return None
    data: dict[str, str] = {}
    for line in match.group(1).splitlines():
        pair = _FIELD.match(line)
        if pair is None:
            continue
        value = pair.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        data[pair.group(1)] = value
    return {"data": data, "body": match.group(2).strip()}


def validate_skill(data: dict[str, str], dir_name: str) -> list[str]:
    """按标准检查 name 和 description，返回发现的问题"""
    problems: list[str] = []
    name = data.get("name", "")
    description = data.get("description", "")
    if not name:
        problems.append("缺少 name")
    else:
        if len(name) > 64:
            problems.append(f"name 最多 64 个字符，现在有 {len(name)} 个")
        if not re.fullmatch(r"[a-z0-9-]+", name):
            problems.append(f"name 只能有小写字母、数字和连字符：{name}")
        if name.startswith("-") or name.endswith("-"):
            problems.append(f"name 不能以连字符开头或结尾：{name}")
        if "--" in name:
            problems.append(f"name 不能有连续的连字符：{name}")
        if name != dir_name:
            problems.append(f"name 要和目录名一样：name 是 {name}，目录是 {dir_name}")
    if not description:
        problems.append("缺少 description")
    elif len(description) > 1024:
        problems.append(
            f"description 最多 1024 个字符，现在有 {len(description)} 个"
        )
    return problems


def load_skills(roots: list[str | Path]) -> LoadedSkills:
    """从几个目录里找 skill：只读 frontmatter，不保留正文；不合格的跳过并记下原因"""
    result = LoadedSkills()
    for root in roots:
        try:
            entries = sorted(Path(root).iterdir(), key=lambda path: path.name)
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir():
                continue
            try:
                text = (entry / "SKILL.md").read_text(encoding="utf-8")
            except OSError:
                continue
            parsed = parse_frontmatter(text)
            if parsed is None:
                result.problems.append(
                    f"{entry.name}：SKILL.md 开头没有 frontmatter"
                )
                continue
            data = parsed["data"]
            assert isinstance(data, dict)
            problems = validate_skill(data, entry.name)
            if problems:
                result.problems.append(f"{entry.name}：{'；'.join(problems)}")
                continue
            name = data["name"]
            if any(skill.name == name for skill in result.skills):
                result.problems.append(
                    f"{entry.name}：和前面的 skill 重名，用前面那个"
                )
                continue
            result.skills.append(
                Skill(name=name, description=data["description"], dir=str(entry))
            )
    return result


def format_skill_catalog(skills: list[Skill]) -> str:
    if not skills:
        return ""
    items = "\n".join(f"- {skill.name}：{skill.description}" for skill in skills)
    return (
        "# Skills\n"
        "下面是可以用的 skill，每个是一套做某类事的方法。"
        "任务和某个 skill 的描述对得上时，先用 load_skill 读它的全文，再照着做；"
        "用不上就不要读。\n\n"
        f"{items}"
    )


def _list_files(directory: str) -> list[str]:
    root = Path(directory)
    files = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    ]
    return sorted(name for name in files if name != "SKILL.md")


class _LoadSkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="skill 的名字，比如 vendor-comparison")


class _ReadSkillFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="skill 的名字")
    path: str = Field(
        description="文件在 skill 目录里的路径，比如 references/template.md"
    )
    page: int = Field(default=1, ge=1, description="读第几页，默认第 1 页")


def create_skill_tools(skills: list[Skill], page_size: int = 4000) -> list[Tool]:
    def find(name: str) -> Skill:
        skill = next((item for item in skills if item.name == name), None)
        if skill is None:
            available = "、".join(item.name for item in skills) or "（没有）"
            raise ToolFailure(f"没有名为 {name} 的 skill。可以用的：{available}")
        return skill

    def load_skill(input: _LoadSkillInput, context: ToolContext) -> str:
        skill = find(input.name)
        text = (Path(skill.dir) / "SKILL.md").read_text(encoding="utf-8")
        parsed = parse_frontmatter(text)
        body = parsed["body"] if parsed is not None else text
        files = _list_files(skill.dir)
        extra = ""
        if files:
            lines = "\n".join(f"- {name}" for name in files)
            extra = f"\n\n这个 skill 带的文件（用到时用 read_skill_file 读）：\n{lines}"
        return f"# skill：{skill.name}\n\n{body}{extra}"

    def read_skill_file(input: _ReadSkillFileInput, context: ToolContext) -> str:
        skill = find(input.name)
        full = resolve_inside(skill.dir, input.path)
        ensure_real_inside(skill.dir, full, input.path)
        path = Path(full)
        if not path.is_file():
            raise ToolFailure(
                f"{input.name} 里没有 {input.path}。先用 load_skill 看它带了哪些文件"
            )
        return paginate(
            path.read_text(encoding="utf-8"), input.page, page_size
        ).content

    return [
        define_tool(
            name="load_skill",
            description=(
                "读一个 skill 的全文：做这类事的步骤和注意事项。"
                "名字来自 system prompt 里的 Skills 列表"
            ),
            schema=_LoadSkillInput,
            execute=load_skill,
        ),
        define_tool(
            name="read_skill_file",
            description=(
                "读一个 skill 目录里的文件，比如 references/ 下的参考资料、模板。"
                "先用 load_skill 看它带了哪些文件"
            ),
            schema=_ReadSkillFileInput,
            execute=read_skill_file,
        ),
    ]


def load_agents_md(directory: str | Path, max_chars: int = 8000) -> str | None:
    try:
        text = (Path(directory) / "AGENTS.md").read_text(encoding="utf-8")
    except OSError:
        return None
    trimmed = text.strip()
    if not trimmed:
        return None
    if len(trimmed) > max_chars:
        return (
            f"{trimmed[:max_chars]}\n"
            f"……（AGENTS.md 太长，只保留了前 {max_chars} 个字符）"
        )
    return trimmed


def compose_system_prompt(
    base: str,
    *,
    agents_md: str | None = None,
    skills: list[Skill] | None = None,
) -> str:
    sections = [base]
    if agents_md:
        sections.append(f"# 项目说明（来自 AGENTS.md）\n{agents_md}")
    catalog = format_skill_catalog(skills or [])
    if catalog:
        sections.append(catalog)
    return "\n\n".join(sections)
