import os

from pydantic import BaseModel, ConfigDict, Field

from ..core.text import truncate
from ..core.tool import Tool, ToolBlockedError, ToolContext, define_tool

MAX_READ_CHARS = 20_000


class ReadFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="文件路径，比如 notes/todo.md")


class WriteFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="文件路径，比如 notes/todo.md")
    content: str = Field(description="要写入的完整内容")


def resolve_inside(root: str, path: str) -> str:
    full = os.path.abspath(os.path.join(root, path))
    rel = os.path.relpath(full, os.path.abspath(root))
    if rel == ".." or rel.startswith(".." + os.sep) or os.path.isabs(rel):
        raise ToolBlockedError(
            f"路径 {path} 在工作目录之外，不能访问。请使用相对于工作目录的路径"
        )
    return full


def ensure_real_inside(root: str, full: str, path: str) -> None:
    real_root = os.path.realpath(os.path.abspath(root))

    def check(real: str) -> None:
        rel = os.path.relpath(real, real_root)
        if rel == ".." or rel.startswith(".." + os.sep) or os.path.isabs(rel):
            raise ToolBlockedError(f"路径 {path} 指向工作目录之外，不能访问")

    current = full
    while True:
        if os.path.lexists(current):
            check(os.path.realpath(current))
            return
        parent = os.path.dirname(current)
        if parent == current:
            return
        current = parent


def create_file_tools(root: str) -> list[Tool]:
    def read_file(input: ReadFileInput, context: ToolContext) -> str:
        full = resolve_inside(root, input.path)
        if not os.path.exists(full):
            raise ValueError(f"文件不存在：{input.path}")
        if os.path.isdir(full):
            raise ValueError(f"{input.path} 是一个目录，不是文件")
        ensure_real_inside(root, full, input.path)
        with open(full, encoding="utf-8") as file:
            return truncate(file.read(), MAX_READ_CHARS)

    def write_file(input: WriteFileInput, context: ToolContext) -> str:
        full = resolve_inside(root, input.path)
        ensure_real_inside(root, full, input.path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as file:
            file.write(input.content)
        return f"已写入 {input.path}（{len(input.content.encode('utf-8'))} 字节）"

    read_file_tool = define_tool(
        name="read_file",
        description="读取工作目录里的一个文本文件，返回文件内容。路径相对于工作目录",
        schema=ReadFileInput,
        execute=read_file,
    )
    write_file_tool = define_tool(
        name="write_file",
        description="把内容写入工作目录里的一个文件。文件已存在会被覆盖，目录不存在会自动创建。路径相对于工作目录",
        schema=WriteFileInput,
        execute=write_file,
        requires_approval=True,
        risk="write",
    )
    return [read_file_tool, write_file_tool]
