from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..core.memory import MemoryStore
from ..core.tool import Tool, ToolContext, define_tool


class RememberInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description="短横线连接的英文名字，比如 prefers-short-answers、report-deadline"
    )
    type: Literal["user", "feedback", "project", "reference"] = Field(
        description=(
            "user：用户的情况和偏好；feedback：用户纠正过的做法；"
            "project：项目的背景和约束；reference：资源的位置"
        )
    )
    content: str = Field(
        description=(
            "要记的内容，一两句话。日期写成绝对日期（2026-11-06），不要写「下周五」"
        )
    )
    ttl_days: int | None = Field(
        default=None,
        ge=1,
        description="多少天以后忘掉。只在一段时间内有用的信息才填，比如这周的安排",
    )


class ForgetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="记忆的名字")


class RecallInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="关键词，多个用空格分开；留空列出全部")


def create_memory_tools(store: MemoryStore) -> list[Tool]:
    def remember(input: RememberInput, context: ToolContext) -> str:
        result = store.remember(
            name=input.name,
            type=input.type,
            content=input.content,
            ttl_days=input.ttl_days,
        )
        prefix = "已更新" if result.updated else "已记下"
        return f"{prefix}记忆 {input.name}"

    def forget(input: ForgetInput, context: ToolContext) -> str:
        if store.forget(input.name):
            return f"已忘掉 {input.name}"
        return f"没有名为 {input.name} 的记忆。用 recall 看看有哪些"

    def recall(input: RecallInput, context: ToolContext) -> str:
        memories = store.search(input.query) if input.query.strip() else store.list()
        if not memories:
            if input.query.strip():
                return f"没有和「{input.query}」相关的记忆"
            return "还没有任何记忆"
        return "\n".join(
            f"- {memory.name}（{memory.type}，更新于 {memory.updated[:10]}）："
            f"{memory.content}"
            for memory in memories
        )

    return [
        define_tool(
            name="remember",
            description=(
                "把以后的对话也用得到的信息记下来：用户的偏好、纠正过的做法、项目的背景、资源的位置。"
                "同名的记忆会被更新，所以改一条记忆就用它原来的名字。"
                "不要记一次性的、能从文件或网上重新查到的、敏感的信息"
            ),
            schema=RememberInput,
            execute=remember,
            risk="write",
        ),
        define_tool(
            name="forget",
            description="忘掉一条记忆。用户说某件事不对了、不用再记了，或者要求忘掉时用",
            schema=ForgetInput,
            execute=forget,
            risk="write",
        ),
        define_tool(
            name="recall",
            description="按关键词查找记忆，返回名字、类型和内容。关键词留空就列出全部",
            schema=RecallInput,
            execute=recall,
        ),
    ]
