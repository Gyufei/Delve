from pydantic import BaseModel, ConfigDict, Field

from .tool import ToolContext, define_tool

_glossary: dict[str, str] = {
    "agent": "Agent：让模型在循环里自己决定调用哪些工具、什么时候停下来的程序。可以概括成 Agent = 模型 + 工具 + 循环。",
    "mcp": "MCP（Model Context Protocol）：一个开放协议，让 Agent 用统一的方式接入外部的工具和数据。",
    "工具调用": "工具调用（tool calling）：模型不直接回答，而是返回想调用的函数名和参数，由程序执行后再把结果交回模型。",
    "token": "token：模型处理文本的基本单位，计费和上下文长度都按 token 计算。",
    "上下文窗口": "上下文窗口（context window）：模型一次能处理的 token 上限，输入和输出都算在内。",
    "潮汐窗口": "潮汐窗口：每周四晚上的发布时段，内部代号 TW-42。",
}

_aliases: dict[str, str] = {
    "tool calling": "工具调用",
    "context window": "上下文窗口",
}


class LookupTermInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    term: str = Field(description="要查的术语，比如 MCP")


def lookup_term(term: str) -> str:
    key = term.strip().lower()
    return _glossary.get(_aliases.get(key, key), f"术语表里没有「{term}」。")


def _run(input: LookupTermInput, context: ToolContext) -> str:
    return lookup_term(input.term)


lookup_term_tool = define_tool(
    name="lookup_term",
    description="在术语表里查一个术语的定义",
    schema=LookupTermInput,
    execute=_run,
)
