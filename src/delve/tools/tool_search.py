import re

from pydantic import BaseModel, ConfigDict, Field

from ..core.tool import Tool, ToolContext, define_tool
from ..rag.bm25 import tokenize


def _name_tokens(name: str) -> list[str]:
    return tokenize(re.sub(r"[_-]", " ", name))


def score_tool(tool: Tool, query: str) -> int:
    """查询里的每个词，在工具名字里出现算 2 分，在描述里出现算 1 分"""
    names = set(_name_tokens(tool.name))
    description = set(tokenize(tool.description))
    score = 0
    for token in dict.fromkeys(tokenize(query)):
        if token in names:
            score += 2
        elif token in description:
            score += 1
    return score


class _SearchToolsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, description="要找的能力，用几个关键词描述")


class ToolSearch:
    def __init__(self, all_tools: list[Tool], core: list[str], max_results: int) -> None:
        self._all = list(all_tools)
        self._loaded = set(core)
        self._max_results = max_results
        self.tools: list[Tool] = [
            tool for tool in self._all if tool.name in self._loaded
        ]

        def remaining() -> list[Tool]:
            return [tool for tool in self._all if tool.name not in self._loaded]

        def search(input: _SearchToolsInput, context: ToolContext) -> str:
            scored = [
                (tool, score_tool(tool, input.query)) for tool in remaining()
            ]
            ranked = [item for item in scored if item[1] > 0]
            ranked.sort(key=lambda item: item[1], reverse=True)
            ranked = ranked[: self._max_results]
            if not ranked:
                names = "、".join(tool.name for tool in remaining()) or "（没有了）"
                return (
                    f"没有找到和「{input.query}」相关的工具。换个说法再搜；"
                    f"还没加载的工具有：{names}"
                )
            for tool, _score in ranked:
                self._loaded.add(tool.name)
                self.tools.append(tool)
            lines = "\n".join(
                f"- {tool.name}：{tool.description}" for tool, _score in ranked
            )
            return f"已加载 {len(ranked)} 个工具，下一步可以直接调用：\n{lines}"

        self.tools.append(
            define_tool(
                name="search_tools",
                description=(
                    f"还有 {len(remaining())} 个工具没有加载。"
                    "现有的工具做不到时，用关键词搜索需要的工具，比如「浏览器 点击」「计划」；"
                    "搜到的工具会加载进来，下一步就能直接调用"
                ),
                schema=_SearchToolsInput,
                execute=search,
            )
        )

    def deferred(self) -> list[str]:
        return [tool.name for tool in self._all if tool.name not in self._loaded]


def create_tool_search(
    all_tools: list[Tool], *, core: list[str], max_results: int = 3
) -> ToolSearch:
    """一开始只给 core 里的工具和 search_tools；新工具追加在末尾，不破坏提示缓存"""
    return ToolSearch(all_tools, core=core, max_results=max_results)
