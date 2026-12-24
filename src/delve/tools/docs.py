from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from ..core.text import paginate
from ..core.tool import Tool, ToolContext, define_tool
from ..integrations.web import SourceRegistry
from ..rag.grep import GrepOptions, grep_docs
from ..rag.hybrid import Retriever, SearchMode
from ..rag.rerank import Reranker
from ..rag.vector_store import SearchHit
from .files import ensure_real_inside, resolve_inside

SNIPPET_CHARS = 500


def doc_url(path: str) -> str:
    return f"doc:{path}"


@dataclass
class DocsToolsOptions:
    root: str | Path
    retriever: Retriever
    reranker: Reranker | None = None
    sources: SourceRegistry | None = None
    mode: SearchMode | None = None
    page_size: int = 3000


class GrepDocsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(
        min_length=1,
        description="要找的字符串，比如 TIDE_E2077、handshake.retries",
    )
    regex: bool = Field(
        default=False,
        description="把 pattern 当作正则表达式，默认 false",
    )
    path_prefix: str = Field(
        default="",
        description="只在这个目录里找，比如 ops/；默认全部",
    )


class ReadDocInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="文档的路径，比如 ops/oncall.md")
    page: int = Field(default=1, ge=1, description="读第几页，默认第 1 页")


def _search_docs_schema(has_mode: bool) -> type[BaseModel]:
    fields: dict[str, Any] = {
        "query": (
            str,
            Field(
                min_length=1,
                description="要找的内容，用文档里可能出现的说法，比如「回滚 应急流程」",
            ),
        )
    }
    if has_mode:
        fields["mode"] = (
            Literal["vector", "keyword", "hybrid"],
            Field(
                default="hybrid",
                description=(
                    "hybrid（默认）同时按意思和关键词找；vector 只按意思找，"
                    "适合换了说法的问题；keyword 只按词找，适合名字和术语"
                ),
            ),
        )
    fields["k"] = (
        int,
        Field(default=5, ge=1, le=10, description="最多返回几段，默认 5"),
    )
    return create_model(
        "SearchDocsInput",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def create_docs_tools(options: DocsToolsOptions) -> list[Tool]:
    def label(hit: SearchHit, index: int) -> int:
        if options.sources is None:
            return index + 1
        return options.sources.add(
            doc_url(hit.chunk.path), hit.chunk.path, hit.chunk.text
        ).id

    def search_docs(input: Any, context: ToolContext) -> str:
        mode: SearchMode = (
            options.mode or getattr(input, "mode", None) or "hybrid"
        )
        candidate_k = input.k * 4 if options.reranker is not None else input.k
        hits = options.retriever.search(input.query, mode=mode, k=candidate_k)
        if options.reranker is not None:
            hits = options.reranker.rerank(input.query, hits, input.k)
        if not hits:
            return (
                f"没有找到和「{input.query}」相关的内容。"
                "可以换个说法，或者用 grep_docs 找精确的词"
            )
        lines: list[str] = []
        for index, hit in enumerate(hits):
            text = (
                f"{hit.chunk.text[:SNIPPET_CHARS]}…"
                if len(hit.chunk.text) > SNIPPET_CHARS
                else hit.chunk.text
            )
            heading = f" · {hit.chunk.heading}" if hit.chunk.heading else ""
            lines.append(
                f"[{label(hit, index)}] {hit.chunk.path}{heading}\n{text}"
            )
        body = "\n\n".join(lines)
        return (
            f"找到 {len(hits)} 段：\n\n"
            f"{body}\n\n"
            "要看整篇文档，用 read_doc"
        )

    def grep_docs_tool(input: GrepDocsInput, context: ToolContext) -> str:
        matches = grep_docs(
            options.root,
            input.pattern,
            GrepOptions(regex=input.regex, path_prefix=input.path_prefix),
        )
        if not matches:
            return (
                f"没有找到「{input.pattern}」。"
                "字符串要和文档里的一模一样；不确定怎么写，用 search_docs"
            )
        body = "\n".join(
            f"{match.path}:{match.line}: {match.text}" for match in matches
        )
        return f"{body}\n\n要看上下文，用 read_doc 读对应的文档"

    def read_doc(input: ReadDocInput, context: ToolContext) -> str:
        try:
            full = resolve_inside(str(options.root), input.path)
            ensure_real_inside(str(options.root), full, input.path)
            text = Path(full).read_text(encoding="utf-8")
        except ValueError:
            raise
        except OSError as error:
            raise ValueError(
                f"没有这篇文档：{input.path}。"
                "先用 search_docs 或 grep_docs 找到它的路径"
            ) from error
        source = (
            options.sources.add(doc_url(input.path), input.path, text)
            if options.sources is not None
            else None
        )
        prefix = f"来源 [{source.id}]：" if source is not None else ""
        page = paginate(text, input.page, options.page_size)
        return f"{prefix}{input.path}\n\n{page.content}"

    search_tool = define_tool(
        name="search_docs",
        description=(
            "在本地文档里检索和问题相关的段落，返回编号、出处和内容。"
            "问题和文档的用词不一样也能找到。"
            "找精确的错误码、配置项、命令，用 grep_docs 更准；"
            "要看一段的上下文，用 read_doc 读整篇"
        ),
        schema=_search_docs_schema(options.mode is None),
        execute=search_docs,
    )
    grep_tool = define_tool(
        name="grep_docs",
        description=(
            "在本地文档里逐行查找一个精确的字符串（不区分大小写），"
            "返回「路径:行号: 这一行」。适合找错误码、配置项、命令、人名"
        ),
        schema=GrepDocsInput,
        execute=grep_docs_tool,
    )
    read_tool = define_tool(
        name="read_doc",
        description=(
            "读一篇本地文档的全文。路径来自 search_docs 或 grep_docs 的结果。"
            f"长文档会分页，每页约 {options.page_size} 字"
        ),
        schema=ReadDocInput,
        execute=read_doc,
    )
    return [search_tool, grep_tool, read_tool]
