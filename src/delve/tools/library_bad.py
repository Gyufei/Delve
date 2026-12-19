from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..data.articles import ARTICLES, Article
from ..tool import Tool, ToolContext, define_tool


def create_bad_library_tools(articles: list[Article] | None = None) -> list[Tool]:
    articles = articles if articles is not None else ARTICLES

    class QueryInput(BaseModel):
        model_config = ConfigDict(extra="forbid")

        q: str
        t: str

    class LookupInput(BaseModel):
        model_config = ConfigDict(extra="forbid")

        id: float

    class FetchDocInput(BaseModel):
        model_config = ConfigDict(extra="forbid")

        docId: str

    def query(input: QueryInput, context: ToolContext) -> list[dict[str, Any]]:
        needle = input.q.lower()
        if input.t == "u":
            hits = [
                article
                for article in articles
                if any(input.q in name for name in article.authors)
            ]
        else:
            hits = [
                article
                for article in articles
                if needle
                in f"{article.title}{article.abstract}{','.join(article.tags)}".lower()
            ]
        return [asdict(article) for article in hits]

    def lookup(input: LookupInput, context: ToolContext) -> dict[str, Any]:
        article = next(
            (item for item in articles if item.db_id == input.id), None
        )
        if article is None:
            raise ValueError("404")
        return asdict(article)

    def fetch_doc(input: FetchDocInput, context: ToolContext) -> str:
        article = next(
            (item for item in articles if str(item.db_id) == input.docId), None
        )
        if article is None:
            raise ValueError("404")
        return article.body[:500]

    query_tool = define_tool(
        name="query",
        description="查询数据",
        schema=QueryInput,
        execute=query,
    )
    lookup_tool = define_tool(
        name="lookup",
        description="查找",
        schema=LookupInput,
        execute=lookup,
    )
    fetch_doc_tool = define_tool(
        name="fetch_doc",
        description="获取文档",
        schema=FetchDocInput,
        execute=fetch_doc,
    )
    return [query_tool, lookup_tool, fetch_doc_tool]
