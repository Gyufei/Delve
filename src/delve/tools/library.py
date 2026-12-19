from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..data.articles import ARTICLES, Article
from ..tool import Tool, ToolContext, closest, define_tool, paginate

LIBRARY_PAGE_SIZE = 600
ABSTRACT_CHARS = 80


def format_article_line(article: Article) -> str:
    abstract = article.abstract
    if len(abstract) > ABSTRACT_CHARS:
        abstract = f"{abstract[:ABSTRACT_CHARS]}…"
    authors = "、".join(article.authors)
    return f"- {article.slug}｜{article.title}｜{authors}｜{article.year}｜{abstract}"


def create_library_tools(articles: list[Article] | None = None) -> list[Tool]:
    articles = articles if articles is not None else ARTICLES
    tags = sorted({tag for article in articles for tag in article.tags})
    tag_type = Literal[tuple(tags)]  # type: ignore[valid-type]

    class SearchArticlesInput(BaseModel):
        model_config = ConfigDict(extra="forbid")

        query: str = Field(
            description="关键词，比如「分页」「韩松」。只按标签或年份筛选时填空字符串"
        )
        tag: tag_type | None = Field(
            default=None, description="只看带这个标签的文章"
        )
        year_from: int | None = Field(
            default=None, description="只看这一年及以后发表的文章，比如 2025"
        )
        limit: int = Field(
            default=5, ge=1, le=10, description="最多返回几篇，默认 5"
        )

    class ReadArticleInput(BaseModel):
        model_config = ConfigDict(extra="forbid")

        slug: str = Field(description="文章的 slug，比如 three-part-errors")
        page: int = Field(default=1, ge=1, description="读第几页，默认第 1 页")

    def search_articles(input: SearchArticlesInput, context: ToolContext) -> str:
        terms = [term for term in input.query.lower().split() if term]
        hits = []
        for article in articles:
            if input.tag and input.tag not in article.tags:
                continue
            if input.year_from is not None and article.year < input.year_from:
                continue
            haystack = " ".join(
                [
                    article.title,
                    article.abstract,
                    *article.authors,
                    *article.tags,
                ]
            ).lower()
            if all(term in haystack for term in terms):
                hits.append(article)
        if not hits:
            filters = []
            if input.tag:
                filters.append(f"tag={input.tag}")
            if input.year_from is not None:
                filters.append(f"year_from={input.year_from}")
            loosen = (
                f"，或者去掉筛选条件（{'、'.join(filters)}）" if filters else ""
            )
            return (
                f"没有找到匹配「{input.query}」的文章。"
                f"可以换一个更短的关键词{loosen}。"
                f"可用的标签：{'、'.join(tags)}"
            )
        shown = hits[: input.limit]
        more = ""
        if len(hits) > len(shown):
            more = (
                f"\n只显示了前 {len(shown)} 篇。"
                "想看更多，把 limit 调大，或者加上 tag、year_from 缩小范围"
            )
        lines = "\n".join(format_article_line(article) for article in shown)
        return f"共找到 {len(hits)} 篇：\n{lines}{more}"

    def read_article(input: ReadArticleInput, context: ToolContext) -> str:
        article = next(
            (item for item in articles if item.slug == input.slug), None
        )
        if article is None:
            guess = closest(input.slug, [item.slug for item in articles])
            hint = f"你是不是想找 {guess}？" if guess else ""
            raise ValueError(
                f"没有 slug 为 {input.slug} 的文章。{hint}"
                "不确定的话，先用 search_articles 搜索"
            )
        authors = "、".join(article.authors)
        tags_text = "、".join(article.tags)
        header = (
            f"# {article.title}\n"
            f"作者：{authors}｜{article.year}｜标签：{tags_text}\n\n"
        )
        return paginate(header + article.body, input.page, LIBRARY_PAGE_SIZE).content

    search_tool = define_tool(
        name="search_articles",
        description=(
            "在文献库里搜索文章。关键词会匹配标题、摘要、作者和标签，多个关键词用空格分开，要全部匹配。"
            "返回每篇文章的 slug、标题、作者、年份和摘要；要看全文，再用 read_article。"
            '例子：{"query":"错误信息"}、{"query":"林澈"}、{"query":"","tag":"evaluation","year_from":2025}'
        ),
        schema=SearchArticlesInput,
        execute=search_articles,
    )
    read_tool = define_tool(
        name="read_article",
        description=(
            "读一篇文章的全文。slug 从 search_articles 的结果里来。"
            f"长文章会分页，每页约 {LIBRARY_PAGE_SIZE} 字，末尾会说明怎么读下一页"
        ),
        schema=ReadArticleInput,
        execute=read_article,
    )
    return [search_tool, read_tool]
