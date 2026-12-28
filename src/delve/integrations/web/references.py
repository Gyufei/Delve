from dataclasses import dataclass
import re

from ...core.types import AssistantMessage, Message
from .sources import Source, SourceRegistry

RESEARCH_TOOLS = frozenset(
    {
        "web_search",
        "fetch_page",
        "search_docs",
        "grep_docs",
        "read_doc",
        "delegate_research",
        "browser_open",
        "browser_click",
        "browser_type",
        "browser_read",
    }
)
CODE_BLOCK_PATTERN = re.compile(r"```[\s\S]*?```")
HEADING_PATTERN = re.compile(r"^#{1,6}\s.*$", re.MULTILINE)
LIST_MARKER_PATTERN = re.compile(r"^\s*(?:[-*]|\d+[.、)])\s+")
CITATION_START_PATTERN = re.compile(r"(^|[。！？\n])\s*\[\d+\]")
SOURCE_LIST_PATTERN = re.compile(
    r"^\s*(来源|参考资料|参考文献|References)\s*[:：]",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class References:
    text: str
    cited: list[Source]
    unknown: list[int]


@dataclass
class CitationReport:
    ok: bool
    cited: list[Source]
    problems: list[str]


def format_source_line(source: Source) -> str:
    if source.url.startswith("doc:"):
        return f"[{source.id}] 本地文档 {source.url[4:]}"
    return f"[{source.id}] {source.title or '（无标题）'} {source.url}"


def cited_ids(text: str) -> list[int]:
    ids: list[int] = []
    for match in re.finditer(r"\[(\d+(?:\s*[,，]\s*\d+)*)\](?!\()", text):
        for raw_id in re.split(r"\s*[,，]\s*", match.group(1)):
            source_id = int(raw_id)
            if source_id not in ids:
                ids.append(source_id)
    return ids


def split_sentences(text: str) -> list[str]:
    without_code = CODE_BLOCK_PATTERN.sub("", text)
    without_headings = HEADING_PATTERN.sub("", without_code)
    sentences: list[str] = []
    for part in re.split(r"(?<=[。！？!?])|\n", without_headings):
        sentence = LIST_MARKER_PATTERN.sub("", part).strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def used_research_tools(messages: list[Message]) -> bool:
    return any(
        isinstance(message, AssistantMessage)
        and any(call.function.name in RESEARCH_TOOLS for call in message.tool_calls)
        for message in messages
    )


def check_citations(
    answer: str, sources: SourceRegistry, *, researched: bool
) -> CitationReport:
    problems: list[str] = []
    cited: list[Source] = []
    for source_id in cited_ids(answer):
        source = sources.get(source_id)
        if source is not None:
            cited.append(source)
        else:
            problems.append(f"[{source_id}] 不是查到过的来源")
    if researched and not cited:
        problems.append("查过资料，但回答里没有任何引用")
    if researched:
        for sentence in split_sentences(answer):
            if re.search(r"\d", sentence) and not cited_ids(sentence):
                excerpt = (
                    f"{sentence[:40]}…" if len(sentence) > 40 else sentence
                )
                problems.append(
                    "这句话有具体的数字，但没有标明来源："
                    f"「{excerpt}」"
                )
    if CITATION_START_PATTERN.search(answer):
        problems.append("引用要写在句子的末尾，不要写在开头")
    if SOURCE_LIST_PATTERN.search(answer):
        problems.append(
            "回答里自己写了来源列表。来源列表由程序附上，不要自己写"
        )
    return CitationReport(ok=not problems, cited=cited, problems=problems)


def append_references(answer: str, cited: list[Source]) -> str:
    if not cited:
        return answer
    lines = "\n".join(format_source_line(source) for source in cited)
    return f"{answer}\n\n来源：\n{lines}"


def format_references(answer: str, sources: SourceRegistry) -> References:
    cited: list[Source] = []
    unknown: list[int] = []
    for source_id in cited_ids(answer):
        source = sources.get(source_id)
        if source is not None:
            cited.append(source)
        else:
            unknown.append(source_id)
    return References(
        text=append_references(answer, cited),
        cited=cited,
        unknown=unknown,
    )
