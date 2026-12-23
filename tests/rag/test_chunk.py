from delve.rag.chunk import (
    Section,
    chunk_markdown,
    embedding_text,
    split_long,
    split_section,
    split_sections,
)
from tests.rag.helpers import DOCS


def test_split_sections_heading_paths_and_code_fence():
    sections = split_sections(DOCS["guide/deploy.md"])
    assert [section.heading for section in sections] == [
        "部署",
        "部署 > 用 Docker 部署",
        "部署 > 上线前的检查",
    ]
    assert "docker run" in sections[1].body

    markdown = "# A\n\n## B\n\nb 的内容\n\n# C\n\n```sh\n# 这是注释\necho hi\n```"
    sections = split_sections(markdown)
    assert [section.heading for section in sections] == ["A > B", "C"]
    assert "# 这是注释" in sections[1].body


def test_split_sections_without_heading():
    assert split_sections(DOCS["notes.txt"]) == [Section(heading="", body=DOCS["notes.txt"])]


def test_split_section_packs_paragraphs():
    body = "\n\n".join([("一" * 30), ("二" * 30), ("三" * 30)])
    assert split_section(body, 70, 10) == [f"{'一' * 30}\n\n{'二' * 30}", "三" * 30]


def test_split_long_overlaps_and_finishes_at_end():
    text = "abcdefghijklmnopqrstuvwxyz"
    assert split_long(text, 10, 3) == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]
    assert split_long("short", 10, 3) == ["short"]


def test_chunk_markdown_ids_and_embedding_text():
    chunks = chunk_markdown(DOCS["guide/deploy.md"], "guide/deploy.md")
    assert [chunk.id for chunk in chunks] == [
        "guide/deploy.md#0",
        "guide/deploy.md#1",
        "guide/deploy.md#2",
    ]
    assert chunks[1].path == "guide/deploy.md"
    assert chunks[1].heading == "部署 > 用 Docker 部署"
    text = embedding_text(chunks[1])
    assert text.startswith("guide/deploy.md · 部署 > 用 Docker 部署\n运行 docker run")
