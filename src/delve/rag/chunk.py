import re
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str
    path: str
    heading: str
    text: str


@dataclass
class ChunkOptions:
    max_chars: int = 800
    overlap: int = 100


@dataclass
class Section:
    heading: str
    body: str


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def split_sections(markdown: str) -> list[Section]:
    sections: list[Section] = []
    path: list[str] = []
    body: list[str] = []
    in_code = False

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(
                Section(
                    heading=" > ".join(part for part in path if part),
                    body=text,
                )
            )
        body.clear()

    for line in markdown.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING_PATTERN.match(line)
        if match is None:
            body.append(line)
            continue
        flush()
        level = len(match.group(1))
        del path[level - 1 :]
        path.append(match.group(2))
    flush()
    return sections


def split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    step = max(1, max_chars - overlap)
    start = 0
    while start < len(text):
        pieces.append(text[start : start + max_chars])
        if start + max_chars >= len(text):
            break
        start += step
    return pieces


def split_section(body: str, max_chars: int, overlap: int) -> list[str]:
    blocks: list[str] = []
    current = ""
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", body)
        if paragraph.strip()
    ]
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                blocks.append(current)
            current = ""
            blocks.extend(split_long(paragraph, max_chars, overlap))
            continue
        joined = f"{current}\n\n{paragraph}" if current else paragraph
        if len(joined) <= max_chars:
            current = joined
        else:
            blocks.append(current)
            current = paragraph
    if current:
        blocks.append(current)
    return blocks


def chunk_markdown(
    markdown: str, path: str, options: ChunkOptions | None = None
) -> list[Chunk]:
    options = options or ChunkOptions()
    chunks: list[Chunk] = []
    for section in split_sections(markdown):
        for text in split_section(section.body, options.max_chars, options.overlap):
            chunks.append(
                Chunk(
                    id=f"{path}#{len(chunks)}",
                    path=path,
                    heading=section.heading,
                    text=text,
                )
            )
    return chunks


def embedding_text(chunk: Chunk) -> str:
    prefix = " · ".join(part for part in (chunk.path, chunk.heading) if part)
    return f"{prefix}\n{chunk.text}"
