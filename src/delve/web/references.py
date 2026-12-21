import re
from dataclasses import dataclass

from .sources import Source, SourceRegistry


@dataclass
class References:
    text: str
    cited: list[Source]
    unknown: list[int]


def format_references(answer: str, sources: SourceRegistry) -> References:
    cited: list[Source] = []
    unknown: list[int] = []
    for match in re.finditer(r"\[(\d+(?:\s*[,，]\s*\d+)*)\](?!\()", answer):
        for raw_id in re.split(r"\s*[,，]\s*", match.group(1)):
            source_id = int(raw_id)
            source = sources.get(source_id)
            if source is not None:
                if all(item.id != source.id for item in cited):
                    cited.append(source)
            elif source_id not in unknown:
                unknown.append(source_id)
    if not cited:
        return References(text=answer, cited=cited, unknown=unknown)
    lines = "\n".join(
        f"[{source.id}] {source.title or '（无标题）'} {source.url}"
        for source in cited
    )
    return References(
        text=f"{answer}\n\n来源：\n{lines}",
        cited=cited,
        unknown=unknown,
    )
