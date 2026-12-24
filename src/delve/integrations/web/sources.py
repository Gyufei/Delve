from dataclasses import dataclass


@dataclass
class Source:
    id: int
    url: str
    title: str
    content: str | None = None


class SourceRegistry:
    def __init__(self) -> None:
        self._by_url: dict[str, Source] = {}
        self._all: list[Source] = []

    def add(self, url: str, title: str, content: str | None = None) -> Source:
        key = url.split("#")[0]
        source = self._by_url.get(key)
        if source is not None:
            if not source.title and title:
                source.title = title
        else:
            source = Source(id=len(self._all) + 1, url=key, title=title)
            self._by_url[key] = source
            self._all.append(source)
        text = content.strip() if content is not None else ""
        if text and (source.content is None or text not in source.content):
            source.content = (
                f"{source.content}\n\n{text}" if source.content else text
            )
        return source

    def get(self, source_id: int) -> Source | None:
        if 1 <= source_id <= len(self._all):
            return self._all[source_id - 1]
        return None

    def list(self) -> list[Source]:
        return list(self._all)


def create_source_registry() -> SourceRegistry:
    return SourceRegistry()
