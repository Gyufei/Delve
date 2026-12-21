from dataclasses import dataclass


@dataclass
class Source:
    id: int
    url: str
    title: str


class SourceRegistry:
    def __init__(self) -> None:
        self._by_url: dict[str, Source] = {}
        self._all: list[Source] = []

    def add(self, url: str, title: str) -> Source:
        key = url.split("#")[0]
        existing = self._by_url.get(key)
        if existing is not None:
            if not existing.title and title:
                existing.title = title
            return existing
        source = Source(id=len(self._all) + 1, url=key, title=title)
        self._by_url[key] = source
        self._all.append(source)
        return source

    def get(self, source_id: int) -> Source | None:
        if 1 <= source_id <= len(self._all):
            return self._all[source_id - 1]
        return None

    def list(self) -> list[Source]:
        return list(self._all)


def create_source_registry() -> SourceRegistry:
    return SourceRegistry()
