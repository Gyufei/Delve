from dataclasses import dataclass
from typing import Protocol


@dataclass
class PageElement:
    ref: str
    role: str
    name: str
    value: str | None = None
    disabled: bool = False
    password: bool = False


@dataclass
class PageSnapshot:
    url: str
    title: str
    text: str
    elements: list[PageElement]


class BrowserPage(Protocol):
    def goto(self, url: str) -> None: ...

    def snapshot(self) -> PageSnapshot: ...

    def click(self, ref: str) -> None: ...

    def fill(self, ref: str, text: str, submit: bool) -> None: ...

    def close(self) -> None: ...


class BrowserBackend(Protocol):
    def open(self) -> BrowserPage: ...

    def close(self) -> None: ...
