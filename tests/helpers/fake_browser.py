import copy
from dataclasses import dataclass, field

from delve.integrations.browser import (
    BrowserBackend,
    BrowserPage,
    PageElement,
    PageSnapshot,
)


@dataclass
class FakeState:
    url: str
    title: str
    text: str
    elements: list[PageElement]
    clicks: dict[str, str] = field(default_factory=dict)
    submits: dict[str, str] = field(default_factory=dict)


class FakeBrowser:
    def __init__(self, states: dict[str, FakeState]) -> None:
        self._states = states
        self._current: FakeState | None = None
        self._typed = ""
        self._opened = 0
        self.log: list[str] = []
        self._page = _FakePage(self)

    @property
    def opened(self) -> int:
        return self._opened

    def open(self) -> BrowserPage:
        self._opened += 1
        return self._page


class _FakePage:
    def __init__(self, browser: FakeBrowser) -> None:
        self._browser = browser

    def goto(self, url: str) -> None:
        self._browser.log.append(f"goto {url}")
        state = self._browser._states.get(url)
        if state is None:
            raise RuntimeError(f"net::ERR_NAME_NOT_RESOLVED at {url}")
        self._browser._current = state

    def snapshot(self) -> PageSnapshot:
        browser = self._browser
        current = browser._current
        if current is None:
            return PageSnapshot(
                url="about:blank", title="", text="", elements=[]
            )
        text = current.text.replace("{text}", browser._typed)
        return PageSnapshot(
            url=current.url,
            title=current.title,
            text=text,
            elements=copy.deepcopy(current.elements),
        )

    def click(self, ref: str) -> None:
        browser = self._browser
        browser.log.append(f"click {ref}")
        if browser._current is None:
            return
        next_name = browser._current.clicks.get(ref)
        if next_name is not None:
            browser._current = browser._states[next_name]

    def fill(self, ref: str, text: str, submit: bool) -> None:
        browser = self._browser
        suffix = " ⏎" if submit else ""
        browser.log.append(f"fill {ref} {text}{suffix}")
        browser._typed = text
        if submit and browser._current is not None:
            next_name = browser._current.submits.get(ref)
            if next_name is not None:
                browser._current = browser._states[next_name]

    def close(self) -> None:
        self._browser.log.append("close")


def spa_states(url: str) -> dict[str, FakeState]:
    elements = [
        PageElement(ref="e1", role="searchbox", name="搜索问题"),
        PageElement(ref="e2", role="textbox", name="密码", password=True),
        PageElement(ref="e3", role="button", name="加载更多"),
    ]
    return {
        url: FakeState(
            url=url,
            title="潮汐社区问答",
            text="潮汐社区问答\n问：3.0 支持 IPv6 吗？答：从 3.0.2 开始支持。",
            elements=elements,
            clicks={"e3": "more"},
            submits={"e1": "search"},
        ),
        "more": FakeState(
            url=url,
            title="潮汐社区问答",
            text=(
                "潮汐社区问答\n"
                "问：3.0 支持 IPv6 吗？答：从 3.0.2 开始支持。\n"
                "问：默认最大连接数是多少？答：10000，"
                "可以用 limits.max_connections 调整。"
            ),
            elements=[
                elements[0],
                elements[1],
                PageElement(
                    ref="e3", role="button", name="加载更多", disabled=True
                ),
            ],
        ),
        "search": FakeState(
            url=f"{url}?q=1",
            title="潮汐社区问答",
            text="搜索「{text}」：找到 1 条",
            elements=elements,
        ),
    }
