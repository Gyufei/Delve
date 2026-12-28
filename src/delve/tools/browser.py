from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from ..core.text import paginate
from ..core.tool import Tool, ToolContext, ToolFailure, define_tool
from ..integrations.browser import (
    BrowserPage,
    PageElement,
    PageSnapshot,
    UrlPolicy,
    check_url,
)
from ..integrations.web import SourceRegistry
from .web import wrap_untrusted


class BrowserOpenInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(description="完整的网址，以 http:// 或 https:// 开头")


class BrowserClickInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str = Field(description="元素的编号，比如 e3")


class BrowserTypeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: str = Field(description="输入框的编号，比如 e2")
    text: str = Field(description="要输入的文字")
    submit: bool = Field(
        default=False, description="输入以后按回车，默认 false"
    )


class BrowserReadInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1, description="读第几页")


def format_element(element: PageElement) -> str:
    value = (
        f"（值：{'******' if element.password else element.value}）"
        if element.value
        else ""
    )
    role = "password" if element.password else element.role
    name = element.name or "（没有名字）"
    disabled = "（不可用）" if element.disabled else ""
    return f"[{element.ref}] {role}「{name}」{value}{disabled}"


def format_snapshot(
    snapshot: PageSnapshot,
    *,
    max_elements: int = 60,
    page_size: int = 3000,
    page: int = 1,
) -> str:
    shown = [
        format_element(element)
        for element in snapshot.elements[:max_elements]
    ]
    more = len(snapshot.elements) - len(shown)
    if more > 0:
        shown.append(f"……还有 {more} 个元素没有列出")
    elements = "\n".join(shown) if shown else "（没有能操作的元素）"
    text = snapshot.text.strip()
    if text:
        paged = paginate(text, page, page_size)
        body = wrap_untrusted(paged.body)
        if paged.footer:
            footer = paged.footer.replace(
                "page=", "browser_read 的 page=", 1
            )
            body = f"{body}\n{footer}"
    else:
        body = "（页面上没有文字）"
    title = snapshot.title or "（无标题）"
    return (
        f"页面：{title}\n网址：{snapshot.url}\n\n"
        f"能操作的元素：\n{elements}\n\n正文：\n{body}"
    )


@dataclass
class BrowserToolsOptions:
    open: Callable[[], BrowserPage]
    sources: SourceRegistry | None = None
    allow_private: bool = False
    allowed_hosts: Sequence[str] | None = None
    max_elements: int = 60
    page_size: int = 3000


@dataclass
class BrowserTools:
    tools: list[Tool]
    _close: Callable[[], None]

    def close(self) -> None:
        self._close()


def create_browser_tools(options: BrowserToolsOptions) -> BrowserTools:
    policy = UrlPolicy(
        allow_private=options.allow_private,
        allowed_hosts=(
            tuple(options.allowed_hosts)
            if options.allowed_hosts is not None
            else None
        ),
    )
    tab: BrowserPage | None = None
    last: PageSnapshot | None = None

    def page() -> BrowserPage:
        nonlocal tab
        if tab is None:
            tab = options.open()
        return tab

    def look() -> str:
        nonlocal last
        last = page().snapshot()
        blocked = check_url(last.url, policy)
        if blocked:
            raise ToolFailure(
                f"页面跳转到了不允许访问的地址。{blocked}",
                outcome="blocked",
                code="guardrail_rejected",
            )
        content = last.text.strip() or None
        source = (
            options.sources.add(last.url, last.title, content)
            if options.sources is not None
            else None
        )
        header = f"来源 [{source.id}]\n" if source is not None else ""
        return f"{header}{format_snapshot(last, max_elements=options.max_elements, page_size=options.page_size)}"

    def find(ref: str) -> PageElement:
        if last is None:
            raise ValueError("还没有打开网页。先用 browser_open 打开一个网址")
        element = next(
            (item for item in last.elements if item.ref == ref), None
        )
        if element is None:
            raise ValueError(
                f"页面上没有 {ref}。编号只在最近一次看到的页面上有效，"
                "按最新的元素列表重新选"
            )
        if element.disabled:
            raise ValueError(f"{ref}（{element.name}）现在不可用")
        return element

    def browser_open(input: BrowserOpenInput, _context: ToolContext) -> str:
        blocked = check_url(input.url, policy)
        if blocked:
            raise ToolFailure(
                blocked, outcome="blocked", code="guardrail_rejected"
            )
        page().goto(input.url)
        return look()

    def browser_click(input: BrowserClickInput, _context: ToolContext) -> str:
        find(input.ref)
        page().click(input.ref)
        return look()

    def browser_type(input: BrowserTypeInput, _context: ToolContext) -> str:
        element = find(input.ref)
        if element.password:
            raise ToolFailure(
                "不能在网页上输入密码。需要登录的网页，请用户自己处理",
                outcome="blocked",
                code="guardrail_rejected",
            )
        if element.role not in ("textbox", "searchbox", "combobox"):
            raise ValueError(f"{input.ref} 是 {element.role}，不是输入框")
        page().fill(input.ref, input.text, input.submit)
        return look()

    def browser_read(input: BrowserReadInput, _context: ToolContext) -> str:
        if last is None:
            raise ValueError("还没有打开网页。先用 browser_open 打开一个网址")
        paged = paginate(
            last.text.strip(), input.page, options.page_size
        )
        parts = [wrap_untrusted(paged.body), paged.footer]
        return "\n".join(part for part in parts if part)

    browser_open_tool = define_tool(
        name="browser_open",
        description=(
            "在浏览器里打开一个网页，返回页面上能操作的元素（带编号）和正文。"
            "比 fetch_page 慢，只在 fetch_page 读不到内容、或者要点击、"
            "输入才能看到内容时用"
        ),
        schema=BrowserOpenInput,
        execute=browser_open,
    )
    browser_click_tool = define_tool(
        name="browser_click",
        description=(
            "点击页面上的一个元素（链接、按钮），返回点击以后的页面。"
            "编号来自最近一次返回的元素列表。不要点购买、支付、删除、"
            "提交订单这类按钮"
        ),
        schema=BrowserClickInput,
        execute=browser_click,
    )
    browser_type_tool = define_tool(
        name="browser_type",
        description=(
            "在输入框里输入文字，返回输入以后的页面。submit 为 true 时再按回车，"
            "比如在搜索框里搜索。不要在网页上输入密码和个人信息"
        ),
        schema=BrowserTypeInput,
        execute=browser_type,
        requires_approval=lambda input: input.submit,
        risk=lambda input: "irreversible" if input.submit else "read",
    )
    browser_read_tool = define_tool(
        name="browser_read",
        description=(
            "读当前页面正文的某一页。正文太长时，browser_open 只返回第 1 页"
        ),
        schema=BrowserReadInput,
        execute=browser_read,
    )

    def close() -> None:
        nonlocal tab, last
        current = tab
        tab = None
        last = None
        if current is not None:
            current.close()

    return BrowserTools(
        tools=[
            browser_open_tool,
            browser_click_tool,
            browser_type_tool,
            browser_read_tool,
        ],
        _close=close,
    )
