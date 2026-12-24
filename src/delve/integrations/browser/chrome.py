import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .page import BrowserBackend, BrowserPage, PageElement, PageSnapshot
from .policy import UrlPolicy, check_url

SNAPSHOT_SCRIPT = r"""(() => {
  const ATTR = 'data-agent-ref';
  for (const el of document.querySelectorAll('[' + ATTR + ']')) el.removeAttribute(ATTR);
  const visible = (el) => {
    const rect = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    return rect.width > 0 && rect.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
  };
  const BUTTON_TYPES = ['button', 'submit', 'reset', 'image'];
  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag !== 'input') return 'button';
    const type = (el.getAttribute('type') || 'text').toLowerCase();
    if (BUTTON_TYPES.includes(type)) return 'button';
    if (type === 'checkbox' || type === 'radio') return type;
    if (type === 'search') return 'searchbox';
    return 'textbox';
  };
  const clean = (text) => (text || '').replace(/\s+/g, ' ').trim().slice(0, 80);
  const nameOf = (el) =>
    clean(el.getAttribute('aria-label')) || clean(el.innerText) || clean(BUTTON_TYPES.includes(el.type) ? el.value : '') ||
    clean(el.getAttribute('placeholder')) || clean(el.getAttribute('title')) || clean(el.getAttribute('alt'));
  const selector = 'a[href], button, input:not([type=hidden]), textarea, select, [role=button], [role=link], [role=tab], [role=menuitem]';
  const elements = [];
  for (const el of document.querySelectorAll(selector)) {
    if (!visible(el)) continue;
    const ref = 'e' + (elements.length + 1);
    el.setAttribute(ATTR, ref);
    const role = roleOf(el);
    const typing = ['textbox', 'searchbox', 'combobox'].includes(role);
    elements.push({
      ref,
      role,
      name: nameOf(el),
      value: typing && el.value ? String(el.value) : undefined,
      disabled: el.disabled === true || el.getAttribute('aria-disabled') === 'true' || undefined,
      password: el.type === 'password' || undefined,
    });
  }
  return { url: location.href, title: document.title, text: document.body ? document.body.innerText : '', elements };
})()"""


@dataclass
class ChromeOptions:
    cdp_url: str
    allow_private: bool = False
    allowed_hosts: Sequence[str] | None = None
    timeout_ms: int = 15_000


class _Worker:
    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="delve-chrome"
        )

    def run(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self._executor is None:
            raise RuntimeError("浏览器已经关闭")
        return self._executor.submit(fn, *args).result()

    def shutdown(self) -> None:
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def _to_page_snapshot(data: dict[str, Any]) -> PageSnapshot:
    elements = [
        PageElement(
            ref=str(item.get("ref", "")),
            role=str(item.get("role", "")),
            name=str(item.get("name") or ""),
            value=item.get("value"),
            disabled=bool(item.get("disabled", False)),
            password=bool(item.get("password", False)),
        )
        for item in data.get("elements") or []
    ]
    return PageSnapshot(
        url=str(data.get("url") or ""),
        title=str(data.get("title") or ""),
        text=str(data.get("text") or ""),
        elements=elements,
    )


class _ChromePage:
    def __init__(
        self, worker: _Worker, page: Any, *, timeout_ms: int
    ) -> None:
        self._worker = worker
        self._page = page
        self._timeout_ms = timeout_ms

    def goto(self, url: str) -> None:
        self._worker.run(self._goto, url)

    def _goto(self, url: str) -> None:
        self._page.goto(
            url, wait_until="domcontentloaded", timeout=self._timeout_ms
        )
        self._settle()

    def snapshot(self) -> PageSnapshot:
        data = self._worker.run(self._snapshot)
        return _to_page_snapshot(data)

    def _snapshot(self) -> dict[str, Any]:
        return self._page.evaluate(SNAPSHOT_SCRIPT)

    def click(self, ref: str) -> None:
        self._worker.run(self._click, ref)

    def _click(self, ref: str) -> None:
        self._element(ref).click()
        self._settle()

    def fill(self, ref: str, text: str, submit: bool) -> None:
        self._worker.run(self._fill, ref, text, submit)

    def _fill(self, ref: str, text: str, submit: bool) -> None:
        locator = self._element(ref)
        locator.fill(text)
        if submit:
            locator.press("Enter")
        self._settle()

    def close(self) -> None:
        self._worker.run(self._page.close)

    def _element(self, ref: str) -> Any:
        return self._page.locator(f'[data-agent-ref="{ref}"]')

    def _settle(self) -> None:
        try:
            self._page.wait_for_load_state("networkidle", timeout=3000)
        except Exception:
            pass


class ChromeBrowser:
    def __init__(self, options: ChromeOptions) -> None:
        self.options = options
        self._lock = threading.Lock()
        self._worker: _Worker | None = None
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._closed = False

    def open(self) -> BrowserPage:
        with self._lock:
            if self._closed:
                raise RuntimeError("浏览器已经关闭")
            if self._worker is None:
                self._worker = _Worker()
            worker = self._worker
        page = worker.run(self._new_page)
        return _ChromePage(
            worker, page, timeout_ms=self.options.timeout_ms
        )

    def _new_page(self) -> Any:
        if self._browser is None:
            self._start()
        page = self._context.new_page()
        page.set_default_timeout(self.options.timeout_ms)
        return page

    def _start(self) -> None:
        from playwright.sync_api import sync_playwright

        playwright = None
        try:
            playwright = sync_playwright().start()
            browser = playwright.chromium.connect_over_cdp(
                self.options.cdp_url
            )
        except Exception as error:
            if playwright is not None:
                try:
                    playwright.stop()
                except Exception:
                    pass
            raise RuntimeError(
                f"连不上本机 Chrome（{self.options.cdp_url}）：{error}。"
                "请先用远程调试端口启动 Chrome，并在 .env 设置 "
                "CHROME_DEBUG_URL"
            ) from error
        self._playwright = playwright
        self._browser = browser
        context = browser.new_context(
            accept_downloads=False, service_workers="block"
        )
        policy = UrlPolicy(
            allow_private=self.options.allow_private,
            allowed_hosts=(
                tuple(self.options.allowed_hosts)
                if self.options.allowed_hosts is not None
                else None
            ),
        )

        def route(route_item: Any) -> None:
            url = route_item.request.url
            if url.startswith(("http://", "https://")) and check_url(
                url, policy
            ):
                route_item.abort(error_code="blockedbyclient")
            else:
                route_item.continue_()

        context.route("**/*", route)
        self._context = context

    def close(self) -> None:
        with self._lock:
            worker = self._worker
            self._worker = None
            self._closed = True
        if worker is None:
            return
        try:
            worker.run(self._shutdown)
        finally:
            worker.shutdown()

    def _shutdown(self) -> None:
        for action in (
            lambda: self._context.close() if self._context is not None else None,
            lambda: self._browser.close() if self._browser is not None else None,
            lambda: self._playwright.stop() if self._playwright is not None else None,
        ):
            try:
                action()
            except Exception:
                pass
        self._context = None
        self._browser = None
        self._playwright = None


def create_chrome_browser(
    cdp_url: str,
    *,
    allow_private: bool = False,
    allowed_hosts: Sequence[str] | None = None,
    timeout_ms: int = 15_000,
) -> BrowserBackend:
    return ChromeBrowser(
        ChromeOptions(
            cdp_url=cdp_url,
            allow_private=allow_private,
            allowed_hosts=allowed_hosts,
            timeout_ms=timeout_ms,
        )
    )
