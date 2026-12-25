from types import SimpleNamespace

import pytest

from delve.integrations.browser import create_chrome_browser


class _Route:
    def __init__(self, url: str) -> None:
        self.request = SimpleNamespace(url=url)
        self.aborted: str | None = None
        self.continued = False

    def abort(self, *, error_code: str) -> None:
        self.aborted = error_code

    def continue_(self) -> None:
        self.continued = True


class _Page:
    def __init__(self) -> None:
        self.timeout: float | None = None

    def set_default_timeout(self, timeout: float) -> None:
        self.timeout = timeout


class _Context:
    def __init__(self, record: dict) -> None:
        self.record = record
        self.closed = False

    def new_page(self) -> _Page:
        page = _Page()
        self.record["pages"].append(page)
        return page

    def route(self, pattern: str, handler) -> None:
        self.record["routes"].append((pattern, handler))

    def close(self) -> None:
        self.closed = True
        self.record["context_closed"] = True


class _Browser:
    def __init__(self, record: dict) -> None:
        self.record = record
        self.closed = False

    def new_context(self, **kwargs):
        self.record["context_args"] = kwargs
        context = _Context(self.record)
        self.record["context"] = context
        return context

    def close(self) -> None:
        self.closed = True
        self.record["browser_closed"] = True


class _Chromium:
    def __init__(self, record: dict, error: Exception | None = None) -> None:
        self.record = record
        self.error = error

    def launch(self, **kwargs):
        self.record["launch_args"] = kwargs
        if self.error is not None:
            raise self.error
        browser = _Browser(self.record)
        self.record["browser"] = browser
        return browser


class _Playwright:
    def __init__(self, record: dict, error: Exception | None = None) -> None:
        self.record = record
        self.chromium = _Chromium(record, error)

    def stop(self) -> None:
        self.record["stopped"] = True


def fake_sync_playwright(monkeypatch, record: dict, error: Exception | None = None):
    def make():
        playwright = _Playwright(record, error)

        class Starter:
            def start(self):
                record["started"] = True
                return playwright

        return Starter()

    monkeypatch.setattr("playwright.sync_api.sync_playwright", make)


def test_chrome_browser_launches_local_chrome_and_intercepts_requests(
    monkeypatch,
):
    record: dict = {"pages": [], "routes": []}
    fake_sync_playwright(monkeypatch, record)
    browser = create_chrome_browser()
    browser.open()
    assert record["started"] is True
    assert record["launch_args"] == {"channel": "chrome", "headless": True}
    assert record["context_args"] == {
        "accept_downloads": False,
        "service_workers": "block",
    }
    assert record["pages"][0].timeout == 15_000
    pattern, handler = record["routes"][0]
    assert pattern == "**/*"

    allowed = _Route("https://example.com/news")
    handler(allowed)
    assert allowed.continued is True
    assert allowed.aborted is None
    blocked = _Route("http://127.0.0.1/admin")
    handler(blocked)
    assert blocked.aborted == "blockedbyclient"
    assert blocked.continued is False

    browser.close()
    assert record["context_closed"] is True
    assert record["browser_closed"] is True
    assert record["stopped"] is True


def test_chrome_browser_reports_missing_chrome(monkeypatch):
    record: dict = {"pages": [], "routes": []}
    fake_sync_playwright(
        monkeypatch, record, RuntimeError("Chrome executable not found")
    )
    browser = create_chrome_browser()
    with pytest.raises(RuntimeError, match="启动本机 Chrome 失败") as caught:
        browser.open()
    assert "Google Chrome" in str(caught.value)
    assert record["stopped"] is True
    browser.close()
