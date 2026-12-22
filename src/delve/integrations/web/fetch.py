import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from ...core.types import OperationResult, Outcome
from ..html import html_to_markdown


@dataclass
class FetchedPage:
    url: str
    title: str
    markdown: str


class _FetchFailed(Exception):
    def __init__(
        self,
        message: str,
        *,
        outcome: Outcome = "error",
        code: str = "fetch_failed",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.code = code
        self.metadata = metadata or {}


def _is_private_ipv4(a: int, b: int) -> bool:
    return (
        a == 127
        or a == 10
        or a == 0
        or (a == 172 and 16 <= b <= 31)
        or (a == 192 and b == 168)
        or (a == 169 and b == 254)
        or (a == 100 and 64 <= b <= 127)
    )


def is_private_host(hostname: str) -> bool:
    host = hostname.strip("[]").lower()
    if (
        host == "localhost"
        or host.endswith(".localhost")
        or host in ("::1", "::", "0.0.0.0")
    ):
        return True
    if host.startswith(("fc", "fd", "fe80")) and ":" in host:
        return True
    mapped_hex = re.match(r"^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$", host)
    if mapped_hex:
        high = int(mapped_hex.group(1), 16)
        return _is_private_ipv4(high >> 8, high & 0xFF)
    candidate = host.removeprefix("::ffff:")
    ipv4 = re.match(r"^(\d+)\.(\d+)\.(\d+)\.(\d+)$", candidate)
    if not ipv4:
        return False
    return _is_private_ipv4(int(ipv4.group(1)), int(ipv4.group(2)))


def _detect_charset(content_type: str, head: bytes) -> str:
    from_header = re.search(r"""charset=["']?([\w-]+)""", content_type, re.I)
    if from_header:
        return from_header.group(1)
    sniff = head.decode("latin-1")
    from_meta = re.search(r"""<meta[^>]+charset=["']?([\w-]+)""", sniff, re.I)
    return from_meta.group(1) if from_meta else "utf-8"


def _decode(data: bytes, charset: str) -> str:
    try:
        return data.decode(charset, errors="replace")
    except LookupError:
        return data.decode("utf-8", errors="replace")


def _read_limited(response: httpx.Response, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        if total >= max_bytes:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)[:max_bytes]


def _parse_url(url: str) -> Any:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        _ = parsed.port
    except ValueError:
        raise _FetchFailed(
            f"网址格式不对：{url}。要写完整的网址，以 http:// 或 https:// 开头",
            code="invalid_url",
        ) from None
    if not parsed.scheme or not parsed.netloc or host is None:
        raise _FetchFailed(
            f"网址格式不对：{url}。要写完整的网址，以 http:// 或 https:// 开头",
            code="invalid_url",
        )
    return parsed


REDIRECT_STATUSES = {301, 302, 303, 307, 308}


def _fetch_page(
    url: str,
    *,
    timeout_ms: int = 15_000,
    max_bytes: int = 2_000_000,
    allow_private: bool = False,
) -> FetchedPage:
    parsed = _parse_url(url)
    if parsed.scheme not in ("http", "https"):
        raise _FetchFailed(
            f"只能打开 http 和 https 的网址，不支持 {parsed.scheme}:",
            outcome="blocked",
            code="guardrail_rejected",
        )
    if not allow_private and is_private_host(parsed.hostname or ""):
        raise _FetchFailed(
            f"不能访问本机或内网的地址：{parsed.hostname}",
            outcome="blocked",
            code="guardrail_rejected",
        )

    timeout_seconds = timeout_ms / 1000
    headers = {
        "User-Agent": "delve/0.1 (research assistant)",
        "Accept": "text/html,text/plain,text/markdown;q=0.9,*/*;q=0.5",
    }
    current = parsed
    with httpx.Client(follow_redirects=False, timeout=timeout_seconds) as client:
        for hops in range(6):
            try:
                with client.stream("GET", current.geturl(), headers=headers) as response:
                    status = response.status_code
                    if status in REDIRECT_STATUSES:
                        location = response.headers.get("location")
                        if location:
                            if hops == 5:
                                raise _FetchFailed(
                                    f"网页跳转次数太多：{url}。可以换搜索结果里的另一个网址",
                                    code="too_many_redirects",
                                )
                            next_url = urljoin(current.geturl(), location)
                            next_parsed = _parse_url(next_url)
                            if next_parsed.scheme not in ("http", "https"):
                                raise _FetchFailed(
                                    f"只能打开 http 和 https 的网址，不支持 {next_parsed.scheme}:",
                                    outcome="blocked",
                                    code="guardrail_rejected",
                                )
                            if not allow_private and is_private_host(
                                next_parsed.hostname or ""
                            ):
                                raise _FetchFailed(
                                    "网页跳转到了本机或内网的地址，不能访问",
                                    outcome="blocked",
                                    code="guardrail_rejected",
                                )
                            current = next_parsed
                            continue
                    if not 200 <= status < 300:
                        raise _FetchFailed(
                            f"HTTP {status}：打不开 {url}。可以换搜索结果里的另一个网址",
                            code="http_error",
                            metadata={"status": status},
                        )
                    content_type = response.headers.get("content-type", "")
                    is_html = (
                        re.search(r"html|xml", content_type, re.I) is not None
                        or content_type == ""
                    )
                    if not is_html and re.search(
                        r"^text/|json", content_type, re.I
                    ) is None:
                        raise _FetchFailed(
                            f"这个网址的内容不是网页，而是 {content_type.split(';')[0]}。"
                            "fetch_page 只能读网页和纯文本",
                            code="unsupported_content_type",
                            metadata={"content_type": content_type},
                        )
                    final_url = current.geturl()
                    raw = _read_limited(response, max_bytes)
                    text = _decode(raw, _detect_charset(content_type, raw[:2048]))
                    if not is_html:
                        return FetchedPage(
                            url=final_url, title="", markdown=text.strip()
                        )
                    page = html_to_markdown(text, final_url)
                    return FetchedPage(
                        url=final_url,
                        title=page.title,
                        markdown=page.markdown,
                    )
            except httpx.TimeoutException:
                raise _FetchFailed(
                    f"打开网页超时（{timeout_seconds:g} 秒）：{url}。"
                    "可以换搜索结果里的另一个网址",
                    code="timeout",
                ) from None
            except httpx.HTTPError as error:
                raise _FetchFailed(
                    f"打不开这个网址：{url}（{error}）。"
                    "可以换搜索结果里的另一个网址",
                    code="network_error",
                ) from error
    raise _FetchFailed(
        f"打不开这个网址：{url}。可以换搜索结果里的另一个网址",
        code="fetch_failed",
    )


def fetch_page(
    url: str,
    *,
    timeout_ms: int = 15_000,
    max_bytes: int = 2_000_000,
    allow_private: bool = False,
) -> OperationResult[FetchedPage]:
    try:
        page = _fetch_page(
            url,
            timeout_ms=timeout_ms,
            max_bytes=max_bytes,
            allow_private=allow_private,
        )
    except _FetchFailed as error:
        return OperationResult(
            outcome=error.outcome,
            code=error.code,
            message=str(error),
            metadata=error.metadata,
        )
    return OperationResult(value=page)
