import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx

from ..core.failover import AllFailedError, Cooldowns, FailoverInfo, run_with_failover
from ..core.types import OperationResult
from .html import strip_tags


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    published_at: str | None = None


class _SearchFailed(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.metadata = metadata or {}


def _failed(error: _SearchFailed, provider: str) -> OperationResult[list[SearchResult]]:
    return OperationResult(
        outcome="error",
        code=error.code,
        message=str(error),
        metadata={"provider": provider, **error.metadata},
    )


class SearchProvider(Protocol):
    name: str

    def search(
        self, query: str, limit: int = 5
    ) -> OperationResult[list[SearchResult]]: ...


def _request_json(
    name: str,
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout_ms: int,
) -> Any:
    timeout = timeout_ms / 1000
    try:
        response = httpx.request(
            method,
            url,
            headers=headers,
            json=json_body,
            timeout=timeout,
            follow_redirects=True,
        )
    except httpx.TimeoutException:
        raise _SearchFailed(
            f"{name} 搜索超时（{timeout:g} 秒）", code="timeout"
        ) from None
    except httpx.HTTPError as error:
        raise _SearchFailed(
            f"{name} 搜索网络出错：{error}", code="network_error"
        ) from error
    text = response.text
    if not 200 <= response.status_code < 300:
        raise _SearchFailed(
            f"{name} 搜索出错：HTTP {response.status_code} {text[:200]}",
            code="http_error",
            metadata={"status": response.status_code},
        )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise _SearchFailed(
            f"{name} 返回的不是 JSON：{text[:200]}", code="invalid_response"
        ) from None


class _TavilySearch:
    name = "tavily"

    def __init__(self, api_key: str, base_url: str, timeout_ms: int) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._timeout_ms = timeout_ms

    def search(
        self, query: str, limit: int = 5
    ) -> OperationResult[list[SearchResult]]:
        try:
            data = _request_json(
                "Tavily",
                f"{self._base_url}/search",
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
                json_body={"query": query, "max_results": limit},
                timeout_ms=self._timeout_ms,
            )
            return OperationResult(
                value=[
                    SearchResult(
                        title=item.get("title") or "",
                        url=item.get("url") or "",
                        snippet=item.get("content") or "",
                        published_at=item.get("published_date") or None,
                    )
                    for item in data.get("results") or []
                ]
            )
        except _SearchFailed as error:
            return _failed(error, self.name)


class _BochaSearch:
    name = "bocha"

    def __init__(self, api_key: str, base_url: str, timeout_ms: int) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._timeout_ms = timeout_ms

    def search(
        self, query: str, limit: int = 5
    ) -> OperationResult[list[SearchResult]]:
        try:
            data = _request_json(
                "博查",
                f"{self._base_url}/v1/web-search",
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._api_key}",
                },
                json_body={"query": query, "count": limit, "summary": True},
                timeout_ms=self._timeout_ms,
            )
            code = data.get("code")
            if code is not None:
                try:
                    numeric_code = float(code)
                except (TypeError, ValueError):
                    numeric_code = None
                if numeric_code != 200:
                    message = data.get("msg") or data.get("message") or ""
                    raise _SearchFailed(
                        f"博查搜索出错：{code} {message}".strip(),
                        code="provider_error",
                        metadata={"provider_code": code},
                    )
            pages = (data.get("data") or {}).get("webPages") or {}
            return OperationResult(
                value=[
                    SearchResult(
                        title=item.get("name") or "",
                        url=item.get("url") or "",
                        snippet=item.get("summary") or item.get("snippet") or "",
                        published_at=item.get("datePublished") or None,
                    )
                    for item in pages.get("value") or []
                ]
            )
        except _SearchFailed as error:
            return _failed(error, self.name)


class _BraveSearch:
    name = "brave"

    def __init__(self, api_key: str, base_url: str, timeout_ms: int) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._timeout_ms = timeout_ms

    def search(
        self, query: str, limit: int = 5
    ) -> OperationResult[list[SearchResult]]:
        try:
            query_string = urlencode({"q": query, "count": str(limit)})
            data = _request_json(
                "Brave",
                f"{self._base_url}/res/v1/web/search?{query_string}",
                headers={
                    "Accept": "application/json",
                    "X-Subscription-Token": self._api_key,
                },
                timeout_ms=self._timeout_ms,
            )
            results = (data.get("web") or {}).get("results") or []
            return OperationResult(
                value=[
                    SearchResult(
                        title=strip_tags(item.get("title") or ""),
                        url=item.get("url") or "",
                        snippet=strip_tags(item.get("description") or ""),
                        published_at=item.get("page_age") or None,
                    )
                    for item in results
                ]
            )
        except _SearchFailed as error:
            return _failed(error, self.name)


def create_tavily_search(
    api_key: str,
    *,
    base_url: str = "https://api.tavily.com",
    timeout_ms: int = 15_000,
) -> SearchProvider:
    return _TavilySearch(api_key, base_url, timeout_ms)


def create_bocha_search(
    api_key: str,
    *,
    base_url: str = "https://api.bochaai.com",
    timeout_ms: int = 15_000,
) -> SearchProvider:
    return _BochaSearch(api_key, base_url, timeout_ms)


def create_brave_search(
    api_key: str,
    *,
    base_url: str = "https://api.search.brave.com",
    timeout_ms: int = 15_000,
) -> SearchProvider:
    return _BraveSearch(api_key, base_url, timeout_ms)


SEARCH_PROVIDERS = ("tavily", "bocha", "brave")


def search_provider_from_env(
    env: Mapping[str, str] | None = None,
) -> SearchProvider | None:
    values = os.environ if env is None else env
    name = values.get("SEARCH_PROVIDER")
    if not name:
        return None
    if name not in SEARCH_PROVIDERS:
        raise ValueError(
            f"SEARCH_PROVIDER 只能是 {'、'.join(SEARCH_PROVIDERS)}，现在是 {name}"
        )
    key_name = f"{name.upper()}_API_KEY"
    api_key = values.get(key_name)
    if not api_key:
        raise ValueError(f"SEARCH_PROVIDER 是 {name}，但没有填 {key_name}")
    create = {
        "tavily": create_tavily_search,
        "bocha": create_bocha_search,
        "brave": create_brave_search,
    }[name]
    return create(api_key)


class _SearchOutcomeError(Exception):
    def __init__(self, result: OperationResult[list[SearchResult]]) -> None:
        super().__init__(result.message or result.code or "搜索失败")
        self.result = result


class FailoverSearchProvider:
    def __init__(
        self,
        providers: list[SearchProvider],
        *,
        cooldowns: Cooldowns | None = None,
        on_failover=None,
    ) -> None:
        if not providers:
            raise ValueError("至少要有一个搜索服务")
        self._providers = providers
        self.name = ">".join(provider.name for provider in providers)
        self._cooldowns = cooldowns or Cooldowns()
        self._on_failover = on_failover

    def search(
        self, query: str, limit: int = 5
    ) -> OperationResult[list[SearchResult]]:
        def call(provider: SearchProvider) -> OperationResult[list[SearchResult]]:
            result = provider.search(query, limit)
            if result.outcome == "ok":
                return result
            raise _SearchOutcomeError(result)

        try:
            return run_with_failover(
                self._providers,
                call,
                cooldowns=self._cooldowns,
                should_failover=lambda _error, _kind: True,
                error_kind=lambda error: (
                    error.result.code or "search_error"
                    if isinstance(error, _SearchOutcomeError)
                    else type(error).__name__
                ),
                on_failover=self._on_failover,
            )
        except AllFailedError as error:
            attempts = [
                {
                    "provider": getattr(attempt, "name", ""),
                    "kind": attempt.kind,
                    "message": str(attempt.error),
                }
                for attempt in error.attempts
            ]
            last = None
            if error.attempts and isinstance(error.attempts[-1].error, _SearchOutcomeError):
                last = error.attempts[-1].error.result
            return OperationResult(
                outcome="error",
                code="all_failed",
                message=str(error),
                metadata={
                    "attempts": attempts,
                    **({"last_code": last.code} if last and last.code else {}),
                },
            )


def with_search_failover(
    providers: list[SearchProvider],
    *,
    cooldowns: Cooldowns | None = None,
    on_failover=None,
) -> SearchProvider:
    return FailoverSearchProvider(
        providers, cooldowns=cooldowns, on_failover=on_failover
    )
