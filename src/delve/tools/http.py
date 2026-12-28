from typing import Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ..core.text import truncate
from ..core.tool import Tool, ToolBlockedError, ToolContext, define_tool


class HttpRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(description="完整的网址，以 http:// 或 https:// 开头")
    method: Literal["GET", "POST"] = Field(description="请求方法")
    body: str | None = Field(description="POST 请求的请求体，比如一段 JSON；GET 请求填 null")


def create_http_tool(timeout_ms: int = 10_000, max_chars: int = 8000) -> Tool:
    def http_request(input: HttpRequestInput, context: ToolContext) -> str:
        scheme = urlparse(input.url).scheme
        if scheme not in ("http", "https"):
            raise ToolBlockedError(f"只支持 http 和 https，不支持 {scheme}:")
        headers = {"Content-Type": "application/json"} if input.method == "POST" else None
        try:
            response = httpx.request(
                input.method,
                input.url,
                content=(input.body or "").encode("utf-8") if input.method == "POST" else None,
                headers=headers,
                timeout=timeout_ms / 1000,
                follow_redirects=True,
            )
        except httpx.TimeoutException:
            raise TimeoutError(f"请求超时（{timeout_ms / 1000:g} 秒）：{input.url}") from None
        return f"HTTP {response.status_code}\n{truncate(response.text, max_chars)}"

    return define_tool(
        name="http_request",
        description="发送一个 HTTP 请求，返回状态码和响应内容。用来调用网络接口或者获取网页的原始内容",
        schema=HttpRequestInput,
        execute=http_request,
        requires_approval=lambda input: input.method == "POST",
        risk=lambda input: "irreversible" if input.method == "POST" else "read",
    )


http_request = create_http_tool()
