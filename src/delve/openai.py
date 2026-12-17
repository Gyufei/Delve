import os
from typing import Any

import httpx
from pydantic import BaseModel

from .errors import to_model_error
from .types import AssistantMessage, ChatRequest, ChatResult, to_api_dict
from .usage import parse_usage


class LLMConfig(BaseModel):
    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_env(cls) -> "LLMConfig":
        base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
        api_key = os.environ.get("OPENAI_API_KEY", "")
        model = os.environ.get("OPENAI_MODEL", "")
        if not base_url or not api_key or not model:
            raise RuntimeError(
                "请先在 .env 或环境变量里配置 OPENAI_BASE_URL、OPENAI_API_KEY、OPENAI_MODEL"
            )
        return cls(base_url=base_url, api_key=api_key, model=model)


def to_request_body(request: ChatRequest, *, model: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [to_api_dict(message) for message in request.messages],
    }
    if request.tools:
        body["tools"] = request.tools
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.max_tokens is not None:
        body["max_tokens"] = request.max_tokens
    if request.stop is not None:
        body["stop"] = request.stop
    return body


def chat(request: ChatRequest, *, config: LLMConfig | None = None) -> ChatResult:
    config = config or LLMConfig.from_env()
    try:
        response = httpx.post(
            f"{config.base_url}/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.api_key}",
            },
            json=to_request_body(request, model=config.model),
            timeout=120,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise to_model_error(exc.response) from exc
    data = response.json()
    choice = data["choices"][0]
    return ChatResult(
        message=AssistantMessage.model_validate(choice["message"]),
        finish_reason=choice["finish_reason"],
        usage=parse_usage(data.get("usage")),
    )
