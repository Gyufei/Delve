import json
import os
from typing import Any

import httpx
from pydantic import BaseModel

from .errors import ModelError, NetworkError, to_model_error
from .sse import parse_sse
from ..core.deadline import DeadlineExceededError
from ..core.types import (
    AssistantMessage,
    ChatOptions,
    ChatRequest,
    ChatResult,
    Message,
    Model,
    ToolCall,
    to_api_dict,
)
from ..core.usage import Usage, empty_usage, parse_usage


class OpenAIConfig(BaseModel):
    base_url: str
    api_key: str
    model: str


def openai_config_from_env() -> OpenAIConfig:
    base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("OPENAI_API_KEY", "")
    model = os.environ.get("OPENAI_MODEL", "")
    if not base_url or not api_key or not model:
        raise RuntimeError(
            "请先在 .env 或环境变量里配置 OPENAI_BASE_URL、OPENAI_API_KEY、OPENAI_MODEL"
        )
    return OpenAIConfig(base_url=base_url, api_key=api_key, model=model)


def _to_openai_message(message: Message) -> dict[str, Any]:
    data = to_api_dict(message)
    data.pop("thinking_blocks", None)
    return data


def to_request_body(request: ChatRequest, model: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [_to_openai_message(message) for message in request.messages],
    }
    if request.tools:
        body["tools"] = request.tools
    if request.tool_choice is not None:
        body["tool_choice"] = request.tool_choice
    if request.response_format is not None:
        body["response_format"] = request.response_format
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.max_tokens is not None:
        body["max_tokens"] = request.max_tokens
    if request.stop is not None:
        body["stop"] = request.stop
    return body


class Accumulator:
    def __init__(self) -> None:
        self._content = ""
        self._reasoning = ""
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._finish_reason = ""
        self._usage: Usage = empty_usage()

    def push(self, chunk: dict[str, Any]) -> tuple[str, str]:
        if chunk.get("usage"):
            self._usage = parse_usage(chunk["usage"])
        choices = chunk.get("choices") or []
        if not choices:
            return "", ""
        choice = choices[0]
        if choice.get("finish_reason"):
            self._finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or {}
        text = delta.get("content") or ""
        thinking = delta.get("reasoning_content") or ""
        self._content += text
        self._reasoning += thinking
        for part in delta.get("tool_calls") or []:
            call = self._tool_calls.setdefault(
                part["index"],
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if part.get("id"):
                call["id"] = part["id"]
            function = part.get("function") or {}
            if function.get("name"):
                call["function"]["name"] = function["name"]
            call["function"]["arguments"] += function.get("arguments") or ""
        return text, thinking

    def result(self) -> ChatResult:
        calls = [ToolCall.model_validate(self._tool_calls[index]) for index in sorted(self._tool_calls)]
        message = AssistantMessage(
            content=self._content or (None if calls else ""),
            tool_calls=calls,
        )
        if self._reasoning:
            message.reasoning_content = self._reasoning
        return ChatResult(message=message, finish_reason=self._finish_reason, usage=self._usage)


def create_accumulator() -> Accumulator:
    return Accumulator()


class OpenAIModel:
    def __init__(self, config: OpenAIConfig) -> None:
        self.name = f"openai:{config.model}"
        self._config = config

    def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult:
        options = options or ChatOptions()
        config = self._config
        body = {
            **to_request_body(request, config.model),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
        }
        if options.signal is not None and options.signal.is_set():
            raise DeadlineExceededError()
        timeout = options.timeout_ms / 1000 if options.timeout_ms is not None else 120
        with httpx.stream(
            "POST",
            f"{config.base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=body,
            timeout=timeout,
        ) as response:
            if response.is_error:
                response.read()
                raise to_model_error(response)
            accumulator = create_accumulator()
            finished = False
            for event in parse_sse(response.iter_bytes()):
                if options.signal is not None and options.signal.is_set():
                    raise DeadlineExceededError()
                data = event.data
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                error = chunk.get("error")
                if error:
                    detail = error.get("message") if isinstance(error, dict) else str(error)
                    raise ModelError(response.status_code, f"模型在输出过程中出错：{detail}")
                text, reasoning = accumulator.push(chunk)
                if reasoning and options.on_reasoning:
                    options.on_reasoning(reasoning)
                if text and options.on_text:
                    options.on_text(text)
                choices = chunk.get("choices") or []
                if choices and choices[0].get("finish_reason"):
                    finished = True
        if not finished:
            raise NetworkError("流式响应没有正常结束：还没收到 finish_reason，连接就关闭了")
        return accumulator.result()


def create_openai_model(config: OpenAIConfig | None = None) -> Model:
    return OpenAIModel(config or openai_config_from_env())
