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
    RedactedThinkingBlock,
    ThinkingBlock,
    ToolCall,
    ToolCallFunction,
    ToolChoice,
)
from ..core.usage import Usage


class AnthropicConfig(BaseModel):
    base_url: str
    api_key: str
    model: str
    max_tokens: int | None = None


def anthropic_config_from_env() -> AnthropicConfig:
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "")
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    model = os.environ.get("ANTHROPIC_MODEL", "")
    if not base_url or not api_key or not model:
        raise RuntimeError("缺少 ANTHROPIC_BASE_URL、ANTHROPIC_API_KEY 或 ANTHROPIC_MODEL。先在 .env 里填好")
    return AnthropicConfig(base_url=base_url, api_key=api_key, model=model)


def _parse_arguments(arguments: str) -> Any:
    try:
        value = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, (dict, list)) else {}


def _to_anthropic_tool_choice(choice: ToolChoice) -> dict[str, Any]:
    if choice == "auto":
        return {"type": "auto"}
    if choice == "none":
        return {"type": "none"}
    if choice == "required":
        return {"type": "any"}
    return {"type": "tool", "name": choice["function"]["name"]}


def _to_blocks(message: Message) -> list[dict[str, Any]]:
    if message.role == "user":
        return [{"type": "text", "text": message.content}] if message.content else []
    if message.role == "tool":
        return [
            {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
        ]
    if message.role != "assistant":
        return []
    blocks: list[dict[str, Any]] = [
        block.model_dump() for block in (message.thinking_blocks or [])
    ]
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.function.name,
                "input": _parse_arguments(call.function.arguments),
            }
        )
    return blocks


def to_anthropic_request(request: ChatRequest, config: AnthropicConfig) -> dict[str, Any]:
    if request.response_format is not None:
        raise RuntimeError("Anthropic 协议的适配器还不支持 response_format")
    system = "\n\n".join(
        message.content for message in request.messages if message.role == "system"
    )
    messages: list[dict[str, Any]] = []
    for message in request.messages:
        if message.role == "system":
            continue
        blocks = _to_blocks(message)
        if not blocks:
            continue
        role = "assistant" if message.role == "assistant" else "user"
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})
    max_tokens = request.max_tokens
    if max_tokens is None:
        max_tokens = config.max_tokens
    if max_tokens is None:
        max_tokens = 8192
    body: dict[str, Any] = {
        "model": config.model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if system:
        body["system"] = system
    if request.tools:
        tools = []
        for tool in request.tools:
            function = tool["function"]
            item: dict[str, Any] = {
                "name": function["name"],
                "input_schema": function["parameters"],
            }
            if function.get("description") is not None:
                item["description"] = function["description"]
            tools.append(item)
        body["tools"] = tools
    if request.tool_choice is not None:
        body["tool_choice"] = _to_anthropic_tool_choice(request.tool_choice)
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.stop is not None:
        body["stop_sequences"] = request.stop
    return body


def to_finish_reason(stop_reason: str) -> str:
    mapping = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "tool_use": "tool_calls",
        "max_tokens": "length",
        "refusal": "content_filter",
    }
    return mapping.get(stop_reason, stop_reason)


def to_usage(raw: dict[str, Any]) -> Usage:
    cache_read = raw.get("cache_read_input_tokens") or 0
    cache_write = raw.get("cache_creation_input_tokens") or 0
    details = raw.get("output_tokens_details") or {}
    return Usage(
        input_tokens=(raw.get("input_tokens") or 0) + cache_read + cache_write,
        cached_tokens=cache_read,
        output_tokens=raw.get("output_tokens") or 0,
        reasoning_tokens=details.get("thinking_tokens") or 0,
    )


ERROR_STATUS = {"overloaded_error": 529, "rate_limit_error": 429, "api_error": 500}


class AnthropicAccumulator:
    def __init__(self) -> None:
        self._blocks: dict[int, dict[str, Any]] = {}
        self._stop_reason = ""
        self._usage: dict[str, Any] = {}
        self._stopped = False

    @property
    def stopped(self) -> bool:
        return self._stopped

    def push(self, event: dict[str, Any]) -> tuple[str, str]:
        event_type = event.get("type")
        if event_type == "message_start":
            self._usage = dict((event.get("message") or {}).get("usage") or {})
            return "", ""
        if event_type == "content_block_start":
            self._blocks[event["index"]] = {**event["content_block"], "json": ""}
            return "", ""
        if event_type == "content_block_delta":
            block = self._blocks[event["index"]]
            delta = event["delta"]
            delta_type = delta.get("type")
            if delta_type == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
                return delta.get("text", ""), ""
            if delta_type == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
                return "", delta.get("thinking", "")
            if delta_type == "input_json_delta":
                block["json"] += delta.get("partial_json", "")
            if delta_type == "signature_delta":
                block["signature"] = (block.get("signature") or "") + delta.get(
                    "signature", ""
                )
            return "", ""
        if event_type == "message_delta":
            stop_reason = (event.get("delta") or {}).get("stop_reason")
            if stop_reason is not None:
                self._stop_reason = stop_reason
            self._usage = {**self._usage, **(event.get("usage") or {})}
            return "", ""
        if event_type == "message_stop":
            self._stopped = True
            return "", ""
        if event_type == "error":
            error = event.get("error") or {}
            status = ERROR_STATUS.get(error.get("type"), 500)
            raise ModelError(
                status,
                f"模型在输出过程中出错：{error.get('message')}",
                type=error.get("type"),
            )
        return "", ""

    def result(self) -> ChatResult:
        blocks = [self._blocks[index] for index in sorted(self._blocks)]
        text = "".join(
            block.get("text", "") for block in blocks if block.get("type") == "text"
        )
        tool_calls = []
        for block in blocks:
            if block.get("type") != "tool_use":
                continue
            arguments = block.get("json") or json.dumps(
                block.get("input") or {}, ensure_ascii=False, separators=(",", ":")
            )
            tool_calls.append(
                ToolCall(
                    id=block["id"],
                    function=ToolCallFunction(
                        name=block["name"], arguments=arguments
                    ),
                )
            )
        thinking: list[ThinkingBlock | RedactedThinkingBlock] = []
        for block in blocks:
            if block.get("type") == "thinking":
                thinking.append(
                    ThinkingBlock(
                        thinking=block.get("thinking", ""),
                        signature=block.get("signature", ""),
                    )
                )
            elif block.get("type") == "redacted_thinking":
                thinking.append(RedactedThinkingBlock(data=block.get("data", "")))
        message = AssistantMessage(
            content=text or (None if tool_calls else ""),
            tool_calls=tool_calls,
        )
        reasoning = "".join(
            block.thinking for block in thinking if isinstance(block, ThinkingBlock)
        )
        if reasoning:
            message.reasoning_content = reasoning
        if thinking:
            message.thinking_blocks = thinking
        return ChatResult(
            message=message,
            finish_reason=to_finish_reason(self._stop_reason),
            usage=to_usage(self._usage),
        )


def create_anthropic_accumulator() -> AnthropicAccumulator:
    return AnthropicAccumulator()


class AnthropicModel:
    def __init__(self, config: AnthropicConfig) -> None:
        self.name = f"anthropic:{config.model}"
        self._config = config

    def chat(self, request: ChatRequest, options: ChatOptions | None = None) -> ChatResult:
        options = options or ChatOptions()
        config = self._config
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.api_key}",
            "x-api-key": config.api_key,
            "anthropic-version": "2023-06-01",
        }
        body = {**to_anthropic_request(request, config), "stream": True}
        if options.signal is not None and options.signal.is_set():
            raise DeadlineExceededError()
        timeout = options.timeout_ms / 1000 if options.timeout_ms is not None else 120
        with httpx.stream(
            "POST",
            f"{config.base_url.rstrip('/')}/v1/messages",
            headers=headers,
            json=body,
            timeout=timeout,
        ) as response:
            if response.is_error:
                response.read()
                raise to_model_error(response)
            accumulator = create_anthropic_accumulator()
            for event in parse_sse(response.iter_bytes()):
                if options.signal is not None and options.signal.is_set():
                    raise DeadlineExceededError()
                data = json.loads(event.data)
                if not data.get("type") and data.get("error"):
                    error = data["error"]
                    detail = error.get("message") if isinstance(error, dict) else error
                    raise ModelError(500, f"模型在输出过程中出错：{detail}")
                text, reasoning = accumulator.push(data)
                if reasoning and options.on_reasoning:
                    options.on_reasoning(reasoning)
                if text and options.on_text:
                    options.on_text(text)
            if not accumulator.stopped:
                raise NetworkError("流式响应没有正常结束：还没收到 message_stop，连接就关闭了")
            return accumulator.result()


def create_anthropic_model(config: AnthropicConfig | None = None) -> Model:
    return AnthropicModel(config or anthropic_config_from_env())
