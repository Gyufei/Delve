import os
from typing import Any

import httpx
from pydantic import BaseModel

from .tools import ToolRegistry
from .types import AssistantMessage, Message, SystemMessage, ToolMessage, UserMessage, to_api_dict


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


def chat(
    messages: list[Message],
    tools: list[dict[str, Any]] | None = None,
    *,
    config: LLMConfig | None = None,
) -> AssistantMessage:
    config = config or LLMConfig.from_env()
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": [to_api_dict(message) for message in messages],
    }
    if tools:
        payload["tools"] = tools
    try:
        response = httpx.post(
            f"{config.base_url}/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.api_key}",
            },
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"模型调用失败：{exc.response.status_code} {exc.response.text}"
        ) from exc
    data = response.json()
    return AssistantMessage.model_validate(data["choices"][0]["message"])


class Agent:
    def __init__(
        self,
        system_prompt: str,
        tools: ToolRegistry | None = None,
        *,
        config: LLMConfig | None = None,
        max_steps: int = 10,
    ) -> None:
        self.system_prompt = system_prompt
        self.tools = tools or ToolRegistry()
        self.config = config
        self.max_steps = max_steps

    def run(self, question: str) -> str:
        messages: list[Message] = [
            SystemMessage(content=self.system_prompt),
            UserMessage(content=question),
        ]
        for _ in range(self.max_steps):
            reply = chat(messages, self.tools.schemas(), config=self.config)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or ""
            for call in reply.tool_calls:
                result = self.tools.call(call.function.name, call.function.arguments)
                messages.append(ToolMessage(tool_call_id=call.id, content=result))
        raise RuntimeError(f"走了 {self.max_steps} 步还没有给出最终回答")
