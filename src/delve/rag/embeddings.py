import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from ..llm.errors import to_model_error


@dataclass
class EmbeddingConfig:
    base_url: str
    api_key: str
    model: str
    batch_size: int = 16
    dimensions: int | None = None


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def embedding_config_from_env(
    env: Mapping[str, str] | None = None,
) -> EmbeddingConfig:
    source = os.environ if env is None else env
    base_url = source.get("EMBEDDING_BASE_URL") or source.get("OPENAI_BASE_URL") or ""
    api_key = source.get("EMBEDDING_API_KEY") or source.get("OPENAI_API_KEY") or ""
    model = source.get("EMBEDDING_MODEL") or ""
    if not base_url or not api_key or not model:
        raise RuntimeError(
            "缺少 embedding 的配置：至少要填 EMBEDDING_MODEL，"
            "地址和 Key 没填时沿用 OPENAI_BASE_URL、OPENAI_API_KEY"
        )
    raw_dimensions = (source.get("EMBEDDING_DIMENSIONS") or "").strip()
    dimensions: int | None = None
    if raw_dimensions:
        try:
            dimensions = int(raw_dimensions)
        except ValueError:
            dimensions = 0
        if dimensions <= 0:
            raise ValueError(
                f"EMBEDDING_DIMENSIONS 要是正整数，现在填的是：{raw_dimensions}"
            )
    return EmbeddingConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        dimensions=dimensions,
    )


class OpenAIEmbedder:
    def __init__(self, config: EmbeddingConfig) -> None:
        if config.batch_size <= 0:
            raise ValueError("embedding 的 batch_size 要是正整数")
        self.name = f"openai:{config.model}"
        self._config = config

    def _embed_batch(
        self, client: httpx.Client, inputs: list[str]
    ) -> list[list[float]]:
        config = self._config
        body: dict[str, Any] = {"model": config.model, "input": inputs}
        if config.dimensions is not None:
            body["dimensions"] = config.dimensions
        response = client.post(
            f"{config.base_url.rstrip('/')}/embeddings",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config.api_key}",
            },
            json=body,
        )
        if response.is_error:
            raise to_model_error(response)
        data = response.json()
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            items = []
        vectors: list[list[float] | None] = [None] * len(inputs)
        for item in items:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            embedding = item.get("embedding")
            if (
                isinstance(index, int)
                and 0 <= index < len(vectors)
                and isinstance(embedding, list)
            ):
                vectors[index] = embedding
        if any(vector is None for vector in vectors):
            raise RuntimeError(
                f"embedding 接口只返回了 {len(items)} 条，请求了 {len(inputs)} 条"
            )
        return [vector for vector in vectors if vector is not None]

    def embed(self, texts: list[str]) -> list[list[float]]:
        for index, text in enumerate(texts):
            if not text.strip():
                raise ValueError(
                    f"第 {index + 1} 条文字是空的，空文字不能做 embedding"
                )
        vectors: list[list[float]] = []
        if not texts:
            return vectors
        with httpx.Client(timeout=120) as client:
            for start in range(0, len(texts), self._config.batch_size):
                batch = texts[start : start + self._config.batch_size]
                vectors.extend(self._embed_batch(client, batch))
        return vectors


def create_openai_embedder(config: EmbeddingConfig) -> Embedder:
    return OpenAIEmbedder(config)
