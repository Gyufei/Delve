import os
from typing import Literal

from .anthropic import create_anthropic_model
from .openai import create_openai_model, openai_config_from_env
from ..core.types import Model

Provider = Literal["openai", "anthropic"]
PROVIDERS: list[Provider] = ["openai", "anthropic"]


def create_model(provider: Provider) -> Model:
    return create_anthropic_model() if provider == "anthropic" else create_openai_model()


def create_cheap_model() -> Model:
    """创建便宜的模型：沿用 OPENAI_* 的地址和 Key，模型名取 CHEAP_MODEL，未配置时用 OPENAI_MODEL"""
    config = openai_config_from_env()
    model = os.environ.get("CHEAP_MODEL") or config.model
    return create_openai_model(config.model_copy(update={"model": model}))


def provider_from_env() -> Provider:
    value = os.environ.get("MODEL_PROVIDER") or "openai"
    if value not in PROVIDERS:
        raise RuntimeError(f"MODEL_PROVIDER 只能是 {' 或 '.join(PROVIDERS)}，现在是 {value}")
    return value  # type: ignore[return-value]
