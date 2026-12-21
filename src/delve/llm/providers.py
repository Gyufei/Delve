import os
from typing import Literal

from .anthropic import create_anthropic_model
from .openai import create_openai_model
from ..core.types import Model

Provider = Literal["openai", "anthropic"]
PROVIDERS: list[Provider] = ["openai", "anthropic"]


def create_model(provider: Provider) -> Model:
    return create_anthropic_model() if provider == "anthropic" else create_openai_model()


def provider_from_env() -> Provider:
    value = os.environ.get("MODEL_PROVIDER") or "openai"
    if value not in PROVIDERS:
        raise RuntimeError(f"MODEL_PROVIDER 只能是 {' 或 '.join(PROVIDERS)}，现在是 {value}")
    return value  # type: ignore[return-value]
