import os
from typing import Literal

from .anthropic import create_anthropic_model
from .failover import FailoverModel, with_failover
from .openai import OpenAIConfig, create_openai_model, openai_config_from_env
from .retry import RetryOptions, with_retry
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


def create_alt_model() -> Model | None:
    """创建备用模型：配置了 ALT_MODEL 时使用 ALT_*（缺省回退主 OPENAI_* 配置）"""
    alt_model = os.environ.get("ALT_MODEL")
    if not alt_model:
        return None
    base_url = (
        os.environ.get("ALT_BASE_URL") or os.environ.get("OPENAI_BASE_URL", "")
    ).rstrip("/")
    api_key = os.environ.get("ALT_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    if not base_url or not api_key:
        raise RuntimeError(
            "配置了 ALT_MODEL 时还需要 ALT_BASE_URL、ALT_API_KEY，或 OPENAI_BASE_URL、OPENAI_API_KEY"
        )
    config = OpenAIConfig(base_url=base_url, api_key=api_key, model=alt_model)
    return create_openai_model(config)


def create_failover_model(
    primary: Model | None = None,
    *,
    alt: Model | None = None,
    retry_options: RetryOptions | None = None,
    on_failover=None,
) -> Model:
    candidates = [primary or create_model(provider_from_env())]
    alt_model = alt if alt is not None else create_alt_model()
    if alt_model is not None:
        candidates.append(alt_model)
    options = retry_options or RetryOptions(
        max_retries=1, max_retry_after_ms=5_000
    )
    retried = [with_retry(model, options) for model in candidates]
    if len(retried) == 1:
        return retried[0]
    return with_failover(retried, on_failover=on_failover)
