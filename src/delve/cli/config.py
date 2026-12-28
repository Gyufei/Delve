import math
import os
from pathlib import Path

from ..core.usage import Price, parse_price
from ..llm.providers import Provider

DEFAULT_CONTEXT_WINDOW = 64_000


def price_of(provider: Provider) -> Price | None:
    return parse_price(
        os.environ.get("ANTHROPIC_PRICE" if provider == "anthropic" else "OPENAI_PRICE")
    )


def context_window_from_env() -> int:
    raw = os.environ.get("CONTEXT_WINDOW", "").strip()
    if not raw:
        return DEFAULT_CONTEXT_WINDOW
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise ValueError(f"CONTEXT_WINDOW 要是正整数，现在填的是：{raw}")
    return value


def workspace_dir_from_env() -> Path:
    return Path(os.environ.get("AGENT_WORKSPACE") or "workspace").resolve()


def mcp_config_from_env() -> str:
    return os.environ.get("MCP_CONFIG") or "mcp.json"


def docs_dir_from_env() -> Path | None:
    raw = os.environ.get("DOCS_DIR", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def skills_dir_from_env() -> Path | None:
    raw = os.environ.get("SKILLS_DIR", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def _flag_from_env(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def trace_from_env() -> bool:
    return _flag_from_env("DELVE_TRACE")


def trace_content_from_env() -> bool:
    return _flag_from_env("DELVE_TRACE_CONTENT")


def _positive_ms_from_env(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 要是正数（毫秒），现在填的是：{raw}")
    return value


def deep_time_budget_ms_from_env() -> float | None:
    return _positive_ms_from_env("DEEP_TIME_BUDGET_MS")


def deep_reserve_ms_from_env() -> float | None:
    return _positive_ms_from_env("DEEP_RESERVE_MS")


def deep_checkpoint_from_env() -> Path | None:
    raw = os.environ.get("DEEP_CHECKPOINT", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def idempotency_file_from_env() -> Path | None:
    raw = os.environ.get("IDEMPOTENCY_FILE", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()
