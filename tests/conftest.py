import os
from pathlib import Path

import pytest

from tests.helpers.mock_llm import MockLLM
from tests.helpers.web_fixture import WebFixture

ROOT = Path(__file__).resolve().parents[1]
EVAL_DOCS = ROOT / "evals" / "rag" / "docs"

ENV_KEYS = [
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_PRICE",
    "CHEAP_MODEL",
    "CHEAP_PRICE",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_PRICE",
    "ALT_BASE_URL",
    "ALT_API_KEY",
    "ALT_MODEL",
    "ALT_PRICE",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSIONS",
    "MODEL_PROVIDER",
    "SEARCH_PROVIDER",
    "TAVILY_API_KEY",
    "BOCHA_API_KEY",
    "BRAVE_API_KEY",
    "TAVILY_BASE_URL",
    "BOCHA_BASE_URL",
    "BRAVE_BASE_URL",
    "DOCS_DIR",
    "SKILLS_DIR",
    "CONTEXT_WINDOW",
    "AGENT_WORKSPACE",
    "MCP_CONFIG",
    "DELVE_TRACE",
    "DELVE_TRACE_CONTENT",
    "DEEP_TIME_BUDGET_MS",
    "DEEP_RESERVE_MS",
    "DEEP_CHECKPOINT",
    "IDEMPOTENCY_FILE",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    yield
    monkeypatch.undo()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


@pytest.fixture
def docs_dir() -> Path:
    return EVAL_DOCS


@pytest.fixture
def mock_llm(monkeypatch):
    with MockLLM() as llm:
        monkeypatch.setenv("OPENAI_BASE_URL", f"{llm.base_url}/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("OPENAI_MODEL", "mock-model")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", llm.base_url)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        monkeypatch.setenv("ANTHROPIC_MODEL", "mock-model")
        monkeypatch.setenv("EMBEDDING_BASE_URL", f"{llm.base_url}/v1")
        monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
        monkeypatch.setenv("EMBEDDING_MODEL", "mock-embedding")
        yield llm


@pytest.fixture
def web_fixture():
    fixture = WebFixture().start()
    yield fixture
    fixture.close()
