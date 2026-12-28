import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from delve.integrations.search import (
    SearchProvider,
    create_tavily_search,
)
from delve.rag.embeddings import (
    Embedder,
    create_openai_embedder,
    embedding_config_from_env,
)
from delve.rag.hybrid import create_retriever
from delve.rag.indexer import index_directory
from delve.rag.vector_store import create_vector_store

from .fake_web import API_KEY, WebFixture
from .run import DocsSetup, ResearchSetup

DOCS_ROOT = (
    Path(__file__).resolve().parent.parent / "rag" / "docs"
)
DATASET_FILE = (
    Path(__file__).resolve().parent / "data" / "research.jsonl"
)


@dataclass
class EvalEnv:
    web: WebFixture
    _search: SearchProvider
    _docs: DocsSetup
    _dirs: list[Path] = field(default_factory=list)

    def make_setup(self) -> ResearchSetup:
        workspace = Path(
            tempfile.mkdtemp(prefix="delve-eval-")
        )
        self._dirs.append(workspace)
        return ResearchSetup(
            workspace=workspace,
            search=self._search,
            docs=self._docs,
            fetch_options={"allow_private": True},
            memory=None,
        )

    def close(self) -> None:
        self.web.close()
        for directory in self._dirs:
            shutil.rmtree(directory, ignore_errors=True)
        self._dirs.clear()

    def __enter__(self) -> "EvalEnv":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def start_eval_env(
    *,
    embedder: Embedder | None = None,
    docs_root: str | Path = DOCS_ROOT,
) -> EvalEnv:
    selected = embedder or create_openai_embedder(
        embedding_config_from_env()
    )
    web = WebFixture(topics=True).start()
    try:
        store = create_vector_store(selected.name)
        index_directory(docs_root, store, selected)
        docs = DocsSetup(
            root=Path(docs_root),
            retriever=create_retriever(store, selected),
        )
        search = create_tavily_search(
            API_KEY, base_url=f"{web.base}/tavily"
        )
    except Exception:
        web.close()
        raise
    return EvalEnv(
        web=web,
        _search=search,
        _docs=docs,
    )
