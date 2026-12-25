from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from delve.llm.errors import ModelError
from delve.rag.embeddings import EmbeddingConfig, create_openai_embedder, embedding_config_from_env
from tests.helpers.mock_llm import mock_embedding


def test_embedding_config_from_env_falls_back_to_openai(monkeypatch):
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    config = embedding_config_from_env(
        {"OPENAI_BASE_URL": "u", "OPENAI_API_KEY": "k", "EMBEDDING_MODEL": "m"}
    )
    assert (config.base_url, config.api_key, config.model) == ("u", "k", "m")
    with pytest.raises(RuntimeError, match="EMBEDDING_MODEL"):
        embedding_config_from_env({"OPENAI_BASE_URL": "u", "OPENAI_API_KEY": "k"})


def test_embed_batches_and_keeps_order(mock_llm):
    mock_llm.reset()
    embedder = create_openai_embedder(replace(embedding_config_from_env(), batch_size=16))
    texts = [f"第 {index} 段文字" for index in range(40)]
    vectors = embedder.embed(texts)
    assert [len(request["input"]) for request in mock_llm.embedding_requests] == [16, 16, 8]
    assert len(vectors) == 40
    assert vectors[39] == mock_embedding("第 39 段文字")


@pytest.fixture
def reversed_embedding_server():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            data = [
                {"index": index, "embedding": mock_embedding(text, 8)}
                for index, text in enumerate(body["input"])
            ]
            data.reverse()
            payload = json.dumps({"data": data}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    # shutdown() 要等一次轮询结束，默认 0.5s 会让每个用例的 teardown 白等半秒
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.005},
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_embed_restores_order_by_index(reversed_embedding_server):
    embedder = create_openai_embedder(
        EmbeddingConfig(base_url=reversed_embedding_server, api_key="k", model="m")
    )
    assert embedder.embed(["甲", "乙", "丙"]) == [
        mock_embedding("甲", 8),
        mock_embedding("乙", 8),
        mock_embedding("丙", 8),
    ]


def test_embed_empty_text_fails_before_request(mock_llm):
    mock_llm.reset()
    embedder = create_openai_embedder(embedding_config_from_env())
    with pytest.raises(ValueError, match="第 2 条"):
        embedder.embed(["有内容", "  "])
    assert mock_llm.embedding_requests == []


def test_embed_api_error_raises_model_error(mock_llm):
    mock_llm.reset()
    embedder = create_openai_embedder(replace(embedding_config_from_env(), batch_size=64))
    with pytest.raises(ModelError, match="分批"):
        embedder.embed([f"段落 {index}" for index in range(40)])
