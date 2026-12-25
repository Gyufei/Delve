import hashlib
import json
import math
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


_ASCII_TOKEN = re.compile(r"[a-zA-Z0-9_.-]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _features(text: str) -> list[str]:
    lowered = text.lower()
    features: list[str] = []
    ascii_tokens = _ASCII_TOKEN.findall(lowered)
    for token in ascii_tokens:
        features.append(f"a:{token}")
        if "." in token:
            features.extend(f"p:{part}" for part in token.split(".") if part)
        if "_" in token:
            features.extend(f"u:{part}" for part in token.split("_") if part)
    cjk_chars = _CJK.findall(lowered)
    features.extend(f"c:{char}" for char in cjk_chars)
    features.extend(f"b:{cjk_chars[i]}{cjk_chars[i + 1]}" for i in range(len(cjk_chars) - 1))
    return features


def mock_embedding(text: str, dims: int = 256) -> list[float]:
    vector = [0.0] * dims
    for feature in _features(text):
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % dims
        sign = 1.0 if (value >> 63) & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(item * item for item in vector))
    if norm == 0:
        return vector
    return [item / norm for item in vector]


def _chunks(text: str, size: int = 3) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


class _State:
    def __init__(self) -> None:
        self.scripts: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.anthropic_requests: list[dict[str, Any]] = []
        self.embedding_requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def pop_script(self, request_text: str = "") -> dict[str, Any]:
        with self.lock:
            for index, script in enumerate(self.scripts):
                match = script.get("match")
                if match is not None and match in request_text:
                    return self.scripts.pop(index)
            for index, script in enumerate(self.scripts):
                if script.get("match") is None:
                    return self.scripts.pop(index)
        return {"content": "ok"}


def _request_text(body: dict[str, Any]) -> str:
    parts: list[str] = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("content")
                    if isinstance(text, str):
                        parts.append(text)
    return "\n".join(parts)


class MockLLM:
    def __init__(self) -> None:
        self.state = _State()
        state = self.state
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError:
                    body = {}
                path = self.path.split("?")[0]
                if path.endswith("/chat/completions"):
                    state.requests.append(body)
                    self._handle_chat(body)
                elif path.endswith("/v1/messages"):
                    state.anthropic_requests.append(body)
                    self._handle_anthropic(body)
                elif path.endswith("/embeddings"):
                    state.embedding_requests.append(body)
                    self._handle_embeddings(body)
                else:
                    self._json(404, {"error": {"message": f"unknown path {path}"}})

            def _close_abruptly(self) -> None:
                self.close_connection = True
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                self.connection.close()

            def _json(self, status: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for key, value in (headers or {}).items():
                    self.send_header(key, str(value))
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def _fail_response(self, script: dict[str, Any], anthropic: bool) -> None:
                if script.get("disconnect"):
                    self._close_abruptly()
                    return
                if script.get("delay_ms"):
                    time.sleep(script["delay_ms"] / 1000)
                status = script.get("status", 500)
                headers = dict(script.get("headers") or {})
                if "body" in script:
                    raw = str(script["body"]).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", headers.pop("Content-Type", "text/html"))
                    self.send_header("Content-Length", str(len(raw)))
                    for key, value in headers.items():
                        self.send_header(key, str(value))
                    self.end_headers()
                    self.wfile.write(raw)
                    self.wfile.flush()
                    return
                error = {
                    "message": script.get("message", "mock error"),
                    "code": script.get("code"),
                    "type": script.get("type") or ("api_error" if anthropic else "server_error"),
                }
                if anthropic:
                    self._json(status, {"type": "error", "error": error}, headers)
                else:
                    self._json(status, {"error": error}, headers)

            def _sse_headers(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

            def _write_sse(self, data: str, event: str | None = None) -> None:
                payload = ""
                if event:
                    payload += f"event: {event}\n"
                payload += f"data: {data}\n\n"
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()

            def _handle_chat(self, body: dict[str, Any]) -> None:
                script = state.pop_script(_request_text(body))
                if script.get("fail") or script.get("status") or script.get("status") == 0:
                    self._fail_response(script, anthropic=False)
                    return
                if script.get("delay_ms"):
                    time.sleep(script["delay_ms"] / 1000)
                content = script.get("content") or ""
                reasoning = script.get("reasoning") or script.get("reasoning_content") or ""
                tool_calls = script.get("tool_calls") or script.get("toolCalls") or []
                finish_reason = script.get("finish_reason") or script.get("finishReason")
                if finish_reason is None:
                    finish_reason = "tool_calls" if tool_calls else "stop"
                usage = script.get("usage") or {"prompt_tokens": 10, "completion_tokens": 4}
                disconnect_after = script.get("disconnect_after") or script.get("disconnectAfter")
                chunk_delay = (script.get("chunk_delay_ms") or 0) / 1000

                self._sse_headers()
                sent_chars = 0

                def send(payload: dict[str, Any]) -> bool:
                    if chunk_delay:
                        time.sleep(chunk_delay)
                    self._write_sse(json.dumps(payload, ensure_ascii=False))
                    return True

                send({"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
                for piece in _chunks(reasoning):
                    sent_chars += len(piece)
                    if disconnect_after is not None and sent_chars > disconnect_after:
                        self._close_abruptly()
                        return
                    send({"choices": [{"index": 0, "delta": {"reasoning_content": piece}, "finish_reason": None}]})
                for piece in _chunks(content):
                    sent_chars += len(piece)
                    if disconnect_after is not None and sent_chars > disconnect_after:
                        self._close_abruptly()
                        return
                    send({"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
                for index, call in enumerate(tool_calls):
                    call_id = call.get("id") or f"call_{index + 1}"
                    name = call["name"]
                    arguments = call.get("arguments", {})
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                    send(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": index,
                                                "id": call_id,
                                                "type": "function",
                                                "function": {"name": name, "arguments": ""},
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                    for piece in _chunks(arguments, size=8):
                        send(
                            {
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {"index": index, "function": {"arguments": piece}}
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ]
                            }
                        )
                send({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
                send({"choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _handle_anthropic(self, body: dict[str, Any]) -> None:
                script = state.pop_script(_request_text(body))
                if script.get("fail") or script.get("status"):
                    self._fail_response(script, anthropic=True)
                    return
                if script.get("delay_ms"):
                    time.sleep(script["delay_ms"] / 1000)
                content = script.get("content") or ""
                reasoning = script.get("reasoning") or script.get("reasoning_content") or ""
                tool_calls = script.get("tool_calls") or script.get("toolCalls") or []
                finish_reason = script.get("finish_reason") or script.get("finishReason")
                stop_reason = {
                    None: "tool_use" if tool_calls else "end_turn",
                    "stop": "end_turn",
                    "tool_calls": "tool_use",
                    "length": "max_tokens",
                    "content_filter": "refusal",
                }.get(finish_reason, finish_reason)
                usage = script.get("usage") or {"prompt_tokens": 10, "completion_tokens": 4}
                if "input_tokens" in usage:
                    anthropic_usage = dict(usage)
                else:
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    anthropic_usage = {
                        "input_tokens": (usage.get("prompt_tokens") or 0) - cached,
                        "cache_read_input_tokens": cached,
                        "output_tokens": usage.get("completion_tokens") or 0,
                    }
                    details = usage.get("completion_tokens_details") or {}
                    if details.get("reasoning_tokens"):
                        anthropic_usage["output_tokens_details"] = {
                            "thinking_tokens": details["reasoning_tokens"]
                        }
                disconnect_after = script.get("disconnect_after") or script.get("disconnectAfter")
                chunk_delay = (script.get("chunk_delay_ms") or 0) / 1000
                self._sse_headers()
                sent_chars = 0

                def send(event: str, payload: dict[str, Any]) -> None:
                    if chunk_delay:
                        time.sleep(chunk_delay)
                    self._write_sse(json.dumps(payload, ensure_ascii=False), event)

                input_usage = {key: value for key, value in anthropic_usage.items() if key != "output_tokens"}
                send(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_mock",
                            "type": "message",
                            "role": "assistant",
                            "model": body.get("model", "mock-model"),
                            "content": [],
                            "stop_reason": None,
                            "usage": {**input_usage, "output_tokens": 0},
                        },
                    },
                )
                block_index = 0
                if reasoning:
                    send(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                        },
                    )
                    for piece in _chunks(reasoning):
                        sent_chars += len(piece)
                        if disconnect_after is not None and sent_chars > disconnect_after:
                            self._close_abruptly()
                            return
                        send(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {"type": "thinking_delta", "thinking": piece},
                            },
                        )
                    send(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {
                                "type": "signature_delta",
                                "signature": "mock-signature-1",
                            },
                        },
                    )
                    send("content_block_stop", {"type": "content_block_stop", "index": block_index})
                    block_index += 1
                if content:
                    send(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                    for piece in _chunks(content):
                        sent_chars += len(piece)
                        if disconnect_after is not None and sent_chars > disconnect_after:
                            self._close_abruptly()
                            return
                        send(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {"type": "text_delta", "text": piece},
                            },
                        )
                    send("content_block_stop", {"type": "content_block_stop", "index": block_index})
                    block_index += 1
                for tool_index, call in enumerate(tool_calls):
                    arguments = call.get("arguments", {})
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                    send(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {
                                "type": "tool_use",
                                "id": call.get("id") or f"toolu_{tool_index + 1}",
                                "name": call["name"],
                                "input": {},
                            },
                        },
                    )
                    for piece in _chunks(arguments, size=8):
                        send(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {"type": "input_json_delta", "partial_json": piece},
                            },
                        )
                    send("content_block_stop", {"type": "content_block_stop", "index": block_index})
                    block_index += 1
                send(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason},
                        "usage": {"output_tokens": anthropic_usage.get("output_tokens", 0)},
                    },
                )
                send("message_stop", {"type": "message_stop"})

            def _handle_embeddings(self, body: dict[str, Any]) -> None:
                inputs = body.get("input")
                if isinstance(inputs, str):
                    inputs = [inputs]
                if not isinstance(inputs, list):
                    self._json(400, {"error": {"message": "input 要是字符串数组"}})
                    return
                if len(inputs) > 32:
                    self._json(400, {"error": {"message": "一次最多 32 条，请分批"}})
                    return
                dims = body.get("dimensions") or 256
                data = []
                for index, text in enumerate(inputs):
                    if not isinstance(text, str) or not text:
                        self._json(400, {"error": {"message": "空文字不能做 embedding"}})
                        return
                    data.append({"index": index, "embedding": mock_embedding(text, int(dims))})
                self._json(200, {"data": data, "model": body.get("model", "mock-embedding")})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # shutdown() 要等一次轮询结束，默认 0.5s 会让每个用例的 teardown 白等半秒
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.005},
            daemon=True,
        )
        self.thread.start()

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self.state.requests

    @property
    def anthropic_requests(self) -> list[dict[str, Any]]:
        return self.state.anthropic_requests

    @property
    def embedding_requests(self) -> list[dict[str, Any]]:
        return self.state.embedding_requests

    def reply(self, script: dict[str, Any] | None = None, **kwargs: Any) -> "MockLLM":
        self.state.scripts.append({**(script or {}), **kwargs})
        return self

    def fail(self, script: dict[str, Any] | None = None, **kwargs: Any) -> "MockLLM":
        self.state.scripts.append({"fail": True, **(script or {}), **kwargs})
        return self

    def reset(self) -> None:
        self.state.scripts.clear()
        self.state.requests.clear()
        self.state.anthropic_requests.clear()
        self.state.embedding_requests.clear()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def __enter__(self) -> "MockLLM":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
