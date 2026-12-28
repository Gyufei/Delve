import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from delve.core.parallel import map_limit
from delve.core.trace import (
    Span,
    SpanStatus,
    build_tree,
    clip_content,
    create_otlp_exporter,
    create_tracer,
    find_failures,
    format_trace,
    format_trace_summary,
    langfuse_exporter_from_env,
    parse_traceparent,
    redact,
    summarize_trace,
    to_nanos,
    to_otlp,
    trace_agent,
    traceparent_of,
)


class RecordingExporter:
    def __init__(self):
        self.batches: list[list[str]] = []

    def export(self, spans: list[Span]) -> None:
        self.batches.append([span.name for span in spans])


def test_nested_spans_propagate_parent_and_record_errors():
    tracer = create_tracer()
    with tracer.span("root", {"delve.test": 1}) as root:
        with tracer.span("child"):
            pass
        with pytest.raises(ValueError):
            with tracer.span(
                "bad", classifier=lambda error: "custom_kind"
            ):
                raise ValueError("boom")
    spans = {span.name: span for span in tracer.finished}
    root_span = spans["root"]
    child = spans["child"]
    bad = spans["bad"]
    assert child.trace_id == root_span.trace_id
    assert child.parent_span_id == root_span.span_id
    assert root_span.status.code == "unset"
    assert bad.status.code == "error"
    assert bad.status.message == "boom"
    assert bad.attributes["error.type"] == "custom_kind"
    assert bad.events[-1].name == "exception"
    assert bad.events[-1].attributes["exception.type"] == "ValueError"
    assert tracer.current() is None


def test_parent_none_starts_new_trace():
    tracer = create_tracer()
    with tracer.span("outer"):
        with tracer.span("standalone", parent=None) as inner:
            inner.mark_ok()
    spans = {span.name: span for span in tracer.finished}
    assert spans["standalone"].parent_span_id is None
    assert spans["standalone"].trace_id != spans["outer"].trace_id
    assert spans["standalone"].status.code == "ok"


def test_map_limit_propagates_current_span_to_workers():
    tracer = create_tracer()

    def work(item: int, index: int) -> tuple[str, str | None]:
        with tracer.span(f"child {item}") as child:
            return child.span.span_id, child.span.parent_span_id


    with tracer.span("root") as root:
        results = map_limit([1, 2, 3], 2, work)
    assert all(item.status == "fulfilled" for item in results)
    for item in results:
        span_id, parent_id = item.value  # type: ignore[union-attr]
        assert parent_id == root.span.span_id
        assert span_id != root.span.span_id
    assert {span.trace_id for span in tracer.finished} == {root.span.trace_id}


def test_exporter_flushes_by_batch_and_isolates_failures():
    recorder = RecordingExporter()
    tracer = create_tracer(exporter=recorder, batch_size=2)
    with tracer.span("a"):
        pass
    assert recorder.batches == []
    with tracer.span("b"):
        pass
    assert recorder.batches == [["a", "b"]]
    tracer.flush()
    assert recorder.batches == [["a", "b"]]

    errors: list[Exception] = []

    class BrokenExporter:
        def export(self, spans: list[Span]) -> None:
            raise RuntimeError("collector down")

    failing = create_tracer(
        exporter=BrokenExporter(),
        batch_size=1,
        on_export_error=errors.append,
    )
    with failing.span("x"):
        pass
    assert len(errors) == 1
    assert "collector down" in str(errors[0])
    assert len(failing.finished) == 1


def test_otlp_serialization_and_value_types():
    now = [1000.0]
    tracer = create_tracer(clock=lambda: now[0])

    with tracer.span(
        "root",
        {
            "int": 3,
            "float": 1.5,
            "bool": True,
            "text": "你好",
            "list": ["a", "b"],
        },
    ) as root:
        now[0] = 1100.0
        with tracer.span(
            "child", {"detail": "ok"}, kind="client"
        ) as child:
            child.mark_error("坏了", error_type="custom")
            now[0] = 1250.0
        now[0] = 1300.0
        root.mark_ok()
    spans = {span.name: span for span in tracer.finished}
    payload = to_otlp([spans["root"], spans["child"]])
    resource = payload["resourceSpans"][0]
    assert resource["resource"]["attributes"][0]["value"]["stringValue"] == "delve"
    scope = resource["scopeSpans"][0]
    assert scope["scope"]["name"] == "delve"
    raw = {item["name"]: item for item in scope["spans"]}
    root_raw = raw["root"]
    child_raw = raw["child"]
    assert "parentSpanId" not in root_raw
    assert child_raw["parentSpanId"] == spans["root"].span_id
    assert child_raw["traceId"] == spans["root"].trace_id
    assert child_raw["kind"] == 3
    assert root_raw["kind"] == 1
    assert root_raw["startTimeUnixNano"] == "1000000000"
    assert root_raw["endTimeUnixNano"] == "1300000000"
    assert child_raw["startTimeUnixNano"] == "1100000000"
    assert child_raw["endTimeUnixNano"] == "1250000000"
    attrs = {item["key"]: item["value"] for item in root_raw["attributes"]}
    assert attrs["int"] == {"intValue": "3"}
    assert attrs["float"] == {"doubleValue": 1.5}
    assert attrs["bool"] == {"boolValue": True}
    assert attrs["text"] == {"stringValue": "你好"}
    assert attrs["list"] == {
        "arrayValue": {
            "values": [
                {"stringValue": "a"},
                {"stringValue": "b"},
            ]
        }
    }
    assert root_raw["status"] == {"code": 1}
    assert child_raw["status"] == {
        "code": 2,
        "message": "坏了",
    }
    child_attrs = {item["key"]: item["value"] for item in child_raw["attributes"]}
    assert child_attrs["error.type"] == {"stringValue": "custom"}
    assert child_raw["events"][0]["name"] == "exception"
    assert child_raw["events"][0]["timeUnixNano"] == "1100000000"
    assert to_nanos(1.2345) == "1234500"


def test_otlp_exporter_posts_json_to_local_collector():
    received: list[tuple[str, dict[str, str], dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("content-length", "0"))
            body = self.rfile.read(length)
            received.append(
                (self.path, dict(self.headers), json.loads(body))
            )
            if self.path.endswith("/fail"):
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"server error")
                return
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        tracer = create_tracer()
        with tracer.span("one") as active:
            active.mark_ok()
        spans = tracer.finished
        exporter = create_otlp_exporter(
            f"http://{host}:{port}/v1/traces",
            headers={"X-Test": "1"},
        )
        exporter.export(spans)
        assert len(received) == 1
        path, headers, payload = received[0]
        assert path == "/v1/traces"
        lower = {key.lower(): value for key, value in headers.items()}
        assert lower["x-test"] == "1"
        assert lower["content-type"].startswith("application/json")
        exported = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert exported[0]["name"] == "one"
        assert exported[0]["status"]["code"] == 1

        failing = create_otlp_exporter(
            f"http://{host}:{port}/fail"
        )
        with pytest.raises(RuntimeError, match="HTTP 500"):
            failing.export(spans)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_langfuse_exporter_uses_basic_auth_and_default_base():
    exporter = langfuse_exporter_from_env(
        {
            "LANGFUSE_BASE_URL": "https://lf.example/",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
        }
    )
    assert exporter is not None
    assert exporter.endpoint == "https://lf.example/api/public/otel/v1/traces"
    token = base64.b64encode(b"pk-lf-test:sk-lf-test").decode()
    assert exporter.headers == {"Authorization": f"Basic {token}"}
    assert langfuse_exporter_from_env({}) is None

    default = langfuse_exporter_from_env(
        {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}
    )
    assert default is not None
    assert default.endpoint == (
        "http://localhost:3000/api/public/otel/v1/traces"
    )


def test_traceparent_round_trip_and_validation():
    span = Span(
        trace_id="a" * 32,
        span_id="b" * 16,
        name="x",
        kind="internal",
        start_time=0,
    )
    header = traceparent_of(span)
    assert header == f"00-{'a' * 32}-{'b' * 16}-01"
    assert parse_traceparent(header) == ("a" * 32, "b" * 16)
    assert parse_traceparent("00-" + "0" * 32 + "-" + "b" * 16 + "-01") is None
    assert parse_traceparent("00-" + "a" * 32 + "-" + "0" * 16 + "-01") is None
    assert parse_traceparent("bad") is None
    assert parse_traceparent(None) is None


def test_redaction_and_content_clipping():
    text = redact(
        "密钥 sk-abcdef1234567890，邮箱 me@example.com，"
        "手机 13800138000，Bearer abcdefgh12345678"
    )
    assert "sk-abcdef" not in text
    assert "me@example.com" not in text
    assert "13800138000" not in text
    assert "abcdefgh12345678" not in text
    assert "[密钥]" in text
    assert "[邮箱]" in text
    assert "[手机号]" in text
    clipped = clip_content(
        [{"content": "sk-abcdef1234567890 " + "x" * 200}],
        max_chars=60,
    )
    assert clipped.endswith("…（截断）")
    assert "sk-abcdef" not in clipped
    small = clip_content({"role": "user", "content": "me@example.com"})
    assert "[邮箱]" in small


def test_tree_format_failures_and_summary():
    trace_id = "1" * 32
    root = Span(
        trace_id=trace_id,
        span_id="r" * 16,
        name="invoke_agent agent",
        kind="internal",
        start_time=0,
        end_time=1000,
        attributes={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.usage.input_tokens": 999,
        },
        status=SpanStatus("ok"),
    )
    chat = Span(
        trace_id=trace_id,
        span_id="c" * 16,
        name="chat mock-model",
        kind="client",
        start_time=100,
        end_time=300,
        parent_span_id=root.span_id,
        attributes={
            "gen_ai.operation.name": "chat",
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 2,
            "delve.usage.cached_tokens": 1,
            "delve.usage.reasoning_tokens": 1,
        },
        status=SpanStatus("ok"),
    )
    tool = Span(
        trace_id=trace_id,
        span_id="t" * 16,
        name="execute_tool search",
        kind="internal",
        start_time=350,
        end_time=650,
        parent_span_id=root.span_id,
        attributes={"gen_ai.operation.name": "execute_tool"},
        status=SpanStatus("ok"),
    )
    bad = Span(
        trace_id=trace_id,
        span_id="e" * 16,
        name="chat bad",
        kind="client",
        start_time=700,
        end_time=900,
        parent_span_id=root.span_id,
        attributes={
            "gen_ai.operation.name": "chat",
            "gen_ai.usage.input_tokens": 5,
            "error.type": "rate_limit",
        },
        status=SpanStatus("error", "rate_limit"),
    )
    spans = [bad, tool, chat, root]
    roots = build_tree(spans)
    assert [item.span.name for item in roots] == ["invoke_agent agent"]
    assert [item.span.name for item in roots[0].children] == [
        "chat mock-model",
        "execute_tool search",
        "chat bad",
    ]
    text = format_trace(spans)
    lines = text.splitlines()
    assert lines[0].startswith("invoke_agent agent  1.00 秒")
    assert any(
        line.startswith("  └ chat mock-model  0.20 秒")
        and "输入 10 / 输出 2 tokens" in line
        for line in lines
    )
    assert any("✗ rate_limit：rate_limit" in line for line in lines)
    failures = find_failures(spans)
    assert [failure.path for failure in failures] == [
        ["invoke_agent agent", "chat bad"]
    ]
    summary = summarize_trace(spans)
    assert summary.model_calls == 2
    assert summary.tool_calls == 1
    assert summary.input_tokens == 15
    assert summary.output_tokens == 2
    assert summary.cached_tokens == 1
    assert summary.reasoning_tokens == 1
    assert summary.errors == 1
    assert summary.slowest is not None
    assert summary.slowest.name == "execute_tool search"
    assert summary.slowest.ms == 300
    line = format_trace_summary(spans)
    assert "模型调用 2 次" in line
    assert "工具调用 1 次" in line
    assert "输入 15 / 输出 2 tokens" in line
    assert "缓存命中 1" in line
    assert "思考 1" in line
    assert "错误 1 个" in line
    assert "最慢 execute_tool search 0.30 秒" in line


def test_trace_agent_wraps_function_and_supports_missing_tracer():
    tracer = create_tracer()
    result = trace_agent(
        tracer, "demo", lambda: 42, {"delve.extra": "yes"}
    )
    assert result == 42
    span = tracer.finished[0]
    assert span.name == "invoke_agent demo"
    assert span.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert span.attributes["gen_ai.agent.name"] == "demo"
    assert span.attributes["delve.extra"] == "yes"
    assert trace_agent(None, "demo", lambda: 7) == 7
