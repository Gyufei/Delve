from __future__ import annotations

import base64
import contextvars
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

AttributeValue = str | int | float | bool | list[str]
Attributes = dict[str, AttributeValue]
SpanKind = Literal["internal", "client"]
StatusCode = Literal["unset", "ok", "error"]

_UNSET = object()
REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?<![A-Za-z0-9_])(?:sk|pk|ak|tvly)-[A-Za-z0-9_-]{8,}"),
        "[密钥]",
    ),
    (
        re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
        "Bearer [密钥]",
    ),
    (
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "[邮箱]",
    ),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号]"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[身份证号]"),
]


def redact(text: str) -> str:
    for pattern, replacement in REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def _jsonable(value: Any) -> Any:
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    dump = getattr(value, "model_dump", None)
    if dump is not None:
        return dump(exclude_none=True)
    return value


def clip_content(value: Any, max_chars: int = 4000) -> str:
    text = redact(
        json.dumps(
            _jsonable(value),
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
    )
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}…（截断）"


def error_type(error: BaseException) -> str:
    name = getattr(error, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(error).__name__


def _default_export_error(error: Exception) -> None:
    print(f"导出 trace 失败：{error}", file=sys.stderr)


@dataclass
class SpanEvent:
    name: str
    time: float
    attributes: Attributes = field(default_factory=dict)


@dataclass
class SpanStatus:
    code: StatusCode = "unset"
    message: str | None = None


@dataclass
class Span:
    trace_id: str
    span_id: str
    name: str
    kind: SpanKind
    start_time: float
    attributes: Attributes = field(default_factory=dict)
    status: SpanStatus = field(default_factory=SpanStatus)
    events: list[SpanEvent] = field(default_factory=list)
    parent_span_id: str | None = None
    end_time: float | None = None


class SpanExporter(Protocol):
    def export(self, spans: list[Span]) -> None: ...


class ActiveSpan:
    def __init__(
        self,
        span: Span,
        clock: Callable[[], float],
        on_end: Callable[[Span], None],
    ) -> None:
        self.span = span
        self._clock = clock
        self._on_end = on_end
        self._ended = False
        self._lock = threading.Lock()

    def set_attributes(self, attributes: Mapping[str, AttributeValue]) -> None:
        with self._lock:
            self.span.attributes.update(attributes)

    def add_event(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None = None,
    ) -> None:
        with self._lock:
            self.span.events.append(
                SpanEvent(
                    name=name,
                    time=self._clock(),
                    attributes=dict(attributes or {}),
                )
            )

    def mark_error(
        self,
        message: str,
        *,
        error_type: str | None = None,
        event: str | None = "exception",
        event_attributes: Mapping[str, AttributeValue] | None = None,
    ) -> None:
        with self._lock:
            self.span.status = SpanStatus(code="error", message=message)
            if error_type:
                self.span.attributes["error.type"] = error_type
            if event:
                attrs = dict(event_attributes or {})
                if error_type and "exception.type" not in attrs:
                    attrs["exception.type"] = error_type
                self.span.events.append(
                    SpanEvent(
                        name=event,
                        time=self._clock(),
                        attributes=attrs,
                    )
                )

    def record_error(
        self,
        error: BaseException,
        *,
        error_type: str | None = None,
    ) -> None:
        message = str(error)
        kind = error_type or globals()["error_type"](error)
        self.mark_error(
            message,
            error_type=kind,
            event="exception",
            event_attributes={
                "exception.message": message,
                "exception.type": type(error).__name__,
            },
        )

    def mark_ok(self) -> None:
        with self._lock:
            self.span.status = SpanStatus(code="ok")

    def end(self) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
            self.span.end_time = self._clock()
        self._on_end(self.span)


class Tracer:
    def __init__(
        self,
        *,
        exporter: SpanExporter | None = None,
        batch_size: int = 50,
        clock: Callable[[], float] | None = None,
        random_hex: Callable[[int], str] | None = None,
        on_export_error: Callable[[Exception], None] | None = None,
        service_name: str = "delve",
    ) -> None:
        self.exporter = exporter
        self.batch_size = batch_size
        self.clock = clock or (lambda: time.time() * 1000)
        self._random_hex = random_hex or (lambda size: os.urandom(size).hex())
        self.on_export_error = on_export_error or _default_export_error
        self.service_name = service_name
        self._current: contextvars.ContextVar[ActiveSpan | None] = (
            contextvars.ContextVar(f"delve_span_{id(self)}", default=None)
        )
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._finished: list[Span] = []
        self._buffer: list[Span] = []

    def start_span(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None = None,
        *,
        kind: SpanKind = "internal",
        parent: Span | None | object = _UNSET,
    ) -> ActiveSpan:
        current = self._current.get()
        if parent is _UNSET:
            parent_span = current.span if current is not None else None
        else:
            parent_span = parent if isinstance(parent, Span) else None
        trace_id = (
            parent_span.trace_id
            if parent_span is not None
            else self._random_hex(16)
        )
        span = Span(
            trace_id=trace_id,
            span_id=self._random_hex(8),
            parent_span_id=(
                parent_span.span_id if parent_span is not None else None
            ),
            name=name,
            kind=kind,
            start_time=self.clock(),
            attributes=dict(attributes or {}),
        )
        return ActiveSpan(span, self.clock, self._record_finished)

    def _record_finished(self, span: Span) -> None:
        with self._lock:
            self._finished.append(span)
            self._buffer.append(span)
            should_flush = len(self._buffer) >= self.batch_size
        if should_flush:
            self.flush()

    @contextmanager
    def span(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None = None,
        *,
        kind: SpanKind = "internal",
        parent: Span | None | object = _UNSET,
        classifier: Callable[[BaseException], str] | None = None,
    ) -> Iterator[ActiveSpan]:
        active = self.start_span(name, attributes, kind=kind, parent=parent)
        token = self._current.set(active)
        try:
            yield active
        except BaseException as error:
            classify = classifier or error_type
            active.record_error(error, error_type=classify(error))
            raise
        finally:
            self._current.reset(token)
            active.end()

    def with_span(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None,
        fn: Callable[[ActiveSpan], Any],
        *,
        kind: SpanKind = "internal",
        parent: Span | None | object = _UNSET,
        classifier: Callable[[BaseException], str] | None = None,
    ) -> Any:
        with self.span(
            name,
            attributes,
            kind=kind,
            parent=parent,
            classifier=classifier,
        ) as active:
            return fn(active)

    def current_active(self) -> ActiveSpan | None:
        return self._current.get()

    def current(self) -> Span | None:
        active = self._current.get()
        return active.span if active is not None else None

    def add_event(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None = None,
    ) -> None:
        active = self._current.get()
        if active is not None:
            active.add_event(name, attributes)

    def set_attributes(self, attributes: Mapping[str, AttributeValue]) -> None:
        active = self._current.get()
        if active is not None:
            active.set_attributes(attributes)

    @property
    def finished(self) -> list[Span]:
        with self._lock:
            return list(self._finished)

    def flush(self) -> None:
        if self.exporter is None:
            return
        with self._flush_lock:
            with self._lock:
                if not self._buffer:
                    return
                batch = self._buffer
                self._buffer = []
            try:
                self.exporter.export(batch)
            except Exception as error:
                self.on_export_error(error)


def create_tracer(
    *,
    exporter: SpanExporter | None = None,
    batch_size: int = 50,
    clock: Callable[[], float] | None = None,
    random_hex: Callable[[int], str] | None = None,
    on_export_error: Callable[[Exception], None] | None = None,
    service_name: str = "delve",
) -> Tracer:
    return Tracer(
        exporter=exporter,
        batch_size=batch_size,
        clock=clock,
        random_hex=random_hex,
        on_export_error=on_export_error,
        service_name=service_name,
    )


def trace_agent[T](
    tracer: Tracer | None,
    name: str,
    fn: Callable[[], T],
    attributes: Mapping[str, AttributeValue] | None = None,
) -> T:
    if tracer is None:
        return fn()
    attrs: Attributes = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": name,
    }
    if attributes:
        attrs.update(attributes)
    with tracer.span(f"invoke_agent {name}", attrs):
        return fn()


def to_otlp_value(value: AttributeValue) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, list | tuple):
        return {
            "arrayValue": {
                "values": [to_otlp_value(item) for item in value]
            }
        }
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def to_otlp_attributes(
    attributes: Mapping[str, AttributeValue],
) -> list[dict[str, Any]]:
    return [
        {"key": key, "value": to_otlp_value(value)}
        for key, value in attributes.items()
    ]


def to_nanos(ms: float) -> str:
    return str(int(round(ms * 1_000_000)))


SPAN_KINDS = {"internal": 1, "client": 3}
STATUS_CODES = {"unset": 0, "ok": 1, "error": 2}


def to_otlp(
    spans: Sequence[Span],
    service_name: str = "delve",
    scope_name: str = "delve",
) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": to_otlp_attributes(
                        {"service.name": service_name}
                    )
                },
                "scopeSpans": [
                    {
                        "scope": {"name": scope_name},
                        "spans": [
                            {
                                "traceId": span.trace_id,
                                "spanId": span.span_id,
                                **(
                                    {"parentSpanId": span.parent_span_id}
                                    if span.parent_span_id
                                    else {}
                                ),
                                "name": span.name,
                                "kind": SPAN_KINDS[span.kind],
                                "startTimeUnixNano": to_nanos(span.start_time),
                                "endTimeUnixNano": to_nanos(
                                    span.end_time
                                    if span.end_time is not None
                                    else span.start_time
                                ),
                                "attributes": to_otlp_attributes(
                                    span.attributes
                                ),
                                "status": {
                                    "code": STATUS_CODES[span.status.code],
                                    **(
                                        {"message": span.status.message}
                                        if span.status.message
                                        else {}
                                    ),
                                },
                                "events": [
                                    {
                                        "name": event.name,
                                        "timeUnixNano": to_nanos(event.time),
                                        "attributes": to_otlp_attributes(
                                            event.attributes
                                        ),
                                    }
                                    for event in span.events
                                ],
                            }
                            for span in spans
                        ],
                    }
                ],
            }
        ]
    }


@dataclass
class OtlpExporter:
    endpoint: str
    headers: dict[str, str] = field(default_factory=dict)
    service_name: str = "delve"
    timeout_ms: int = 10_000

    def export(self, spans: list[Span]) -> None:
        import httpx

        response = httpx.post(
            self.endpoint,
            json=to_otlp(spans, self.service_name),
            headers={"Content-Type": "application/json", **self.headers},
            timeout=self.timeout_ms / 1000,
        )
        if response.is_error:
            raise RuntimeError(
                f"导出 trace 失败：HTTP {response.status_code} "
                f"{response.text[:200]}"
            )


def create_otlp_exporter(
    endpoint: str,
    *,
    headers: Mapping[str, str] | None = None,
    service_name: str = "delve",
    timeout_ms: int = 10_000,
) -> OtlpExporter:
    return OtlpExporter(
        endpoint=endpoint,
        headers=dict(headers or {}),
        service_name=service_name,
        timeout_ms=timeout_ms,
    )


def langfuse_exporter_from_env(
    env: Mapping[str, str] | None = None,
) -> OtlpExporter | None:
    values = os.environ if env is None else env
    base = (values.get("LANGFUSE_BASE_URL") or "http://localhost:3000").rstrip(
        "/"
    )
    public_key = values.get("LANGFUSE_PUBLIC_KEY")
    secret_key = values.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        return None
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    return create_otlp_exporter(
        f"{base}/api/public/otel/v1/traces",
        headers={"Authorization": f"Basic {token}"},
    )


def traceparent_of(span: Span) -> str:
    return f"00-{span.trace_id}-{span.span_id}-01"


def parse_traceparent(header: str | None) -> tuple[str, str] | None:
    match = re.fullmatch(
        r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}",
        (header or "").strip(),
    )
    if not match:
        return None
    trace_id, span_id = match.group(1), match.group(2)
    if set(trace_id) == {"0"} or set(span_id) == {"0"}:
        return None
    return trace_id, span_id


@dataclass
class SpanNode:
    span: Span
    children: list[SpanNode] = field(default_factory=list)


def build_tree(spans: Sequence[Span]) -> list[SpanNode]:
    nodes = {span.span_id: SpanNode(span) for span in spans}
    roots: list[SpanNode] = []
    for node in nodes.values():
        parent = (
            nodes.get(node.span.parent_span_id)
            if node.span.parent_span_id
            else None
        )
        (parent.children if parent is not None else roots).append(node)

    def sort_nodes(items: list[SpanNode]) -> None:
        items.sort(key=lambda node: node.span.start_time)
        for item in items:
            sort_nodes(item.children)

    sort_nodes(roots)
    return roots


def _duration(span: Span) -> float:
    end = span.end_time if span.end_time is not None else span.start_time
    return end - span.start_time


def _describe_span(span: Span) -> str:
    parts = [f"{span.name}  {_duration(span) / 1000:.2f} 秒"]
    input_tokens = span.attributes.get("gen_ai.usage.input_tokens")
    output_tokens = span.attributes.get("gen_ai.usage.output_tokens")
    if input_tokens is not None:
        parts.append(f"输入 {input_tokens} / 输出 {output_tokens} tokens")
    if span.status.code == "error":
        kind = span.attributes.get("error.type", "error")
        message = span.status.message or ""
        parts.append(f"✗ {kind}：{message}")
    return " · ".join(parts)


def format_trace(spans: Sequence[Span]) -> str:
    lines: list[str] = []

    def walk(node: SpanNode, depth: int) -> None:
        prefix = "  " * depth + ("└ " if depth else "")
        lines.append(f"{prefix}{_describe_span(node.span)}")
        for child in node.children:
            walk(child, depth + 1)

    for root in build_tree(spans):
        walk(root, 0)
    return "\n".join(lines)


@dataclass
class Failure:
    span: Span
    path: list[str]


def find_failures(spans: Sequence[Span]) -> list[Failure]:
    failures: list[Failure] = []

    def walk(node: SpanNode, path: list[str]) -> bool:
        here = [*path, node.span.name]
        child_failed = False
        for child in node.children:
            child_failed = walk(child, here) or child_failed
        failed = node.span.status.code == "error"
        if failed and not child_failed:
            failures.append(Failure(span=node.span, path=here))
        return failed or child_failed

    for root in build_tree(spans):
        walk(root, [])
    failures.sort(key=lambda failure: failure.span.start_time)
    return failures


@dataclass
class SlowestCall:
    name: str
    ms: float


@dataclass
class TraceSummary:
    model_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    errors: int
    slowest: SlowestCall | None = None


def summarize_trace(spans: Sequence[Span]) -> TraceSummary:
    model_spans = [
        span
        for span in spans
        if span.attributes.get("gen_ai.operation.name") == "chat"
    ]
    tool_spans = [
        span
        for span in spans
        if span.attributes.get("gen_ai.operation.name") == "execute_tool"
    ]
    calls = [*model_spans, *tool_spans]
    slowest_span = (
        max(calls, key=_duration) if calls else None
    )

    def total(selected: Sequence[Span], key: str) -> int:
        result = 0
        for span in selected:
            value = span.attributes.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                result += value
        return result

    return TraceSummary(
        model_calls=len(model_spans),
        tool_calls=len(tool_spans),
        input_tokens=total(model_spans, "gen_ai.usage.input_tokens"),
        output_tokens=total(model_spans, "gen_ai.usage.output_tokens"),
        cached_tokens=total(model_spans, "delve.usage.cached_tokens"),
        reasoning_tokens=total(model_spans, "delve.usage.reasoning_tokens"),
        errors=sum(
            1 for span in spans if span.status.code == "error"
        ),
        slowest=(
            SlowestCall(name=slowest_span.name, ms=_duration(slowest_span))
            if slowest_span is not None
            else None
        ),
    )


def format_trace_summary(spans: Sequence[Span]) -> str:
    summary = summarize_trace(spans)
    parts = [
        f"模型调用 {summary.model_calls} 次",
        f"工具调用 {summary.tool_calls} 次",
        (
            f"输入 {summary.input_tokens} / 输出 {summary.output_tokens} tokens"
        ),
    ]
    if summary.cached_tokens:
        parts.append(f"缓存命中 {summary.cached_tokens}")
    if summary.reasoning_tokens:
        parts.append(f"思考 {summary.reasoning_tokens}")
    if summary.errors:
        parts.append(f"错误 {summary.errors} 个")
    if summary.slowest is not None:
        parts.append(
            f"最慢 {summary.slowest.name} {summary.slowest.ms / 1000:.2f} 秒"
        )
    return " · ".join(parts)
