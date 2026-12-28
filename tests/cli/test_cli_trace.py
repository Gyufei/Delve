import delve.cli.app as app_module
from delve.cli.app import _trace_from_args
from delve.cli.config import trace_content_from_env, trace_from_env
from delve.core.trace import create_tracer
from tests.cli.test_cli import run_cli_text


def spans_named(tracer, name):
    return [span for span in tracer.finished if span.name == name]


def single_span(tracer, name):
    matches = spans_named(tracer, name)
    assert len(matches) == 1, [span.name for span in tracer.finished]
    return matches[0]


def test_trace_flag_and_env_parsing(monkeypatch):
    assert _trace_from_args(["delve"]) is False
    assert _trace_from_args(["delve", "--trace"]) is True

    monkeypatch.delenv("DELVE_TRACE", raising=False)
    assert trace_from_env() is False
    for value in ("1", "true", "YES", " On "):
        monkeypatch.setenv("DELVE_TRACE", value)
        assert trace_from_env() is True
    for value in ("0", "false", "no", ""):
        monkeypatch.setenv("DELVE_TRACE", value)
        assert trace_from_env() is False

    monkeypatch.setenv("DELVE_TRACE_CONTENT", "yes")
    assert trace_content_from_env() is True
    monkeypatch.setenv("DELVE_TRACE_CONTENT", "off")
    assert trace_content_from_env() is False


def test_cli_trace_prints_banner_tree_and_summary(workspace, mock_llm):
    mock_llm.reply(
        content="你好！", usage={"prompt_tokens": 12, "completion_tokens": 3}
    )
    tracer = create_tracer()
    text, _ = run_cli_text(
        ["你好", "/exit"],
        workspace,
        trace=True,
        tracer=tracer,
    )
    assert "· 追踪 · 工作目录" in text
    assert "\n追踪：\n" in text
    assert "invoke_agent chat" in text
    assert "  └ chat mock-model" in text
    assert "模型调用 1 次 · 工具调用 0 次 · 输入 12 / 输出 3 tokens" in text
    assert text.count("追踪：") == 1

    root = single_span(tracer, "invoke_agent chat")
    assert root.status.code == "ok"
    chat = single_span(tracer, "chat mock-model")
    assert chat.parent_span_id == root.span_id
    assert "gen_ai.input.messages" not in chat.attributes
    assert "gen_ai.output.messages" not in chat.attributes


def test_cli_trace_captures_redacted_content_only_when_enabled(
    workspace, mock_llm
):
    mock_llm.reply(
        content="收到 sk-abcdefghijklmnop 和 alice@example.com"
    )
    tracer = create_tracer()
    text, _ = run_cli_text(
        [
            "我的邮箱是 alice@example.com，密钥是 sk-abcdefghijklmnop",
            "/exit",
        ],
        workspace,
        trace=True,
        tracer=tracer,
        trace_content=True,
    )
    assert "收到 sk-abcdefghijklmnop 和 alice@example.com" in text
    chat = single_span(tracer, "chat mock-model")
    sent = chat.attributes["gen_ai.input.messages"]
    received = chat.attributes["gen_ai.output.messages"]
    assert "[邮箱]" in sent
    assert "[密钥]" in sent
    assert "alice@example.com" not in sent
    assert "sk-abcdefghijklmnop" not in sent
    assert "[邮箱]" in received
    assert "[密钥]" in received
    assert "alice@example.com" not in received
    assert "sk-abcdefghijklmnop" not in received


def test_cli_flushes_traces_to_langfuse_exporter(
    workspace, mock_llm, monkeypatch
):
    exported = []

    class RecordingExporter:
        def export(self, spans):
            exported.extend(spans)

    monkeypatch.setattr(
        app_module,
        "langfuse_exporter_from_env",
        lambda: RecordingExporter(),
    )
    mock_llm.reply(content="你好！")
    text, _ = run_cli_text(
        ["你好", "/exit"],
        workspace,
        trace=True,
    )
    assert "追踪：" in text
    names = [span.name for span in exported]
    assert "invoke_agent chat" in names
    assert "chat mock-model" in names


def test_cli_trace_export_failure_warns_once_without_breaking_turn(
    workspace, mock_llm, monkeypatch
):
    class FailingExporter:
        def export(self, spans):
            raise RuntimeError("收集器挂了")

    monkeypatch.setattr(
        app_module,
        "langfuse_exporter_from_env",
        lambda: FailingExporter(),
    )
    mock_llm.reply(content="你好！")
    text, _ = run_cli_text(
        ["你好", "/exit"],
        workspace,
        trace=True,
    )
    assert "你好！" in text
    assert "追踪：" in text
    assert text.count("（导出 trace 失败：收集器挂了）") == 1


def test_cli_verify_command_traces_root_and_verification_spans(
    workspace, mock_llm
):
    mock_llm.reply(content="没有引用。")
    tracer = create_tracer()
    text, _ = run_cli_text(
        ["没有引用", "/verify", "/exit"],
        workspace,
        trace=True,
        tracer=tracer,
    )
    assert text.count("追踪：") == 2
    assert "invoke_agent verify" in text
    assert "verify_citations" in text
    root = single_span(tracer, "invoke_agent verify")
    assert root.parent_span_id is None
    assert root.status.code == "ok"
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.agent.name"] == "verify"
    assert root.attributes["delve.verify.answer_chars"] == len("没有引用。")
    assert root.attributes["delve.verify.claim_count"] == 0
    assert root.attributes["delve.verify.problem_count"] == 0
    assert root.attributes["delve.verify.ok"] is True
    assert root.attributes["gen_ai.usage.input_tokens"] == 0
    assert root.attributes["gen_ai.usage.output_tokens"] == 0
    verify = single_span(tracer, "verify_citations")
    assert verify.parent_span_id == root.span_id
    assert verify.trace_id == root.trace_id
    assert verify.attributes["delve.verify.claim_count"] == 0
    assert verify.status.code == "ok"


def test_cli_research_emits_research_trace(workspace, mock_llm):
    mock_llm.reply(content="研究结论。")
    tracer = create_tracer()
    text, _ = run_cli_text(
        ["/research 你好", "/exit"],
        workspace,
        trace=True,
        tracer=tracer,
    )
    assert "追踪：" in text
    assert "invoke_agent research" in text
    assert "research.citations" in text
    assert "模型调用 1 次 · 工具调用 0 次" in text
    root = single_span(tracer, "invoke_agent research")
    assert root.status.code == "ok"
    chat = single_span(tracer, "chat mock-model")
    assert chat.parent_span_id == root.span_id
    citations = single_span(tracer, "research.citations")
    assert citations.parent_span_id == root.span_id


def test_cli_deep_emits_deep_research_trace(workspace, mock_llm):
    mock_llm.reply(content='{"steps": ["子问题一"]}').reply(
        content="结论没有引用。"
    ).reply(content="# 报告\n\n没有引用。")
    tracer = create_tracer()
    text, _ = run_cli_text(
        ["/deep 问题", "", "/exit"],
        workspace,
        trace=True,
        tracer=tracer,
    )
    assert "追踪：" in text
    assert "invoke_agent deep_research" in text
    assert "deep_research.plan" in text
    assert "deep_research.investigate" in text
    assert "invoke_agent subagent" in text
    assert "deep_research.verify" in text
    assert "模型调用 3 次 · 工具调用 0 次" in text
    root = single_span(tracer, "invoke_agent deep_research")
    assert root.status.code == "ok"
    assert root.attributes["delve.deep_research.status"] == "completed"
    investigate = single_span(tracer, "deep_research.investigate")
    subagent = single_span(tracer, "invoke_agent subagent")
    assert investigate.parent_span_id == root.span_id
    assert subagent.parent_span_id == investigate.span_id
    assert subagent.trace_id == root.trace_id
