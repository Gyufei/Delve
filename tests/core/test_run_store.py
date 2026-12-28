import re
from datetime import datetime, timezone

import pytest

from delve.core.permissions import DEFAULT_POLICY
from delve.core.run_store import (
    ResumableOptions,
    create_run_store,
    describe_interrupt,
    resume_run,
    run_resumable,
    waiting_of,
)
from delve.core.tool import ApprovalInterrupt, AskInterrupt
from delve.tools.ask_user import ask_user
from delve.tools.calculator import calculator
from delve.tools.files import create_file_tools
from tests.helpers.fake_model import ScriptedModel, make_reply, make_tool_call

NOW = datetime(2026, 11, 4, 1, 30, tzinfo=timezone.utc)


def setup(tmp_path, model: ScriptedModel, grants: set[str] | None = None):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    directory = workspace / "runs"
    store = create_run_store(directory)
    options = ResumableOptions(
        store=store,
        model=model,
        tools=[
            calculator,
            *create_file_tools(str(workspace)),
            ask_user,
        ],
        policy=DEFAULT_POLICY,
        grants=grants,
        now=lambda: NOW,
    )
    return workspace, directory, store, options


def test_describe_interrupt_formats_approval_and_question():
    assert (
        describe_interrupt(
            ApprovalInterrupt(
                tool="write_file",
                input={"path": "a.md"},
                risk="write",
            )
        )
        == '批准执行 write_file（可写）：{"path":"a.md"}'
    )
    assert (
        describe_interrupt(
            AskInterrupt(question="哪个版本？", options=["2.x", "3.0"])
        )
        == "回答问题：哪个版本？（可选：2.x / 3.0）"
    )
    assert (
        describe_interrupt(AskInterrupt(question="哪个版本？"))
        == "回答问题：哪个版本？"
    )


def test_resumable_run_saves_pauses_and_removes_on_completion(tmp_path):
    model = ScriptedModel().queue(
        make_reply(
            tool_calls=[
                make_tool_call("ask_user", {"question": "文件叫什么名字？"})
            ]
        ),
        make_reply(
            tool_calls=[
                make_tool_call(
                    "write_file", {"path": "tide.md", "content": "笔记"}
                )
            ]
        ),
        make_reply(content="写好了。"),
    )
    workspace, directory, store, options = setup(tmp_path, model)

    first = run_resumable("把笔记存下来", options)
    assert re.fullmatch(r"run-20261104T013000-[a-z0-9]{4}", first.id)
    assert first.result.outcome == "paused"
    assert len(first.waiting) == 1
    assert first.waiting[0].kind == "input"
    assert first.waiting[0].description == "回答问题：文件叫什么名字？"
    assert sorted(path.name for path in directory.iterdir()) == [
        f"{first.id}.json"
    ]
    saved = store.load(first.id)
    assert saved.question == "把笔记存下来"
    assert saved.created == "2026-11-04T01:30:00.000Z"
    assert saved.grants == []

    second = resume_run(
        first.id,
        {first.waiting[0].call_id: {"answer": "tide.md"}},
        options,
    )
    assert second.id == first.id
    assert [item.description for item in second.waiting] == [
        '批准执行 write_file（可写）：{"path":"tide.md","content":"笔记"}'
    ]
    assert [run.id for run in store.list()] == [first.id]

    third = resume_run(
        first.id,
        {second.waiting[0].call_id: {"approved": True, "always": True}},
        options,
    )
    assert third.result.outcome == "ok"
    assert third.result.answer == "写好了。"
    assert third.waiting == []
    assert (workspace / "tide.md").read_text(encoding="utf-8") == "笔记"
    assert list(directory.iterdir()) == []
    with pytest.raises(RuntimeError, match=f"没有这次运行：{first.id}"):
        store.load(first.id)


def test_grants_are_saved_with_the_paused_run(tmp_path):
    model = ScriptedModel().queue(
        make_reply(
            tool_calls=[
                make_tool_call(
                    "write_file", {"path": "a.md", "content": "a"}
                )
            ]
        ),
        make_reply(
            tool_calls=[
                make_tool_call(
                    "write_file", {"path": "b.md", "content": "b"}
                ),
                make_tool_call("ask_user", {"question": "还要别的吗？"}),
            ]
        ),
        make_reply(content="好了。"),
    )
    workspace, _, store, options = setup(tmp_path, model)

    first = run_resumable("写两个文件", options)
    assert first.result.paused is not None
    second = resume_run(
        first.id,
        {first.waiting[0].call_id: {"approved": True, "always": True}},
        options,
    )
    saved = store.load(first.id)
    assert saved.grants == ["write_file"]
    assert [item.kind for item in second.waiting] == ["input"]
    assert waiting_of(saved.paused) == second.waiting
    assert (workspace / "a.md").read_text(encoding="utf-8") == "a"
    assert (workspace / "b.md").read_text(encoding="utf-8") == "b"


def test_run_id_must_be_safe_for_a_file_name(tmp_path):
    _, _, store, _ = setup(tmp_path, ScriptedModel())
    with pytest.raises(ValueError, match="运行的 id 不合法"):
        store.load("../../etc/passwd")
