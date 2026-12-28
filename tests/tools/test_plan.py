import json

from delve.core.tool import ToolContext, run_tool_call
from delve.tools.plan import (
    MAX_PLAN_STEPS,
    PlanStep,
    create_plan_board,
    create_plan_tool,
    format_plan,
    parse_steps,
    validate_plan,
)
from tests.helpers.fake_model import make_tool_call


def step_data(content: str, status: str = "pending", note: str | None = None) -> dict:
    data: dict = {"content": content, "status": status}
    if note is not None:
        data["note"] = note
    return data


def step(content: str, status: str = "pending", note: str | None = None) -> PlanStep:
    return PlanStep(**step_data(content, status, note))


def call(arguments: dict):
    return make_tool_call("update_plan", arguments)


def test_validate_plan_accepts_valid_plan():
    assert (
        validate_plan(
            [
                step("搜索", "completed"),
                step("读网页", "in_progress"),
                step("查文档"),
            ]
        )
        == []
    )


def test_validate_plan_rejects_empty_and_too_long_plan():
    assert validate_plan([]) == ["计划里至少要有 1 步"]
    long = [step(f"第 {i} 步") for i in range(1, MAX_PLAN_STEPS + 2)]
    assert validate_plan(long) == [
        f"计划最多 {MAX_PLAN_STEPS} 步，现在有 {MAX_PLAN_STEPS + 1} 步。把相近的步骤合并"
    ]


def test_validate_plan_reports_content_failure_and_parallel_active_steps():
    assert validate_plan(
        [
            step("  "),
            step("查价格", "failed"),
            step("a", "in_progress"),
            step("b", "in_progress"),
        ]
    ) == [
        "第 1 步没有写要做什么",
        "第 2 步失败了，要在 note 里写明原因",
        "同时只能有一步在进行，现在有 2 步是 in_progress",
    ]


def test_parse_steps_handles_json_fences_and_limits():
    assert parse_steps('```json\n{"steps": [" 查性能 ", "", "查迁移"]}\n```') == [
        "查性能",
        "查迁移",
    ]
    assert parse_steps("不是 JSON") is None
    assert parse_steps('{"steps": [1, 2]}') is None
    assert parse_steps('{"steps": "查性能"}') is None
    many = {"steps": [f"子问题 {index}" for index in range(8)]}
    assert parse_steps(json.dumps(many), 5) == [
        f"子问题 {index}" for index in range(5)
    ]


def test_format_plan_marks_steps_and_shows_progress():
    plan = [
        step("搜索发布说明", "completed"),
        step("打开性能测试报告", "in_progress"),
        step("查官方定价", "failed", "网页打不开"),
        step("查迁移指南"),
    ]
    assert format_plan(plan) == (
        "[x] 搜索发布说明\n"
        "[>] 打开性能测试报告\n"
        "[!] 查官方定价（网页打不开）\n"
        "[ ] 查迁移指南\n"
        "进度：1/4"
    )


def test_update_plan_returns_full_plan_and_next_step():
    changes: list[list[PlanStep]] = []
    board = create_plan_board(changes.append)
    tool = create_plan_tool(board)
    result = run_tool_call(
        [tool],
        call(
            {
                "steps": [
                    step_data("搜索", "completed"),
                    step_data("读网页", "in_progress"),
                    step_data("汇总"),
                ]
            }
        ),
    )
    assert not result.is_error
    assert result.content == (
        "计划已更新：\n"
        "[x] 搜索\n"
        "[>] 读网页\n"
        "[ ] 汇总\n"
        "进度：1/3\n"
        "接下来：读网页"
    )
    assert [item.status for item in board.steps] == [
        "completed",
        "in_progress",
        "pending",
    ]
    assert len(changes) == 1
    assert [item.status for item in changes[0]] == [
        "completed",
        "in_progress",
        "pending",
    ]


def test_update_plan_picks_pending_and_finishes():
    tool = create_plan_tool(create_plan_board())
    next_result = run_tool_call(
        [tool],
        call(
            {
                "steps": [
                    step_data("搜索", "completed"),
                    step_data("读网页"),
                ]
            }
        ),
    )
    assert next_result.content.endswith("接下来：读网页")

    finished = run_tool_call(
        [tool], call({"steps": [step_data("搜索", "completed")]})
    )
    assert finished.content.endswith(
        "计划里的步骤都处理完了，可以写最终的回答了。"
    )


def test_update_plan_reminds_after_failure_without_remaining_steps():
    tool = create_plan_tool(create_plan_board())
    result = run_tool_call(
        [tool],
        call(
            {
                "steps": [
                    step_data("搜索", "completed"),
                    step_data("查定价", "failed", "网页打不开"),
                ]
            }
        ),
    )
    assert "[!] 查定价（网页打不开）" in result.content
    assert "加上替代的步骤" in result.content


def test_update_plan_rejects_invalid_plan_and_keeps_board():
    board = create_plan_board()
    board.update([step("原来的计划")])
    tool = create_plan_tool(board)
    result = run_tool_call(
        [tool],
        call(
            {
                "steps": [
                    step_data("a", "in_progress"),
                    step_data("b", "failed"),
                ]
            }
        ),
    )
    assert result.is_error
    assert "计划没有更新" in result.content
    assert "第 2 步失败了，要在 note 里写明原因" in result.content
    assert [item.content for item in board.steps] == ["原来的计划"]


def test_update_plan_invalid_status_lists_allowed_values():
    result = run_tool_call(
        [create_plan_tool(create_plan_board())],
        call({"steps": [{"content": "搜索", "status": "done"}]}),
    )
    assert result.is_error
    assert "in_progress" in result.content


def test_plan_board_clear():
    board = create_plan_board()
    assert board.update([step("搜索")]) == []
    assert board.steps
    board.clear()
    assert board.steps == []
