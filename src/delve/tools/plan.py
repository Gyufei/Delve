import json
import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..core.tool import Tool, ToolContext, ToolFailure, define_tool

StepStatus = Literal["pending", "in_progress", "completed", "failed"]
STEP_STATUSES: tuple[StepStatus, ...] = (
    "pending",
    "in_progress",
    "completed",
    "failed",
)
MAX_PLAN_STEPS = 10


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(description="这一步要做什么，一句话")
    status: StepStatus = Field(
        description="pending 还没做，in_progress 正在做，completed 做完了，failed 做不成"
    )
    note: str | None = Field(
        default=None, description="补充说明。failed 时必须写原因"
    )


class UpdatePlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[PlanStep] = Field(description="完整的计划，按顺序")


def validate_plan(steps: list[PlanStep]) -> list[str]:
    problems: list[str] = []
    if not steps:
        problems.append("计划里至少要有 1 步")
    if len(steps) > MAX_PLAN_STEPS:
        problems.append(
            f"计划最多 {MAX_PLAN_STEPS} 步，现在有 {len(steps)} 步。把相近的步骤合并"
        )
    for index, step in enumerate(steps, start=1):
        if not step.content.strip():
            problems.append(f"第 {index} 步没有写要做什么")
        if step.status == "failed" and not (step.note or "").strip():
            problems.append(f"第 {index} 步失败了，要在 note 里写明原因")
    active = sum(1 for step in steps if step.status == "in_progress")
    if active > 1:
        problems.append(f"同时只能有一步在进行，现在有 {active} 步是 in_progress")
    return problems


def parse_steps(text: str, max_steps: int = 5) -> list[str] | None:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    steps = data.get("steps")
    if not isinstance(steps, list) or not all(
        isinstance(step, str) for step in steps
    ):
        return None
    return [step.strip() for step in steps if step.strip()][:max_steps]


MARKS: dict[StepStatus, str] = {
    "pending": "[ ]",
    "in_progress": "[>]",
    "completed": "[x]",
    "failed": "[!]",
}


def format_plan(steps: list[PlanStep]) -> str:
    lines = []
    for step in steps:
        note = (
            f"（{step.note}）"
            if step.status == "failed" and step.note
            else ""
        )
        lines.append(f"{MARKS[step.status]} {step.content}{note}")
    done = sum(1 for step in steps if step.status == "completed")
    lines.append(f"进度：{done}/{len(steps)}")
    return "\n".join(lines)


class PlanBoard:
    def __init__(
        self, on_change: Callable[[list[PlanStep]], None] | None = None
    ) -> None:
        self._steps: list[PlanStep] = []
        self._on_change = on_change

    @property
    def steps(self) -> list[PlanStep]:
        return list(self._steps)

    def update(self, steps: list[PlanStep]) -> list[str]:
        problems = validate_plan(steps)
        if problems:
            return problems
        self._steps = [step.model_copy() for step in steps]
        if self._on_change is not None:
            self._on_change(list(self._steps))
        return []

    def clear(self) -> None:
        self._steps = []


def create_plan_board(
    on_change: Callable[[list[PlanStep]], None] | None = None,
) -> PlanBoard:
    return PlanBoard(on_change)


def create_plan_tool(board: PlanBoard) -> Tool:
    def update_plan(input: UpdatePlanInput, context: ToolContext) -> str:
        problems = board.update(input.steps)
        if problems:
            lines = "\n".join(f"- {problem}" for problem in problems)
            raise ToolFailure(f"计划没有更新：\n{lines}")
        failed = [step for step in input.steps if step.status == "failed"]
        next_step = next(
            (step for step in input.steps if step.status == "in_progress"),
            None,
        )
        if next_step is None:
            next_step = next(
                (step for step in input.steps if step.status == "pending"),
                None,
            )
        if next_step is None:
            hint = "计划里的步骤都处理完了，可以写最终的回答了。"
        else:
            hint = f"接下来：{next_step.content}"
        if failed and all(
            step.status not in ("pending", "in_progress") for step in input.steps
        ):
            hint += (
                "有步骤失败了：如果还有别的办法，加上替代的步骤；"
                "没有，就在回答里说明哪些没查到。"
            )
        return f"计划已更新：\n{format_plan(input.steps)}\n{hint}"

    return define_tool(
        name="update_plan",
        description=(
            "列出或更新研究计划。问题要查三件以上的事时，先用它列出计划，再一步步做。"
            "每次传完整的计划（不只是改动的那一步）："
            "开始做某一步时标成 in_progress，做完标成 completed；"
            "做不成标成 failed，在 note 里写原因，并加上替代的步骤"
        ),
        schema=UpdatePlanInput,
        execute=update_plan,
    )
