from pydantic import BaseModel, ConfigDict, Field

from ..core.tool import (
    AskInterrupt,
    InterruptSignal,
    ToolContext,
    ToolFailure,
    define_tool,
)


class AskUserInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, description="要问的问题，一句话")
    options: list[str] | None = Field(
        default=None,
        max_length=5,
        description="可以选的答案，最多 5 个。用户也可以不选，直接回答",
    )


def _ask_user(input: AskUserInput, context: ToolContext) -> str:
    if context.ask is not None:
        answer = context.ask(input.question, input.options).strip()
        if answer:
            return f"用户回答：{answer}"
        return "用户没有回答。按你最合理的理解接着做，并在回答里说明你的假设"
    if context.pausable:
        raise InterruptSignal(
            AskInterrupt(question=input.question, options=input.options)
        )
    raise ToolFailure(
        "现在没法问用户。按你最合理的理解接着做，并在回答里说明你的假设"
    )


ask_user = define_tool(
    name="ask_user",
    description=(
        "问用户一个问题，等他回答。只在问题含糊、不问就会做错，或者要用户做决定时用；"
        "能自己查到的不要问。一次只问一个问题；给出几个选项，用户回答起来更快"
    ),
    schema=AskUserInput,
    execute=_ask_user,
)
