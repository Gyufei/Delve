import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import Agent, describe_status
from .providers import create_model, provider_from_env
from .tools import create_tools
from .usage import format_usage, parse_price


def main() -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    workspace = Path(os.environ.get("AGENT_WORKSPACE") or "workspace").resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    price = parse_price(os.environ.get("OPENAI_PRICE"))
    model = create_model(provider_from_env())
    print(f"模型：{model.name}\n")
    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "计算 (1234 + 5678) * 9，再把算式和结果写进 result.txt"
    )
    last_kind = ""

    def emit(kind: str, text: str) -> None:
        nonlocal last_kind
        if last_kind and last_kind != kind:
            sys.stdout.write("\n\n")
        elif kind == "tool" and last_kind == "tool":
            sys.stdout.write("\n")
        last_kind = kind
        sys.stdout.write(f"\x1b[2m{text}\x1b[0m" if kind == "thinking" else text)
        sys.stdout.flush()

    def on_tool_call(call, result) -> None:
        status = "✗" if result.is_error else "✓"
        first_line = result.content.split("\n")[0]
        emit("tool", f"{status} {call.function.name} {call.function.arguments}\n  {first_line}")

    try:
        result = Agent(
            model,
            create_tools(str(workspace)),
            on_reasoning=lambda text: emit("thinking", text),
            on_text=lambda text: emit("text", text),
            on_tool_call=on_tool_call,
        ).run(question)
        if result.status != "completed":
            print(f"\n\n（{describe_status(result)}）")
        print(f"\n\n合计 {result.steps} 次调用：{format_usage(result.usage, price)}")
    except KeyboardInterrupt:
        print("\n（已中断）")
        sys.exit(130)
