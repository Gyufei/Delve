import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import Agent, describe_status
from .providers import create_model, provider_from_env
from .retry import ErrorKind, RetryInfo, RetryOptions, with_retry
from .tools import create_tools
from .usage import format_usage, parse_price


def main() -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    workspace = Path(os.environ.get("AGENT_WORKSPACE") or "workspace").resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    price = parse_price(os.environ.get("OPENAI_PRICE"))
    reasons: dict[ErrorKind, str] = {
        "rate_limit": "请求太快被限流了",
        "server": "模型服务出错了",
        "timeout": "请求超时了",
        "network": "网络出错了",
        "quota": "额度不足",
        "context_length": "输入太长",
        "auth": "API Key 不对",
        "bad_request": "请求有问题",
        "aborted": "已取消",
        "unknown": "出错了",
    }

    def on_retry(info: RetryInfo) -> None:
        restart = "，回答会从头重新生成" if info.partial else ""
        print(
            f"\n（{reasons[info.kind]}，{info.delay_ms / 1000:.1f} 秒后第 {info.attempt} 次重试{restart}）"
        )

    model = with_retry(create_model(provider_from_env()), RetryOptions(on_retry=on_retry))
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
