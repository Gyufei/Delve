import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import Agent
from .glossary import lookup_term_tool
from .tools import ToolRegistry
from .usage import format_usage, parse_price

SYSTEM_PROMPT = "你是一个术语助手。用户问到任何术语，都先用 lookup_term 查术语表，再根据查到的定义回答。"


def create_glossary_agent(**kwargs) -> Agent:
    tools = ToolRegistry()
    tools.register(lookup_term_tool)
    return Agent(SYSTEM_PROMPT, tools, **kwargs)


def main() -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    price = parse_price(os.environ.get("OPENAI_PRICE"))
    question = sys.argv[1] if len(sys.argv) > 1 else "什么是 Agent？"
    calls = 0

    def on_usage(call_usage) -> None:
        nonlocal calls
        calls += 1
        print(f"第 {calls} 次调用：{format_usage(call_usage, price)}")

    result = create_glossary_agent(on_usage=on_usage).run(question)
    print(f"\n{result.answer}\n")
    print(f"合计 {calls} 次调用：{format_usage(result.usage, price)}")
