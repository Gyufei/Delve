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
    thinking = False

    def on_reasoning(text: str) -> None:
        nonlocal thinking
        thinking = True
        sys.stdout.write(f"\x1b[2m{text}\x1b[0m")
        sys.stdout.flush()

    def on_text(text: str) -> None:
        nonlocal thinking
        if thinking:
            sys.stdout.write("\n\n")
        thinking = False
        sys.stdout.write(text)
        sys.stdout.flush()

    try:
        result = create_glossary_agent(on_text=on_text, on_reasoning=on_reasoning).run(question)
        print(f"\n\n合计：{format_usage(result.usage, price)}")
    except KeyboardInterrupt:
        print("\n（已中断）")
        sys.exit(130)
