import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import Agent
from .glossary import lookup_term_tool
from .tools import ToolRegistry

SYSTEM_PROMPT = "你是一个术语助手。用户问到任何术语，都先用 lookup_term 查术语表，再根据查到的定义回答。"


def create_glossary_agent(max_steps: int = 10) -> Agent:
    tools = ToolRegistry()
    tools.register(lookup_term_tool)
    return Agent(SYSTEM_PROMPT, tools, max_steps=max_steps)


def main() -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    question = sys.argv[1] if len(sys.argv) > 1 else "什么是 Agent？"
    print(create_glossary_agent().run(question))
