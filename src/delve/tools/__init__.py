from ..tool import Tool
from .calculator import calculator
from .files import create_file_tools
from .http import http_request


def create_tools(workspace: str) -> list[Tool]:
    return [calculator, *create_file_tools(workspace), http_request]
