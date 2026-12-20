from ..search import SearchProvider
from ..tool import Tool
from ..web import SourceRegistry, create_web_tools
from .calculator import calculator
from .files import create_file_tools
from .http import http_request


def create_tools(
    workspace: str,
    *,
    search: SearchProvider | None = None,
    sources: SourceRegistry | None = None,
) -> list[Tool]:
    web = (
        create_web_tools(search=search, sources=sources)
        if sources is not None
        else []
    )
    return [calculator, *create_file_tools(workspace), http_request, *web]
