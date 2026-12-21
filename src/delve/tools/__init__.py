from ..core.tool import Tool
from ..integrations.search import SearchProvider
from ..integrations.web import SourceRegistry
from .calculator import calculator
from .files import create_file_tools
from .http import http_request
from .web import create_web_tools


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
