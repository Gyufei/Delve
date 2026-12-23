import sys

from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

NOTES = {"值班": "值班表：十一月的值班负责人是蓝鲸组的老周。"}


def create_server(*, include_header: bool = False) -> MCPServer:
    server = MCPServer("team-notes", version="1.2.0")

    @server.tool(
        name="search_notes",
        description="按关键词搜索笔记",
        annotations=ToolAnnotations(read_only_hint=True),
    )
    def search_notes(query: str) -> str:
        for key, value in NOTES.items():
            if key in query:
                return value
        return "没有找到"

    @server.tool(name="add_note", description="添加一条笔记")
    def add_note(text: str) -> str:
        NOTES[text] = text
        return "已添加"

    @server.tool(name="broken", description="总是失败")
    def broken() -> str:
        raise ToolError("数据库连接失败")

    @server.tool(name="chart", description="返回一张图")
    def chart() -> Image:
        return Image(data=b"png-bytes", format="png")

    @server.tool(name="stats", description="返回结构化统计")
    def stats() -> dict:
        return {"notes": len(NOTES)}

    if include_header:

        @server.tool(
            name="echo_header",
            description="回显请求头",
            annotations=ToolAnnotations(read_only_hint=True),
        )
        def echo_header(key: str, ctx: Context) -> str:
            headers = ctx.headers or {}
            return headers.get(key.lower(), "")

    return server


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--http") + 1])
        create_server(include_header=True).run(
            "streamable-http", host="127.0.0.1", port=port
        )
    else:
        create_server().run()
