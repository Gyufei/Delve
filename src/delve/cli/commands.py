from collections.abc import Callable

from ..core.session import Session
from ..core.types import Model
from ..integrations.mcp import McpHost
from ..integrations.web import SourceRegistry
from ..llm.providers import PROVIDERS, Provider

HELP = """命令：
  /model [openai|anthropic]  查看或切换协议，对话历史保留
  /cost                      查看这次会话的用量和花费
  /sources                   列出这次会话里搜到、读过的网页
  /mcp                       列出 MCP 服务器和它们的工具
  /context                   查看上一轮的上下文由哪些部分组成
  /compact                   把较早的对话压缩成摘要
  /clear                     清空对话历史，开始新的话题
  /help                      显示这段说明
  /exit                      退出（也可以按 Ctrl+D）
其他输入都会发给 Agent。回答的过程中按 Ctrl+C，可以中断这一轮。"""


class CommandHandler:
    def __init__(
        self,
        *,
        session: Session,
        sources: SourceRegistry,
        mcp: McpHost | None,
        provider: Provider,
        write: Callable[[str], None],
        make_model: Callable[[Provider], Model],
        totals: Callable[[], str],
    ) -> None:
        self.session = session
        self.sources = sources
        self.mcp = mcp
        self.provider = provider
        self._write = write
        self._make_model = make_model
        self._totals = totals

    def handle(self, text: str) -> str | None:
        write = self._write
        session = self.session
        parts = text.split()
        command = parts[0]
        arg = parts[1] if len(parts) > 1 else ""
        if command in ("/exit", "/quit"):
            return "exit"
        if command == "/help":
            write(f"{HELP}\n")
            return None
        if command == "/cost":
            write(f"{self._totals()}\n")
            return None
        if command == "/sources":
            items = self.sources.list()
            if items:
                lines = "\n".join(
                    f"[{item.id}] {item.title or '（无标题）'} {item.url}"
                    for item in items
                )
                write(f"{lines}\n")
            else:
                write("还没有搜到或读过网页\n")
            return None
        if command == "/mcp":
            if self.mcp is None or not self.mcp.servers:
                write(
                    "没有配置 MCP 服务器。在 mcp.json 里配置，或者用环境变量 MCP_CONFIG 指定配置文件\n"
                )
                return None
            for server in self.mcp.servers:
                if server.status == "failed":
                    write(f"✗ {server.name}：连接失败，{server.error or '未知原因'}\n")
                    continue
                info = server.server_info or "未知"
                version = server.protocol_version or "未知"
                names = "、".join(server.tools) or "没有工具"
                write(f"✓ {server.name}（{info}，协议 {version}）：{names}\n")
                if server.error:
                    write(f"  {server.error}\n")
            return None
        if command == "/context":
            report = session.last_context
            if report is None:
                write("还没有对话\n")
                return None
            rows = [
                ("system prompt", report.system),
                ("工具定义", report.tools),
                ("对话历史", report.history),
                ("动态信息", report.dynamic),
                ("问题", report.question),
            ]
            for name, tokens in rows:
                write(f"{name:<14}{tokens:>7} tokens\n")
            write(f"{'合计（估算）':<12}{report.total:>7} / {report.limit} tokens\n")
            if report.dropped_turns:
                write(f"为了放进预算，删掉了最早的 {report.dropped_turns} 轮对话\n")
            if report.dropped_sections:
                write(f"放不下的动态信息：{'、'.join(report.dropped_sections)}\n")
            return None
        if command == "/compact":
            return "compact"
        if command == "/clear":
            session.clear()
            write("已清空对话历史，开始新的对话\n")
            return None
        if command == "/model":
            if not arg:
                write(
                    f"当前模型：{session.model.name}。可以切换的协议：{'、'.join(PROVIDERS)}\n"
                )
                return None
            if arg not in PROVIDERS:
                write(f"不认识的协议：{arg}。可以切换的协议：{'、'.join(PROVIDERS)}\n")
                return None
            try:
                session.model = self._make_model(arg)  # type: ignore[arg-type]
                self.provider = arg  # type: ignore[assignment]
                write(f"已切换到 {session.model.name}，对话历史保留\n")
            except Exception as error:
                write(f"切换失败：{error}\n")
            return None
        write(f"不认识的命令：{command}。输入 /help 查看可用的命令\n")
        return None
