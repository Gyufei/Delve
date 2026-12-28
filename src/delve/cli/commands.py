from collections.abc import Callable

from ..core.memory import MemoryStore
from ..core.permissions import (
    RISKS,
    PermissionPolicy,
    describe_risk,
)
from ..core.session import Session
from ..core.session_store import SessionStore
from ..core.types import Model
from ..integrations.mcp import McpHost
from ..integrations.web import SourceRegistry, format_source_line
from ..llm.providers import PROVIDERS, Provider
from ..tools.plan import PlanBoard, format_plan
from ..tools.skills import Skill

HELP = """命令：
  /model [openai|anthropic]  查看或切换协议，对话历史保留
  /cost                      查看这次会话的用量和花费
  /memory                    列出记住的事
  /sessions                  列出保存的会话
  /resume <id>               恢复一个保存的会话
  /research [--subagents] <问题>  执行一次研究，查资料并检查引用；加 --subagents 派出子 Agent 并行调研
  /deep <问题>               深度研究：先确认计划，再并行调研、写报告、核查
  /verify                    核查上一个回答的引用是不是出自来源
  /sources                   列出这次会话里搜到、读过的网页和文档
  /plan                      查看当前的研究计划
  /skills                    列出可以用的 skill
  /permissions               查看权限策略和这次会话里允许过的工具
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
        memory: MemoryStore | None = None,
        plan: PlanBoard | None = None,
        skills: list[Skill] | None = None,
        sessions: SessionStore | None = None,
        new_session: Callable[[Model], Session] | None = None,
        resume_session: Callable[[str, Model], Session] | None = None,
        current_session_id: Callable[[], str] | None = None,
        research: Callable[[str], None] | None = None,
        deep: Callable[[str], None] | None = None,
        verify: Callable[[], None] | None = None,
        policy: PermissionPolicy | None = None,
        grants: set[str] | None = None,
    ) -> None:
        self.session = session
        self.sources = sources
        self.mcp = mcp
        self.provider = provider
        self._write = write
        self._make_model = make_model
        self._totals = totals
        self.memory = memory
        self.plan = plan
        self.skills = skills or []
        self.sessions = sessions
        self._new_session = new_session
        self._resume_session = resume_session
        self._current_session_id = current_session_id
        self._research = research
        self._deep = deep
        self._verify = verify
        self.policy = policy if policy is not None else PermissionPolicy()
        self.grants = grants if grants is not None else set()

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
        if command == "/plan":
            steps = self.plan.steps if self.plan is not None else []
            if steps:
                write(f"{format_plan(steps)}\n")
            else:
                write("还没有计划。问题比较复杂时，研究助手会先列出计划\n")
            return None
        if command == "/skills":
            if self.skills:
                lines = "\n".join(
                    f"- {skill.name}：{skill.description}"
                    for skill in self.skills
                )
                write(f"{lines}\n")
            else:
                write(
                    "没有可以用的 skill。把 skill 放在 SKILLS_DIR 或者工作目录的 .delve/skills/ 下面\n"
                )
            return None
        if command == "/permissions":
            levels = "，".join(
                f"{describe_risk(risk)}：{getattr(self.policy, risk)}"
                for risk in RISKS
            )
            overrides = "，".join(
                f"{tool}：{decision}"
                for tool, decision in self.policy.tools.items()
            )
            write(f"默认：{levels}\n")
            if overrides:
                write(f"按工具：{overrides}\n")
            granted = "、".join(sorted(self.grants)) if self.grants else "（没有）"
            write(f"这次会话里都允许的：{granted}\n")
            return None
        if command == "/memory":
            memories = self.memory.list() if self.memory is not None else []
            if memories:
                lines = "\n".join(
                    f"- {memory.name}（{memory.type}）：{memory.content}"
                    for memory in memories
                )
                write(f"{lines}\n")
            else:
                write("还没有记住任何事\n")
            return None
        if command == "/sessions":
            sessions = self.sessions.list() if self.sessions is not None else []
            if not sessions:
                write("还没有保存的会话\n")
                return None
            current_id = (
                self._current_session_id()
                if self._current_session_id is not None
                else ""
            )
            for saved in sessions:
                mark = "*" if saved.id == current_id else " "
                updated = saved.updated[:16].replace("T", " ")
                write(
                    f"{mark} {saved.id}  {updated}  {saved.turns} 轮  "
                    f"{saved.title}\n"
                )
            return None
        if command == "/resume":
            if not arg:
                write("用法：/resume <id>，id 用 /sessions 查看\n")
                return None
            if self._resume_session is None:
                write("恢复失败：没有配置会话存储\n")
                return None
            try:
                self.session = self._resume_session(arg, self.session.model)
            except Exception as error:
                write(f"恢复失败：{error}\n")
            return None
        if command == "/sources":
            items = self.sources.list()
            if items:
                lines = "\n".join(format_source_line(item) for item in items)
                write(f"{lines}\n")
            else:
                write("还没有搜到或读过网页\n")
            return None
        if command == "/research":
            question = (
                text.split(None, 1)[1].strip() if len(parts) > 1 else ""
            )
            if not question:
                write("用法：/research [--subagents] <问题>\n")
                return None
            if self._research is None:
                write("研究功能没有配置\n")
                return None
            self._research(question)
            return None
        if command == "/deep":
            question = (
                text.split(None, 1)[1].strip() if len(parts) > 1 else ""
            )
            if not question:
                write("用法：/deep <问题>\n")
                return None
            if self._deep is None:
                write("深度研究功能没有配置\n")
                return None
            self._deep(question)
            return None
        if command == "/verify":
            if self._verify is None:
                write("核查功能没有配置\n")
            else:
                self._verify()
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
            if self.plan is not None:
                self.plan.clear()
            if self._new_session is not None:
                self.session = self._new_session(self.session.model)
                write(
                    "已开始新的对话。之前的对话已经保存，可以用 /resume 恢复\n"
                )
            else:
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
