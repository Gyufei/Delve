import math
import re
import sys
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TextIO, cast

from dotenv import load_dotenv

from ..core.agent import describe_status
from ..core.checkpoint import open_checkpoint
from ..core.clock import format_timestamp
from ..core.context import ContextBudget
from ..core.failover import FailoverInfo
from ..core.idempotency import (
    file_idempotency_store,
    idempotent,
    memory_idempotency_store,
)
from ..core.injection import (
    TRAILING_LINK,
    create_taint_guard,
    guard_tools,
    sanitize_answer,
)
from ..core.memory import create_memory_store, memory_section
from ..core.permissions import (
    DEFAULT_POLICY,
    PermissionPolicy,
    describe_risk,
)
from ..core.prompts import ORCHESTRATOR_PROMPT, RESEARCH_PROMPT, date_section
from ..core.session import (
    CompactConfig,
    Session,
    SessionRestore,
    TurnOptions,
)
from ..core.session_store import (
    SavedSession,
    create_session_store,
    new_session_id,
    title_of,
)
from ..core.tool import ApprovalRequest, Tool, offload_large_results
from ..core.trace import (
    Tracer,
    create_tracer,
    format_trace,
    format_trace_summary,
    langfuse_exporter_from_env,
)
from ..core.types import Model
from ..core.usage import Usage, calc_cost, format_usage
from ..integrations.browser import BrowserBackend, create_chrome_browser
from ..integrations.mcp import McpHost, connect_mcp_servers, load_mcp_config
from ..integrations.search import SearchProvider, search_provider_from_env
from ..integrations.web import (
    ReviseResult,
    SourceRegistry,
    create_source_registry,
    format_references,
    format_source_line,
    format_verification,
    verify_citations,
)
from ..llm.failover import with_failover
from ..llm.providers import (
    Provider,
    create_alt_model,
    create_model,
    provider_from_env,
)
from ..llm.retry import RetryInfo, RetryOptions, classify_error, with_retry
from ..llm.trace import ensure_traced_model
from ..tools import create_tools
from ..tools.ask_user import ask_user as ask_user_tool
from ..tools.browser import BrowserToolsOptions, create_browser_tools
from ..tools.memory import create_memory_tools
from ..tools.plan import create_plan_board, create_plan_tool, format_plan
from ..tools.skills import (
    compose_system_prompt,
    create_skill_tools,
    load_agents_md,
    load_skills,
)
from ..tools.subagent import SubagentEvent, SubagentResult
from .commands import CommandHandler
from .config import (
    context_window_from_env,
    deep_checkpoint_from_env,
    deep_reserve_ms_from_env,
    deep_time_budget_ms_from_env,
    docs_dir_from_env,
    idempotency_file_from_env,
    mcp_config_from_env,
    price_of,
    skills_dir_from_env,
    trace_content_from_env,
    trace_from_env,
    workspace_dir_from_env,
)
from .deep_research import (
    DeepResearchEvent,
    PlanReview,
    ResearchPlan,
    deep_research,
    save_report,
)
from .research import research, unique_tools
from .render import (
    ERROR_HINTS,
    create_printer,
    describe_compact,
    format_tool_call,
    format_totals,
    retry_notice,
    summarize,
)

_UNSET = object()


def _create_docs_tools(docs_dir: Path, sources: SourceRegistry) -> list[Tool]:
    from ..rag.embeddings import create_openai_embedder, embedding_config_from_env
    from ..rag.hybrid import create_retriever
    from ..rag.indexer import index_directory
    from ..rag.vector_store import load_vector_store
    from ..tools.docs import DocsToolsOptions
    from ..tools.docs import create_docs_tools as make_docs_tools

    if not docs_dir.is_dir():
        raise RuntimeError(f"DOCS_DIR 指向的目录不存在：{docs_dir}")
    embedder = create_openai_embedder(embedding_config_from_env())
    index_file = docs_dir / ".rag" / "index.json"
    store = load_vector_store(index_file, embedder.name)
    stats = index_directory(docs_dir, store, embedder)
    if stats.added or stats.updated or stats.removed:
        store.save(index_file)
    return make_docs_tools(
        DocsToolsOptions(
            root=docs_dir,
            retriever=create_retriever(store, embedder),
            sources=sources,
        )
    )


def run_cli(
    input_stream: TextIO,
    output_stream: TextIO,
    workspace: str,
    provider: Provider | None = None,
    search: SearchProvider | None | object = _UNSET,
    mcp: McpHost | None = None,
    context_window: int | None = None,
    now: Callable[[], datetime] | None = None,
    memory_dir: str | Path | None = None,
    sessions_dir: str | Path | None = None,
    resume: str | None = None,
    browser: BrowserBackend | None = None,
    policy: PermissionPolicy | None = None,
    trace: bool = False,
    tracer: Tracer | None = None,
    trace_content: bool = False,
) -> Session:
    notice_lock = threading.Lock()

    def write(text: str) -> None:
        output_stream.write(text)
        output_stream.flush()

    export_warned = False

    def on_export_error(error: Exception) -> None:
        nonlocal export_warned
        if not export_warned:
            export_warned = True
            write(f"（导出 trace 失败：{error}）\n")

    if tracer is None and trace:
        tracer = create_tracer(
            exporter=langfuse_exporter_from_env(),
            on_export_error=on_export_error,
        )
    show_trace = trace and tracer is not None
    trace_mark = 0

    def show_new_trace() -> None:
        nonlocal trace_mark
        if not show_trace or tracer is None:
            return
        spans = tracer.finished[trace_mark:]
        trace_mark = len(tracer.finished)
        if not spans:
            return
        write(
            f"\n追踪：\n{format_trace(spans)}\n"
            f"{format_trace_summary(spans)}\n"
        )

    terminal = bool(getattr(input_stream, "isatty", lambda: False)())
    current_provider = provider or provider_from_env()
    resolved_search = (
        search_provider_from_env()
        if search is _UNSET
        else cast(SearchProvider | None, search)
    )
    docs_dir = docs_dir_from_env()
    sources = create_source_registry()
    guard = create_taint_guard(sources)
    docs_tools = _create_docs_tools(docs_dir, sources) if docs_dir is not None else []
    clock = now or (lambda: datetime.now().astimezone())
    workspace_path = Path(workspace)
    memory_path = (
        Path(memory_dir)
        if memory_dir is not None
        else workspace_path / ".delve" / "memory"
    )
    sessions_path = (
        Path(sessions_dir)
        if sessions_dir is not None
        else workspace_path / ".delve" / "sessions"
    )
    memory_store = create_memory_store(memory_path, clock)
    session_store = create_session_store(sessions_path)
    # skill 从 SKILLS_DIR 和工作目录的 .delve/skills/ 加载，前面的优先
    skills_root = skills_dir_from_env()
    skill_roots = [
        root
        for root in (skills_root, workspace_path / ".delve" / "skills")
        if root is not None
    ]
    loaded_skills = load_skills(skill_roots)
    skills = loaded_skills.skills
    for problem in loaded_skills.problems:
        write(f"（skill 没有加载：{problem}）\n")
    agents_md = load_agents_md(workspace_path)
    system_prompt = compose_system_prompt(
        RESEARCH_PROMPT, agents_md=agents_md, skills=skills
    )
    orchestrator_prompt = compose_system_prompt(
        ORCHESTRATOR_PROMPT, agents_md=agents_md, skills=skills
    )
    cost = 0.0
    priced_all = True
    last_answer = ""

    def ask(prompt: str) -> str | None:
        write(prompt)
        line = input_stream.readline()
        if line == "":
            return None
        text = line.removesuffix("\n").removesuffix("\r")
        if not terminal:
            write(f"{text}\n")
        return text

    def make_model(name: Provider) -> Model:
        def on_retry(info: RetryInfo) -> None:
            if tracer is not None:
                tracer.add_event(
                    "retry",
                    {
                        "attempt": info.attempt,
                        "delay_ms": info.delay_ms,
                        "kind": info.kind,
                        "partial": info.partial,
                    },
                )
            with notice_lock:
                write(retry_notice(info))

        def on_failover(info: FailoverInfo) -> None:
            target = info.to_name or "没有可用备用"
            if tracer is not None:
                tracer.add_event(
                    "failover",
                    {
                        "from": info.from_name,
                        "to": info.to_name or "",
                        "kind": info.kind,
                        "cooldown_ms": info.cooldown_ms,
                    },
                )
            with notice_lock:
                write(
                    f"\n（模型切换：{info.from_name} → {target}，"
                    f"{info.kind}，冷却 {info.cooldown_ms / 1000:g} 秒）\n"
                )

        retry_options = RetryOptions(
            max_retries=1,
            max_retry_after_ms=5_000,
            on_retry=on_retry,
        )
        primary = with_retry(create_model(name), retry_options)
        alt = create_alt_model()
        if alt is not None:
            model: Model = with_failover(
                [primary, with_retry(alt, retry_options)],
                on_failover=on_failover,
            )
        else:
            model = primary
        return ensure_traced_model(
            model, tracer, capture_content=trace_content
        )

    window = context_window if context_window is not None else context_window_from_env()
    deep_time_budget_ms = deep_time_budget_ms_from_env()
    deep_reserve_ms = deep_reserve_ms_from_env()
    deep_checkpoint_path = deep_checkpoint_from_env()
    resolved_policy = policy if policy is not None else DEFAULT_POLICY
    grants: set[str] = set()
    plan = create_plan_board()
    browser_tools = (
        create_browser_tools(
            BrowserToolsOptions(open=browser.open, sources=sources)
        )
        if browser is not None
        else None
    )
    # 太长的工具结果写进工作目录的 .context/results/，上下文里只放开头和文件的位置
    tools = offload_large_results(
        guard_tools(
            unique_tools(
                [
                    *create_tools(workspace, search=resolved_search, sources=sources),
                    *docs_tools,
                    *(browser_tools.tools if browser_tools is not None else []),
                    *create_memory_tools(memory_store),
                    create_plan_tool(plan),
                    *(create_skill_tools(skills) if skills else []),
                    ask_user_tool,
                    *(mcp.tools if mcp is not None else []),
                ]
            ),
            guard,
        ),
        workspace,
    )
    idempotency_path = idempotency_file_from_env()
    idempotency_store = (
        file_idempotency_store(idempotency_path)
        if idempotency_path is not None
        else memory_idempotency_store()
    )
    tools = idempotent(tools, idempotency_store)

    def make_session(
        model: Model, restore: SessionRestore | None = None
    ) -> Session:
        return Session(
            model,
            tools,
            system_prompt=system_prompt,
            budget=ContextBudget(context_window=window),
            compact=CompactConfig(threshold_tokens=math.floor(window * 0.6)),
            restore=restore,
            tracer=tracer,
        )

    initial_now = clock()
    session = make_session(make_model(current_provider))
    session_id = new_session_id(initial_now)
    created_at = format_timestamp(initial_now)

    def save_session(current: Session) -> None:
        try:
            session_store.save(
                SavedSession(
                    id=session_id,
                    title=title_of(current.messages),
                    model=current.model.name,
                    messages=current.messages,
                    usage=current.usage,
                    turns=current.turns,
                    created=created_at,
                    updated=format_timestamp(clock()),
                )
            )
        except Exception as error:
            write(f"（保存会话失败：{error}）\n")

    def start_new_session(model: Model) -> Session:
        nonlocal session_id, created_at
        new_session = make_session(model)
        current = clock()
        session_id = new_session_id(current)
        created_at = format_timestamp(current)
        return new_session

    def restore_session(session_ref: str, model: Model) -> Session:
        nonlocal session_id, created_at
        saved = session_store.load(session_ref)
        restored = make_session(
            model,
            SessionRestore(
                messages=saved.messages,
                usage=saved.usage,
                turns=saved.turns,
            ),
        )
        session_id = saved.id
        created_at = saved.created
        note = (
            f"，当时用的是 {saved.model}"
            if saved.model != model.name
            else ""
        )
        write(
            f"已恢复会话 {saved.id}：{saved.title}"
            f"（{saved.turns} 轮{note}）\n"
        )
        return restored

    def totals() -> str:
        return format_totals(
            handler.session.turns, handler.session.usage, cost, priced_all
        )

    handler = CommandHandler(
        session=session,
        sources=sources,
        mcp=mcp,
        provider=current_provider,
        write=write,
        make_model=make_model,
        totals=totals,
        memory=memory_store,
        plan=plan,
        skills=skills,
        sessions=session_store,
        new_session=start_new_session,
        resume_session=restore_session,
        current_session_id=lambda: session_id,
        research=lambda question: run_research(question),
        deep=lambda question: run_deep(question),
        verify=lambda: run_verify(),
        policy=resolved_policy,
        grants=grants,
    )

    def count_cost(usage: Usage) -> None:
        nonlocal cost, priced_all
        price = price_of(handler.provider)
        if price:
            cost += calc_cost(usage, price)
        else:
            priced_all = False

    approval_lock = threading.Lock()

    def confirm(request: ApprovalRequest) -> bool:
        with approval_lock:
            write(
                f"\n要执行 {request.tool} {summarize(request.input)}"
                f"（{describe_risk(request.risk)}）\n"
            )
            always = request.risk != "irreversible"
            answer = ask(
                "允许吗？(y 允许 / a 这次会话里都允许 / N 不允许) "
                if always
                else "允许吗？(y/N) "
            )
            reply = answer.strip().lower() if answer is not None else ""
            if always and reply == "a":
                grants.add(request.tool)
            return reply in ("y", "yes") or (always and reply == "a")

    def ask_user_prompt(
        question: str, options: list[str] | None = None
    ) -> str:
        with approval_lock:
            suffix = f"（{' / '.join(options)}）" if options else ""
            write(f"\n{question}{suffix}\n")
            answer = ask("你的回答 > ")
            return answer or ""

    def format_display_tool_call(call, tool_result) -> str:
        if call.function.name == "update_plan" and tool_result.outcome == "ok":
            lines = format_plan(plan.steps).splitlines()
            return "✓ 计划\n" + "\n".join(f"  {line}" for line in lines)
        return format_tool_call(call, tool_result)

    def sanitizing_stream(print_piece):
        pending = ""

        def push(piece: str) -> None:
            nonlocal pending
            pending += piece
            match = None
            for candidate in TRAILING_LINK.finditer(pending):
                match = candidate
            hold = match.start() if match is not None else len(pending)
            if hold == len(pending) and pending.endswith("!"):
                hold -= 1
            if len(pending) - hold > 2000:
                hold = len(pending)
            flush, pending = pending[:hold], pending[hold:]
            if flush:
                cleaned = sanitize_answer(flush, sources).text
                if cleaned:
                    print_piece("text", cleaned)

        def finish() -> None:
            nonlocal pending
            if pending:
                cleaned = sanitize_answer(pending, sources).text
                pending = ""
                if cleaned:
                    print_piece("text", cleaned)

        return push, finish

    def run_turn(text: str) -> None:
        nonlocal last_answer
        print_piece = create_printer(write)
        push_text, finish_text = sanitizing_stream(print_piece)
        current_session = handler.session
        guard.trust_text(text)

        def on_tool_call(call, tool_result) -> None:
            print_piece("tool", format_display_tool_call(call, tool_result))

        try:
            remembered = memory_section(memory_store)
            dynamic = [date_section(clock())]
            if remembered is not None:
                dynamic.append(remembered)
            result = current_session.send(
                text,
                TurnOptions(
                    on_reasoning=lambda piece: print_piece("thinking", piece),
                    on_text=push_text,
                    on_tool_call=on_tool_call,
                    on_usage=count_cost,
                    confirm=confirm,
                    policy=resolved_policy,
                    grants=grants,
                    ask=ask_user_prompt,
                    dynamic=dynamic,
                    on_compact=lambda info: write(f"{describe_compact(info)}\n\n"),
                ),
            )
            finish_text()
            last_answer = sanitize_answer(result.answer, sources).text
            references = format_references(last_answer, sources)
            if references.cited:
                lines = "\n".join(
                    format_source_line(source) for source in references.cited
                )
                write(f"\n\n来源：\n{lines}")
            if references.unknown:
                ids = "".join(f"[{source_id}]" for source_id in references.unknown)
                write(f"\n\n（注意：回答里的 {ids} 不是查到过的来源）")
            if result.outcome != "ok":
                write(f"\n\n（{describe_status(result)}）")
            write(
                f"\n\n本轮：{format_usage(result.usage, price_of(handler.provider))}\n"
            )
            save_session(current_session)
        except KeyboardInterrupt:
            write("\n（已中断，这一轮不会记进对话历史）\n")
        except Exception as error:
            hint = ERROR_HINTS.get(classify_error(error).kind)
            suffix = f"。{hint}" if hint else ""
            write(f"\n（出错了：{error}{suffix}）\n")
        finally:
            show_new_trace()

    def run_research(text: str) -> None:
        nonlocal last_answer
        use_subagents = False
        question = text.strip()
        if question.startswith("--subagents"):
            rest = question[len("--subagents"):]
            if not rest or rest[0].isspace():
                use_subagents = True
                question = rest.strip()
        if not question:
            write("用法：/research [--subagents] <问题>\n")
            return
        print_piece = create_printer(write)
        push_text, finish_text = sanitizing_stream(print_piece)
        streamed = False
        subagent_lock = threading.Lock()

        def on_text(piece: str) -> None:
            nonlocal streamed
            streamed = True
            push_text(piece)

        def on_subagent(event: SubagentEvent) -> None:
            if event.type == "start":
                line = f"↳ 子 Agent {event.index + 1}：{event.task.question}"
            elif event.result is not None:
                line = (
                    f"↳ 子 Agent {event.index + 1} 完成"
                    f"（{event.result.steps} 步，{event.result.tool_calls} 次工具调用）"
                )
            else:
                line = f"↳ 子 Agent {event.index + 1} 完成"
            with subagent_lock:
                write(f"{line}\n")

        try:
            outcome = research(
                question,
                model=handler.session.model,
                tools=tools,
                sources=sources,
                memory=memory_store,
                now=clock,
                on_reasoning=lambda piece: print_piece("thinking", piece),
                on_text=on_text,
                on_tool_call=lambda call, tool_result: print_piece(
                    "tool", format_display_tool_call(call, tool_result)
                ),
                confirm=confirm,
                policy=resolved_policy,
                grants=grants,
                ask=ask_user_prompt,
                subagents=use_subagents,
                on_subagent=on_subagent if use_subagents else None,
                system_prompt=orchestrator_prompt if use_subagents else system_prompt,
                tracer=tracer,
                guard=guard,
            )
            finish_text()
            if not streamed and outcome.answer:
                print_piece("text", outcome.answer)
            last_answer = outcome.answer
            if outcome.report.cited:
                lines = "\n".join(
                    format_source_line(source)
                    for source in outcome.report.cited
                )
                write(f"\n\n来源：\n{lines}")
            if not outcome.report.ok:
                write(
                    f"\n\n（引用检查：{'；'.join(outcome.report.problems)}）"
                )
            if outcome.result.outcome != "ok":
                write(f"\n\n（{describe_status(outcome.result)}）")
            price = price_of(handler.provider)
            if outcome.subagents:
                write(
                    "\n\n本次研究：\n"
                    f"主 Agent：{format_usage(outcome.usage.main, price)}\n"
                    f"子 Agent：{format_usage(outcome.usage.subagents, price)}\n"
                    f"合计：{format_usage(outcome.usage.total, price)}\n"
                )
            else:
                write(f"\n\n本次研究：{format_usage(outcome.usage.main, price)}\n")
        except KeyboardInterrupt:
            write("\n（已中断，这次研究不会记进对话历史）\n")
        except Exception as error:
            hint = ERROR_HINTS.get(classify_error(error).kind)
            suffix = f"。{hint}" if hint else ""
            write(f"\n（出错了：{error}{suffix}）\n")
        finally:
            show_new_trace()

    def run_deep(question: str) -> None:
        write_lock = threading.Lock()

        def review(plan: ResearchPlan) -> PlanReview:
            note = "（没能拆分，直接研究整个问题）" if plan.fallback else ""
            lines = "\n".join(
                f"{index}. {item}"
                for index, item in enumerate(plan.subquestions, start=1)
            )
            with write_lock:
                write(f"\n计划{note}：\n{lines}\n")
                answer = ask(
                    "回车开始；输入新的子问题（用 ; 分隔）修改；输入 n 取消 > "
                )
            if answer is None:
                return PlanReview(action="cancel")
            text = answer.strip()
            if text == "":
                return PlanReview(action="approve")
            if text.lower() == "n":
                return PlanReview(action="cancel")
            return PlanReview(
                action="edit", subquestions=re.split(r"[;；]", text)
            )

        def on_event(event: DeepResearchEvent) -> None:
            if event.type == "investigate":
                line = (
                    f"开始调研 {len(event.subquestions or [])} 个子问题……\n"
                )
            elif event.type == "subagent" and isinstance(
                event.result, SubagentResult
            ):
                result = event.result
                index = event.index if event.index is not None else 0
                status = (
                    "查完了"
                    if result.status == "completed"
                    else f"没有查完（{result.status}）"
                )
                line = (
                    f"↳ 子问题 {index + 1}：{status}"
                    f"（{result.tool_calls} 次工具调用）\n"
                )
            elif event.type == "report":
                line = "写报告……\n"
            elif event.type == "verify" and isinstance(
                event.result, ReviseResult
            ):
                result = event.result
                problems = (
                    len(result.reports[0].problems)
                    if result.reports
                    else 0
                )
                rounds = f"，改了 {result.rounds} 轮" if result.rounds else ""
                line = f"核查引用：{problems} 处问题{rounds}\n"
            else:
                return
            with write_lock:
                write(line)

        try:
            checkpoint = (
                open_checkpoint(deep_checkpoint_path)
                if deep_checkpoint_path is not None
                else None
            )
            result = deep_research(
                question,
                model=handler.session.model,
                tools=tools,
                sources=sources,
                review=review,
                on_event=on_event,
                now=clock,
                tracer=tracer,
                time_budget_ms=deep_time_budget_ms,
                reserve_ms=deep_reserve_ms,
                checkpoint=checkpoint,
                guard=guard,
            )
            if result.status == "cancelled":
                write("已取消\n")
                return
            count_cost(result.usage.total)
            path = save_report(workspace_path, question, result.text, clock())
            write(f"\n{result.text}\n")
            for item in result.degraded:
                write(f"（降级：{item}）\n")
            if not result.citations.ok:
                write(
                    f"\n（引用检查：{'；'.join(result.citations.problems)}）\n"
                )
            write(
                f"\n报告已保存：{path}\n"
                f"本次：{format_usage(result.usage.total, price_of(handler.provider))}\n"
            )
        except KeyboardInterrupt:
            write("\n（已中断，这次研究不会记进对话历史）\n")
        except Exception as error:
            hint = ERROR_HINTS.get(classify_error(error).kind)
            suffix = f"。{hint}" if hint else ""
            write(f"\n（出错了：{error}{suffix}）\n")
        finally:
            show_new_trace()

    def run_verify() -> None:
        if not last_answer:
            write("还没有可以核查的回答\n")
            return
        write("核查中……\n")
        try:
            if tracer is None:
                report = verify_citations(
                    last_answer, sources, model=handler.session.model
                )
            else:
                with tracer.span(
                    "invoke_agent verify",
                    {
                        "gen_ai.operation.name": "invoke_agent",
                        "gen_ai.agent.name": "verify",
                        "delve.verify.answer_chars": len(last_answer),
                    },
                ) as active:
                    report = verify_citations(
                        last_answer,
                        sources,
                        model=handler.session.model,
                        tracer=tracer,
                    )
                    active.set_attributes(
                        {
                            "delve.verify.claim_count": len(report.checks),
                            "delve.verify.problem_count": len(
                                report.problems
                            ),
                            "delve.verify.ok": report.ok,
                            "gen_ai.usage.input_tokens": (
                                report.usage.input_tokens
                            ),
                            "gen_ai.usage.output_tokens": (
                                report.usage.output_tokens
                            ),
                        }
                    )
                    active.mark_ok()
            count_cost(report.usage)
            write(f"{format_verification(report)}\n")
        except Exception as error:
            write(f"核查失败：{error}\n")
        finally:
            show_new_trace()

    search_info = (
        f"搜索 {resolved_search.name}"
        if resolved_search
        else "没有配置搜索（见 .env.example 的 SEARCH_PROVIDER）"
    )
    docs_info = f" · 文档 {docs_dir}" if docs_dir is not None else ""
    browser_info = " · 浏览器 本机 Chrome" if browser is not None else ""
    trace_info = " · 追踪" if show_trace else ""
    write(
        f"delve · {handler.session.model.name} · {search_info}{docs_info}{browser_info}{trace_info} · 工作目录 {workspace}\n"
        "输入 /help 查看命令\n"
    )
    if mcp is not None and mcp.servers:
        ok = sum(1 for server in mcp.servers if server.status == "connected")
        hint = "（用 /mcp 查看原因）" if ok < len(mcp.servers) else ""
        write(
            f"MCP 服务器：连上了 {ok}/{len(mcp.servers)} 个，共 {len(mcp.tools)} 个工具{hint}\n"
        )
    if resume:
        try:
            handler.session = restore_session(resume, handler.session.model)
        except Exception as error:
            write(f"恢复失败：{error}。开始新的对话\n")
    try:
        while True:
            try:
                line = ask("\n你 > ")
            except KeyboardInterrupt:
                break
            if line is None:
                break
            text = line.strip()
            if not text:
                continue
            if text.startswith("/"):
                action = handler.handle(text)
                if action == "exit":
                    break
                if action == "compact":
                    try:
                        info = handler.session.compact(force=True)
                        write(
                            f"{describe_compact(info)}\n"
                            if info is not None
                            else "对话还很短，不用压缩\n"
                        )
                    except KeyboardInterrupt:
                        write("\n（已中断）\n")
                    except Exception as error:
                        write(f"压缩失败：{error}\n")
                    finally:
                        show_new_trace()
                continue
            run_turn(text)
    finally:
        if tracer is not None:
            tracer.flush()
        if browser_tools is not None:
            try:
                browser_tools.close()
            except Exception:
                pass
    write(f"\n再见！{totals()}\n")
    return handler.session


def _resume_from_args(argv: list[str]) -> str | None:
    if "--resume" not in argv:
        return None
    index = argv.index("--resume")
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def _trace_from_args(argv: list[str]) -> bool:
    return "--trace" in argv


def main() -> None:
    load_dotenv()
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    workspace = workspace_dir_from_env()
    workspace.mkdir(parents=True, exist_ok=True)
    config = load_mcp_config(mcp_config_from_env())
    connection = connect_mcp_servers(config) if config is not None else None
    mcp = connection.value if connection is not None else None
    browser = create_chrome_browser()
    try:
        run_cli(
            sys.stdin,
            sys.stdout,
            str(workspace),
            mcp=mcp,
            browser=browser,
            resume=_resume_from_args(sys.argv[1:]),
            trace=_trace_from_args(sys.argv[1:]) or trace_from_env(),
            trace_content=trace_content_from_env(),
        )
    finally:
        browser.close()
        if mcp is not None:
            mcp.close()
