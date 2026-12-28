import json
import math
import re
import threading
from dataclasses import dataclass
from typing import Literal

from ...core.parallel import Rejected, map_limit
from ...core.trace import ActiveSpan, Attributes, Tracer
from ...core.types import ChatRequest, Model, SystemMessage, UserMessage
from ...core.usage import Usage, add_usage, empty_usage
from .references import cited_ids, split_sentences
from .sources import Source, SourceRegistry

VERDICTS = ("supported", "partial", "unsupported")
Verdict = Literal["supported", "partial", "unsupported", "unverifiable"]
Method = Literal["numbers", "judge", "none"]


@dataclass
class Claim:
    sentence: str
    ids: list[int]


@dataclass
class ClaimCheck:
    claim: Claim
    verdict: Verdict
    reason: str
    method: Method
    quote: str | None = None


@dataclass
class VerificationReport:
    checks: list[ClaimCheck]
    problems: list[ClaimCheck]
    ok: bool
    usage: Usage


@dataclass
class ParsedVerdict:
    verdict: Literal["supported", "partial", "unsupported"]
    quote: str
    reason: str


@dataclass
class JudgeResult:
    check: ClaimCheck
    usage: Usage


@dataclass
class ReviseResult:
    answer: str
    reports: list[VerificationReport]
    rounds: int
    stopped: Literal["verified", "max_rounds", "no_improvement"]
    usage: Usage


@dataclass
class VerifyConfig:
    judge: Model | None = None
    max_rounds: int = 2
    concurrency: int = 3
    max_chars: int = 4000


JUDGE_PROMPT = """你负责核查一句话是不是真的出自它引用的来源。用户消息里有这句话和来源的内容。
只输出 JSON，格式是 {"verdict": "supported", "quote": "……", "reason": "……"}，不要别的文字。
- verdict 是 supported、partial、unsupported 之一。supported：来源里明确写了这个意思，数字、日期、名称都对得上；partial：来源只支撑了一部分，或者这句话说得比来源更绝对；unsupported：来源里没有这个意思，或者和来源矛盾
- quote 是来源里支撑这句话的原文，要逐字复制，不要改写；unsupported 时写空字符串
- reason 用一句话说明
- 只根据给出的来源判断，不要用你自己知道的知识"""

REVISE_PROMPT = """你是研究助手。你之前的回答里，有几句话和引用的来源对不上，用户消息里列出了这些句子、核查的结果和来源的内容。
改写你的回答：
- 对不上的句子：按来源改正；来源里没有的，删掉；来源只支撑一部分的，改得和来源一致
- 其他句子和引用编号保持不变，不要加入来源里没有的内容
- 只输出改好的回答，不要解释你改了什么"""

MARKS: dict[Verdict, str] = {
    "supported": "✓",
    "partial": "~",
    "unsupported": "✗",
    "unverifiable": "?",
}


def extract_claims(answer: str) -> list[Claim]:
    claims: list[Claim] = []
    for sentence in split_sentences(answer):
        ids = cited_ids(sentence)
        if ids:
            claims.append(Claim(sentence=sentence, ids=ids))
    return claims


def numbers_in(text: str) -> list[str]:
    plain = re.sub(r"\[\d+(?:\s*[,，]\s*\d+)*\]", "", text)
    return list(dict.fromkeys(re.findall(r"\d+(?:\.\d+)?", plain)))


def contains_number(text: str, number: str) -> bool:
    escaped = re.escape(number)
    return re.search(rf"(?<![\d.]){escaped}(?![\d]|\.\d)", text) is not None


def missing_numbers(claim: Claim, sources: list[Source]) -> list[str]:
    text = "\n".join(source.content or "" for source in sources)
    return [
        number
        for number in numbers_in(claim.sentence)
        if not contains_number(text, number)
    ]


def parse_verdict(text: str) -> ParsedVerdict | None:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        verdict = data.get("verdict")
        if verdict not in VERDICTS:
            return None
        quote = data.get("quote")
        reason = data.get("reason")
        return ParsedVerdict(
            verdict=verdict,
            quote=quote if isinstance(quote, str) else "",
            reason=reason if isinstance(reason, str) else "",
        )
    except (json.JSONDecodeError, AttributeError, TypeError):
        return None


def format_excerpts(sources: list[Source], max_chars: int = 4000) -> str:
    parts: list[str] = []
    for source in sources:
        content = source.content or ""
        text = (
            f"{content[:max_chars]}……（后面省略）"
            if len(content) > max_chars
            else content
        )
        parts.append(f"[{source.id}] {source.title or source.url}\n{text}")
    return "\n\n".join(parts)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def judge_claim(
    claim: Claim,
    sources: list[Source],
    model: Model,
    *,
    max_chars: int = 4000,
) -> JudgeResult:
    response = model.chat(
        ChatRequest(
            messages=[
                SystemMessage(content=JUDGE_PROMPT),
                UserMessage(
                    content=(
                        f"要核查的句子：{claim.sentence}\n\n"
                        f"来源：\n\n{format_excerpts(sources, max_chars)}"
                    )
                ),
            ]
        )
    )
    usage = response.usage
    parsed = parse_verdict(response.message.content or "")
    if parsed is None:
        return JudgeResult(
            check=ClaimCheck(
                claim=claim,
                verdict="unverifiable",
                reason="评审的输出解析不了",
                method="judge",
            ),
            usage=usage,
        )
    verdict, quote, reason = parsed.verdict, parsed.quote, parsed.reason
    if verdict != "unsupported":
        found = bool(quote.strip()) and any(
            _squash(quote) in _squash(source.content or "")
            for source in sources
        )
        if not found:
            why = (
                f"评审给的原文在来源里找不到：「{quote}」"
                if quote.strip()
                else "评审说有来源支撑，但没有给出原文"
            )
            return JudgeResult(
                check=ClaimCheck(
                    claim=claim,
                    verdict="unsupported",
                    reason=why,
                    method="judge",
                    quote=quote,
                ),
                usage=usage,
            )
    return JudgeResult(
        check=ClaimCheck(
            claim=claim,
            verdict=verdict,
            reason=reason,
            method="judge",
            quote=quote or None,
        ),
        usage=usage,
    )


def _claim_check(
    claim: Claim,
    sources: SourceRegistry,
    model: Model,
    max_chars: int,
) -> tuple[ClaimCheck, Usage | None]:
    readable: list[Source] = []
    for source_id in claim.ids:
        source = sources.get(source_id)
        if source is not None and source.content:
            readable.append(source)
    if not readable:
        return (
            ClaimCheck(
                claim=claim,
                verdict="unverifiable",
                reason="引用的来源没有可以对照的内容",
                method="none",
            ),
            None,
        )
    missing = missing_numbers(claim, readable)
    if missing:
        return (
            ClaimCheck(
                claim=claim,
                verdict="unsupported",
                reason=f"来源里没有这些数字：{'、'.join(missing)}",
                method="numbers",
            ),
            None,
        )
    result = judge_claim(claim, readable, model, max_chars=max_chars)
    return result.check, result.usage


def _finish_claim_span(active: ActiveSpan, check: ClaimCheck) -> None:
    active.set_attributes(
        {
            "delve.verify.verdict": check.verdict,
            "delve.verify.method": check.method,
            "delve.verify.has_quote": bool(check.quote),
        }
    )
    if check.verdict == "unsupported":
        active.add_event(
            "unsupported",
            {"reason": check.reason[:300], "method": check.method},
        )
    active.mark_ok()


def verify_citations(
    answer: str,
    sources: SourceRegistry,
    *,
    model: Model,
    concurrency: int = 3,
    max_chars: int = 4000,
    signal: threading.Event | None = None,
    tracer: Tracer | None = None,
    trace_name: str = "verify_citations",
) -> VerificationReport:
    claims = extract_claims(answer)
    attributes: Attributes = {
        "delve.verify.claim_count": len(claims),
        "delve.verify.concurrency": concurrency,
        "delve.verify.answer_chars": len(answer),
        "gen_ai.operation.name": "verify_citations",
    }
    if tracer is None:
        return _verify_citations(
            claims,
            sources,
            model=model,
            concurrency=concurrency,
            max_chars=max_chars,
            signal=signal,
            tracer=None,
        )
    with tracer.span(trace_name, attributes) as active:
        report = _verify_citations(
            claims,
            sources,
            model=model,
            concurrency=concurrency,
            max_chars=max_chars,
            signal=signal,
            tracer=tracer,
        )
        active.set_attributes(
            {
                "delve.verify.problem_count": len(report.problems),
                "delve.verify.ok": report.ok,
                "gen_ai.usage.input_tokens": report.usage.input_tokens,
                "gen_ai.usage.output_tokens": report.usage.output_tokens,
            }
        )
        active.mark_ok()
        return report


def _verify_citations(
    claims: list[Claim],
    sources: SourceRegistry,
    *,
    model: Model,
    concurrency: int,
    max_chars: int,
    signal: threading.Event | None,
    tracer: Tracer | None,
) -> VerificationReport:
    def check_one(
        claim: Claim, index: int
    ) -> tuple[ClaimCheck, Usage | None]:
        if tracer is None:
            return _claim_check(claim, sources, model, max_chars)
        attributes: Attributes = {
            "delve.verify.claim_index": index + 1,
            "delve.verify.cited_ids": ",".join(str(item) for item in claim.ids),
            "delve.verify.sentence_chars": len(claim.sentence),
        }
        with tracer.span(
            f"verify_claim {index + 1}", attributes
        ) as active:
            check, check_usage = _claim_check(
                claim, sources, model, max_chars
            )
            _finish_claim_span(active, check)
            return check, check_usage

    settled = map_limit(claims, concurrency, check_one, signal)
    usage = empty_usage()
    checks: list[ClaimCheck] = []
    for index, item in enumerate(settled):
        if isinstance(item, Rejected):
            checks.append(
                ClaimCheck(
                    claim=claims[index],
                    verdict="unverifiable",
                    reason=f"核查出错：{item.reason}",
                    method="none",
                )
            )
            continue
        check, check_usage = item.value
        if check_usage is not None:
            usage = add_usage(usage, check_usage)
        checks.append(check)
    problems = [
        check
        for check in checks
        if check.verdict in ("partial", "unsupported")
    ]
    return VerificationReport(
        checks=checks,
        problems=problems,
        ok=not problems,
        usage=usage,
    )


def format_verification(report: VerificationReport) -> str:
    if not report.checks:
        return "回答里没有带引用的句子，没有可以核查的"
    lines = [
        f"{MARKS[check.verdict]} {check.claim.sentence}"
        + (
            ""
            if check.verdict == "supported"
            else f"（{check.reason}）"
        )
        for check in report.checks
    ]
    supported = sum(
        1 for check in report.checks if check.verdict == "supported"
    )
    lines.append(
        f"核查了 {len(report.checks)} 句，{supported} 句有来源支撑"
    )
    return "\n".join(lines)


def describe_problems(
    question: str,
    answer: str,
    report: VerificationReport,
    sources: SourceRegistry,
) -> str:
    problems = "\n".join(
        f"- 「{check.claim.sentence}」：{check.reason}"
        for check in report.problems
    )
    ids = list(
        dict.fromkeys(
            source_id
            for check in report.problems
            for source_id in check.claim.ids
        )
    )
    cited = [
        source
        for source_id in ids
        if (source := sources.get(source_id)) is not None and source.content
    ]
    return (
        f"问题：{question}\n\n"
        f"你之前的回答：\n{answer}\n\n"
        f"核查发现的问题：\n{problems}\n\n"
        f"这些句子引用的来源：\n\n{format_excerpts(cited)}"
    )


def revise_until_supported(
    question: str,
    answer: str,
    sources: SourceRegistry,
    *,
    model: Model,
    judge: Model | None = None,
    max_rounds: int = 2,
    concurrency: int = 3,
    max_chars: int = 4000,
    signal: threading.Event | None = None,
    tracer: Tracer | None = None,
    trace_name: str = "research.verify",
) -> ReviseResult:
    if tracer is None:
        return _revise_until_supported(
            question,
            answer,
            sources,
            model=model,
            judge=judge,
            max_rounds=max_rounds,
            concurrency=concurrency,
            max_chars=max_chars,
            signal=signal,
            tracer=None,
        )
    attributes: Attributes = {
        "gen_ai.operation.name": "revise_until_supported",
        "delve.verify.max_rounds": max_rounds,
        "delve.verify.answer_chars": len(answer),
    }
    with tracer.span(trace_name, attributes) as active:
        result = _revise_until_supported(
            question,
            answer,
            sources,
            model=model,
            judge=judge,
            max_rounds=max_rounds,
            concurrency=concurrency,
            max_chars=max_chars,
            signal=signal,
            tracer=tracer,
        )
        active.set_attributes(
            {
                "delve.verify.rounds": result.rounds,
                "delve.verify.stopped": result.stopped,
                "delve.verify.final_answer_chars": len(result.answer),
                "delve.verify.round_count": len(result.reports),
                "delve.verify.problem_count": (
                    len(result.reports[-1].problems)
                    if result.reports
                    else 0
                ),
                "gen_ai.usage.input_tokens": result.usage.input_tokens,
                "gen_ai.usage.output_tokens": result.usage.output_tokens,
            }
        )
        active.mark_ok()
        return result


def _revise_until_supported(
    question: str,
    answer: str,
    sources: SourceRegistry,
    *,
    model: Model,
    judge: Model | None,
    max_rounds: int,
    concurrency: int,
    max_chars: int,
    signal: threading.Event | None,
    tracer: Tracer | None,
) -> ReviseResult:
    judge_model = judge or model
    reports: list[VerificationReport] = []
    usage = empty_usage()
    best_answer = answer
    best_problems = math.inf
    current = answer
    stopped: Literal["verified", "max_rounds", "no_improvement"]
    while True:
        report = verify_citations(
            current,
            sources,
            model=judge_model,
            concurrency=concurrency,
            max_chars=max_chars,
            signal=signal,
            tracer=tracer,
        )
        reports.append(report)
        usage = add_usage(usage, report.usage)
        if tracer is not None:
            tracer.add_event(
                "verify_round",
                {
                    "round": len(reports),
                    "problems": len(report.problems),
                    "ok": report.ok,
                },
            )
        if len(report.problems) >= best_problems:
            stopped = "no_improvement"
            break
        best_answer = current
        best_problems = len(report.problems)
        if report.ok:
            stopped = "verified"
            break
        if len(reports) > max_rounds:
            stopped = "max_rounds"
            break
        prompt = describe_problems(question, current, report, sources)
        if tracer is None:
            revised = model.chat(
                ChatRequest(
                    messages=[
                        SystemMessage(content=REVISE_PROMPT),
                        UserMessage(content=prompt),
                    ]
                )
            )
            revise_usage = revised.usage
            revised_text = revised.message.content or ""
        else:
            with tracer.span(
                "revise_answer",
                {
                    "delve.verify.round": len(reports),
                    "delve.verify.prompt_chars": len(prompt),
                },
            ) as active:
                revised = model.chat(
                    ChatRequest(
                        messages=[
                            SystemMessage(content=REVISE_PROMPT),
                            UserMessage(content=prompt),
                        ]
                    )
                )
                revise_usage = revised.usage
                revised_text = revised.message.content or ""
                active.set_attributes(
                    {
                        "delve.verify.revised_chars": len(revised_text),
                        "gen_ai.usage.input_tokens": revise_usage.input_tokens,
                        "gen_ai.usage.output_tokens": revise_usage.output_tokens,
                    }
                )
                active.mark_ok()
        usage = add_usage(usage, revise_usage)
        current = revised_text
    return ReviseResult(
        answer=best_answer,
        reports=reports,
        rounds=len(reports) - 1,
        stopped=stopped,
        usage=usage,
    )
