import json
from dataclasses import dataclass
from typing import Any, Protocol


from ..core.types import ChatRequest, Model, SystemMessage, UserMessage
from .vector_store import SearchHit

RERANK_PROMPT = """你负责给检索结果排序。用户会给出一个问题和几段编号的资料。
按照每段资料对回答这个问题有多大帮助，从最有帮助到最没帮助排序，只输出 JSON，比如 {"ranking":[3,1,2]}。
完全无关的资料不要放进 ranking。"""


class Reranker(Protocol):
    def rerank(
        self, query: str, hits: list[SearchHit], top_n: int
    ) -> list[SearchHit]: ...


def extract_json(text: str) -> Any:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("回复里没有 JSON")
    return json.loads(text[start : end + 1])


def apply_ranking(
    hits: list[SearchHit], reply: str, top_n: int
) -> list[SearchHit]:
    try:
        ranking = extract_json(reply).get("ranking")
    except (ValueError, AttributeError):
        return hits[:top_n]
    if not isinstance(ranking, list):
        return hits[:top_n]
    seen: set[int] = set()
    result: list[SearchHit] = []
    for number in ranking:
        if (
            not isinstance(number, int)
            or isinstance(number, bool)
            or number < 1
            or number > len(hits)
            or number in seen
        ):
            continue
        seen.add(number)
        result.append(hits[number - 1])
    return result[:top_n]


class LLMReranker:
    def __init__(self, model: Model) -> None:
        self.model = model

    def rerank(
        self, query: str, hits: list[SearchHit], top_n: int
    ) -> list[SearchHit]:
        if len(hits) <= 1:
            return hits[:top_n]
        passages = "\n\n".join(
            f"[{index}] {hit.chunk.heading}\n{hit.chunk.text[:600]}"
            for index, hit in enumerate(hits, start=1)
        )
        result = self.model.chat(
            ChatRequest(
                messages=[
                    SystemMessage(content=RERANK_PROMPT),
                    UserMessage(content=f"问题：{query}\n\n资料：\n{passages}"),
                ],
                temperature=0,
            )
        )
        return apply_ranking(hits, result.message.content or "", top_n)


def create_llm_reranker(model: Model) -> Reranker:
    return LLMReranker(model)
