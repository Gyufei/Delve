from delve.core.types import ChatRequest, Model, SystemMessage, UserMessage
from delve.rag.hybrid import Retriever, SearchMode, reciprocal_rank_fusion
from delve.rag.rerank import extract_json
from delve.rag.vector_store import SearchHit

REWRITE_PROMPT = """把用户的问题改写成适合在技术文档里检索的查询。
- 写出 2 到 3 个查询，用文档里可能出现的说法，比如把「半夜出事」改成「故障 应急 回滚」
- 有指代的（它、这个）要换成具体的名字；一个问题问了几件事，就拆成几个查询
只输出 JSON，比如 {"queries":["查询一","查询二"]}"""


def rewrite_query(model: Model, question: str) -> list[str]:
    try:
        result = model.chat(
            ChatRequest(
                messages=[
                    SystemMessage(content=REWRITE_PROMPT),
                    UserMessage(content=question),
                ],
                temperature=0,
            )
        )
        payload = extract_json(result.message.content or "")
        queries = payload.get("queries") if isinstance(payload, dict) else None
        extra = (
            [item.strip() for item in queries if isinstance(item, str) and item.strip()]
            if isinstance(queries, list)
            else []
        )
        return list(dict.fromkeys([question, *extra]))[:4]
    except Exception:
        return [question]


def multi_query_search(
    retriever: Retriever,
    queries: list[str],
    *,
    mode: SearchMode | None = None,
    k: int = 5,
) -> list[SearchHit]:
    rankings: list[list[SearchHit]] = []
    for query in queries:
        if mode is None:
            rankings.append(retriever.search(query, k=k * 2))
        else:
            rankings.append(retriever.search(query, mode=mode, k=k * 2))
    return reciprocal_rank_fusion(rankings)[:k]
