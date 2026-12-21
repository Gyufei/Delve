import re
from dataclasses import dataclass


@dataclass
class Retention:
    ratio: float
    kept: list[str]
    lost: list[str]


def fact_retention(text: str, facts: list[str]) -> Retention:
    """检查关键事实还在不在；比较时去掉空白、不区分大小写"""
    def normalize(value: str) -> str:
        return re.sub(r"\s+", "", value).lower()

    haystack = normalize(text)
    kept = [fact for fact in facts if normalize(fact) in haystack]
    lost = [fact for fact in facts if fact not in kept]
    return Retention(
        ratio=len(kept) / len(facts) if facts else 1.0,
        kept=kept,
        lost=lost,
    )
