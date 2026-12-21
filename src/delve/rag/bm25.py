import logging
import math
import re
from dataclasses import dataclass

import jieba

from .chunk import Chunk, embedding_text
from .vector_store import SearchHit

jieba.setLogLevel(logging.ERROR)

# 英文单词、编号和配置项交给正则整块保留，中文部分交给 jieba 分词。
_ASCII_TOKEN = re.compile(r"[a-z0-9_]+(?:[._-][a-z0-9_]+)*")


def _cut_chinese(text: str) -> list[str]:
    return [
        token
        for token in jieba.lcut(text)
        if token.strip() and any(char.isalnum() for char in token)
    ]


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens: list[str] = []
    position = 0
    for match in _ASCII_TOKEN.finditer(lowered):
        tokens.extend(_cut_chinese(lowered[position : match.start()]))
        tokens.append(match.group(0))
        position = match.end()
    tokens.extend(_cut_chinese(lowered[position:]))
    return tokens


@dataclass
class BM25Options:
    k1: float = 1.2
    b: float = 0.75


@dataclass
class _Document:
    chunk: Chunk
    term_frequencies: dict[str, int]
    length: int


class BM25Index:
    def __init__(self, chunks: list[Chunk], options: BM25Options | None = None) -> None:
        options = options or BM25Options()
        self.k1 = options.k1
        self.b = options.b
        self._documents: list[_Document] = []
        document_frequency: dict[str, int] = {}
        for chunk in chunks:
            tokens = tokenize(embedding_text(chunk))
            frequencies: dict[str, int] = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            self._documents.append(
                _Document(chunk=chunk, term_frequencies=frequencies, length=len(tokens))
            )
            for token in frequencies:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        self._document_frequency = document_frequency
        self._count = len(self._documents)
        total_length = sum(document.length for document in self._documents)
        self._average_length = total_length / (self._count or 1)

    @property
    def size(self) -> int:
        return self._count

    def _idf(self, token: str) -> float:
        frequency = self._document_frequency.get(token, 0)
        return math.log(
            1 + (self._count - frequency + 0.5) / (frequency + 0.5)
        )

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        terms = dict.fromkeys(tokenize(query))
        hits: list[SearchHit] = []
        for document in self._documents:
            score = 0.0
            for term in terms:
                frequency = document.term_frequencies.get(term)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1
                    - self.b
                    + self.b * document.length / (self._average_length or 1)
                )
                score += (
                    self._idf(term) * frequency * (self.k1 + 1) / denominator
                )
            if score > 0:
                hits.append(SearchHit(chunk=document.chunk, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]


def create_bm25_index(
    chunks: list[Chunk], options: BM25Options | None = None
) -> BM25Index:
    return BM25Index(chunks, options)
