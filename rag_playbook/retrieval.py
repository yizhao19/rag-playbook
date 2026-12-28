"""混合召回：BM25 关键词检索 + 哈希向量余弦相似度，用 RRF 融合两路排名。

哈希嵌入是零依赖占位实现，只保证接口与流程可运行；
生产环境把 embed() 换成 ONNX 本地模型或嵌入 API 即可，其余代码不变。
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """英文按词、中文按字切分，兼顾中英文混合语料。"""
    return _TOKEN_RE.findall(text.lower())


def embed(text: str, dim: int = 256) -> list[float]:
    """哈希嵌入占位实现：token 哈希到固定维度并做 L2 归一化。"""
    vec = [0.0] * dim
    for token in tokenize(text):
        digest = hashlib.md5(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self._tokens = [tokenize(c.text) for c in chunks]
        self._vectors = [embed(c.text) for c in chunks]
        self._avg_len = (sum(len(t) for t in self._tokens) / len(self._tokens)) if chunks else 0.0
        df: Counter[str] = Counter()
        for tokens in self._tokens:
            df.update(set(tokens))
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _bm25_scores(self, query_tokens: list[str]) -> list[float]:
        k1, b = 1.5, 0.75
        scores = []
        for tokens in self._tokens:
            tf = Counter(tokens)
            length = len(tokens) or 1
            score = 0.0
            for token in query_tokens:
                if token not in tf:
                    continue
                denom = tf[token] + k1 * (1 - b + b * length / (self._avg_len or 1))
                score += self._idf.get(token, 0.0) * tf[token] * (k1 + 1) / denom
            scores.append(score)
        return scores

    def _vector_scores(self, query: str) -> list[float]:
        q = embed(query)
        return [sum(a * b for a, b in zip(q, v)) for v in self._vectors]

    @staticmethod
    def _ranking(scores: list[float]) -> list[int]:
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.chunks:
            return []
        fused: Counter[int] = Counter()
        for scores in (self._bm25_scores(tokenize(query)), self._vector_scores(query)):
            for rank, idx in enumerate(self._ranking(scores)):
                if scores[idx] > 0:
                    fused[idx] += 1.0 / (self.rrf_k + rank + 1)
        best = fused.most_common(top_k)
        return [SearchResult(chunk=self.chunks[i], score=s) for i, s in best]
