"""重排序：在混合召回粗排之后，按查询词覆盖度与片段完整度精排。"""
from __future__ import annotations

from .retrieval import SearchResult, tokenize


def rerank(query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
    query_terms = set(tokenize(query))
    if not query_terms:
        return results[:top_k]

    def score(result: SearchResult) -> float:
        chunk_terms = set(tokenize(result.chunk.text))
        coverage = len(query_terms & chunk_terms) / len(query_terms)
        return result.score + coverage

    return sorted(results, key=score, reverse=True)[:top_k]
