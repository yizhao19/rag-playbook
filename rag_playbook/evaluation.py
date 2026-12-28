"""召回质量评估：Recall@K、MRR、HitRate，用标注集量化混合召回效果。

没有评估就没有优化：换嵌入模型、调切片大小、改融合权重之前，
先跑一遍评估集，用数字而不是感觉判断改动是否有效。
"""
from __future__ import annotations

from dataclasses import dataclass

from .retrieval import HybridRetriever


@dataclass(frozen=True)
class EvalCase:
    question: str
    relevant_doc_ids: frozenset[str]


def evaluate(retriever: HybridRetriever, cases: list[EvalCase], top_k: int = 5) -> dict:
    """返回 {recall_at_k, mrr, hit_rate, cases}，relevant 以 doc_id 为粒度。"""
    if not cases:
        return {"recall_at_k": 0.0, "mrr": 0.0, "hit_rate": 0.0, "cases": 0}
    recall_sum = 0.0
    rr_sum = 0.0
    hits = 0
    for case in cases:
        results = retriever.search(case.question, top_k=top_k)
        ranked_doc_ids = [r.chunk.doc_id for r in results]
        found = case.relevant_doc_ids.intersection(ranked_doc_ids)
        recall_sum += len(found) / len(case.relevant_doc_ids)
        if found:
            hits += 1
            first_rank = min(ranked_doc_ids.index(d) for d in found) + 1
            rr_sum += 1.0 / first_rank
    n = len(cases)
    return {
        "recall_at_k": round(recall_sum / n, 4),
        "mrr": round(rr_sum / n, 4),
        "hit_rate": round(hits / n, 4),
        "cases": n,
    }
