"""答案组装：把召回片段拼成带引用编号的上下文，并生成可溯源的引用列表。"""
from __future__ import annotations

from .retrieval import SearchResult


def compose_answer(question: str, results: list[SearchResult]) -> dict:
    """返回 {prompt, citations}：prompt 可直接交给大模型，citations 供前端渲染来源。"""
    blocks = []
    citations = []
    for i, result in enumerate(results, start=1):
        blocks.append(f"[{i}] {result.chunk.text}")
        citations.append({
            "index": i,
            "citation_id": result.chunk.citation_id,
            "doc_id": result.chunk.doc_id,
            "score": round(result.score, 6),
        })
    context = "\n\n".join(blocks) if blocks else "（无召回内容）"
    prompt = (
        "请仅根据以下资料回答问题，并在引用处标注编号如 [1]；资料不足时明确说明。\n\n"
        f"资料：\n{context}\n\n问题：{question}"
    )
    return {"prompt": prompt, "citations": citations}
