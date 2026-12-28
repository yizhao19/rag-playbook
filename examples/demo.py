"""最小可运行示例：切片 → 混合召回 → 带引用的 Prompt → SSE 帧。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_playbook import HybridRetriever, chunk_document, compose_answer, sse_event

DOCS = {
    "agent-guide": "Agent 工具调用需要权限校验与调用审计。\n\n限流可以避免单个调用方耗尽配额，常用令牌桶算法实现。",
    "rag-guide": "RAG 混合召回结合 BM25 关键词检索与向量检索，用 RRF 融合排名。\n\n引用溯源让每个回答都能追溯到原始文档片段。",
    "deploy-guide": "Docker Compose 可以一键部署 Spring Boot 与 Vue 3 全栈系统。",
}


def main() -> None:
    chunks = [c for doc_id, text in DOCS.items() for c in chunk_document(doc_id, text)]
    retriever = HybridRetriever(chunks)
    question = "RAG 混合召回怎么做引用溯源？"
    results = retriever.search(question, top_k=2)
    answer = compose_answer(question, results)
    print(answer["prompt"])
    print("\n引用：", answer["citations"])
    print("\nSSE 示例帧：")
    print(sse_event("citation", answer["citations"]), end="")
    print(sse_event("done", "[DONE]"), end="")


if __name__ == "__main__":
    main()
