"""FastAPI 服务化示例：/ask 返回带引用编号的答案结构，/stream 走 SSE。

运行：pip install fastapi uvicorn && uvicorn examples.fastapi_app:app --reload
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag_playbook import HybridRetriever, chunk_document, compose_answer, sse_event
from rag_playbook.rerank import rerank

DOCS = {
    "guide": "Agent 工具调用前必须校验权限并记录审计日志，敏感工具需要单独授权。",
    "rag": "混合召回结合 BM25 与向量检索，引用溯源让回答可核查。",
}
_chunks = [c for doc_id, text in DOCS.items() for c in chunk_document(doc_id, text)]
_retriever = HybridRetriever(_chunks)

app = FastAPI(title="rag-playbook")


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


@app.post("/ask")
def ask(req: AskRequest):
    results = rerank(req.question, _retriever.search(req.question, top_k=req.top_k * 2), req.top_k)
    answer = compose_answer(req.question, results)
    return answer


@app.post("/stream")
def stream(req: AskRequest):
    results = rerank(req.question, _retriever.search(req.question, top_k=req.top_k * 2), req.top_k)
    answer = compose_answer(req.question, results)

    def generate():
        yield sse_event("citations", answer["citations"])
        yield sse_event("prompt", answer["prompt"])
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
