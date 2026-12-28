"""rag-playbook: 零依赖的 RAG 工程实践模板。

覆盖文档切片、BM25 + 向量混合召回（RRF 融合）、引用溯源与 SSE 流式输出格式。
向量部分使用哈希嵌入作为可替换占位，生产环境可换成 ONNX / API 嵌入模型。
"""
from .chunking import Chunk, chunk_document
from .retrieval import HybridRetriever, SearchResult
from .answer import compose_answer
from .sse import sse_event

__all__ = ["Chunk", "chunk_document", "HybridRetriever", "SearchResult", "compose_answer", "sse_event"]
__version__ = "0.1.0"
