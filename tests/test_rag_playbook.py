import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_playbook import HybridRetriever, chunk_document, compose_answer, sse_event


class ChunkingTest(unittest.TestCase):
    def test_long_paragraph_is_split_with_overlap(self):
        chunks = chunk_document("doc", "字" * 1200, max_chars=500, overlap=80)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.text) <= 500 for c in chunks))
        self.assertEqual(chunks[0].citation_id, "doc#0")

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document("doc", "text", max_chars=100, overlap=100)


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        docs = {
            "rag": "RAG 混合召回结合 BM25 与向量检索，引用溯源可追溯来源。",
            "deploy": "Docker Compose 一键部署全栈系统。",
        }
        chunks = [c for doc_id, text in docs.items() for c in chunk_document(doc_id, text)]
        self.retriever = HybridRetriever(chunks)

    def test_hybrid_search_ranks_relevant_doc_first(self):
        results = self.retriever.search("混合召回 引用溯源", top_k=1)
        self.assertEqual(results[0].chunk.doc_id, "rag")

    def test_empty_index_returns_nothing(self):
        self.assertEqual(HybridRetriever([]).search("anything"), [])


class AnswerAndSseTest(unittest.TestCase):
    def test_answer_contains_citations(self):
        chunks = chunk_document("rag", "混合召回与引用溯源。")
        results = HybridRetriever(chunks).search("引用溯源", top_k=1)
        answer = compose_answer("什么是引用溯源？", results)
        self.assertIn("[1]", answer["prompt"])
        self.assertEqual(answer["citations"][0]["citation_id"], "rag#0")

    def test_sse_event_format(self):
        frame = sse_event("token", "你好")
        self.assertEqual(frame, "event: token\ndata: 你好\n\n")


if __name__ == "__main__":
    unittest.main()


class EvaluationTest(unittest.TestCase):
    def test_evaluate_reports_metrics(self):
        from rag_playbook.evaluation import EvalCase, evaluate
        docs = {"rag": "混合召回与引用溯源。", "deploy": "Docker 一键部署。"}
        chunks = [c for doc_id, text in docs.items() for c in chunk_document(doc_id, text)]
        metrics = evaluate(HybridRetriever(chunks),
                           [EvalCase("引用溯源怎么做", frozenset({"rag"}))], top_k=2)
        self.assertEqual(metrics["hit_rate"], 1.0)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertGreater(metrics["mrr"], 0)


class RerankTest(unittest.TestCase):
    def test_rerank_prefers_full_coverage(self):
        from rag_playbook.rerank import rerank
        docs = {"a": "权限校验与审计日志。", "b": "权限校验。"}
        chunks = [c for doc_id, text in docs.items() for c in chunk_document(doc_id, text)]
        results = HybridRetriever(chunks).search("权限校验审计", top_k=2)
        ranked = rerank("权限校验审计", results, top_k=2)
        self.assertEqual(ranked[0].chunk.doc_id, "a")
