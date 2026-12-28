"""跑内置评估集，输出 Recall@5 / MRR / HitRate 基线。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_dataset import CASES, DOCS
from rag_playbook import HybridRetriever, chunk_document
from rag_playbook.evaluation import evaluate


def main() -> None:
    chunks = [c for doc_id, text in DOCS.items() for c in chunk_document(doc_id, text)]
    metrics = evaluate(HybridRetriever(chunks), CASES, top_k=5)
    print(f"评估集: {metrics['cases']} 个问题 / {len(DOCS)} 篇文档")
    print(f"Recall@5 = {metrics['recall_at_k']}")
    print(f"MRR      = {metrics['mrr']}")
    print(f"HitRate  = {metrics['hit_rate']}")


if __name__ == "__main__":
    main()
