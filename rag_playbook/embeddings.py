"""嵌入模型接入：ONNX 本地模型实现，替换哈希嵌入占位。

依赖可选安装：pip install onnxruntime tokenizers，并准备模型文件
（如 bge-small-zh 的 ONNX 导出）。未安装时给出明确报错，不影响其余功能。
"""
from __future__ import annotations

import math


class OnnxEmbedder:
    """ONNX 嵌入模型封装：分词 → 推理 → mean pooling → L2 归一化。"""

    def __init__(self, model_path: str, tokenizer_path: str):
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "ONNX 嵌入需要可选依赖：pip install onnxruntime tokenizers"
            ) from exc
        self._session = ort.InferenceSession(model_path)
        self._tokenizer = Tokenizer.from_file(tokenizer_path)

    def embed(self, text: str) -> list[float]:
        encoding = self._tokenizer.encode(text)
        inputs = {
            "input_ids": [encoding.ids],
            "attention_mask": [encoding.attention_mask],
        }
        hidden = self._session.run(None, inputs)[0][0]  # [seq, dim]
        mask = encoding.attention_mask
        dim = len(hidden[0])
        pooled = [sum(hidden[i][j] * mask[i] for i in range(len(mask))) / max(sum(mask), 1)
                  for j in range(dim)]
        norm = math.sqrt(sum(v * v for v in pooled)) or 1.0
        return [v / norm for v in pooled]
