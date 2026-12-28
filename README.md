# rag-playbook

> 零依赖的 RAG 工程实践模板：文档切片、BM25 + 向量混合召回、引用溯源、SSE 流式输出，一条链路跑通。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![Dependencies](https://img.shields.io/badge/Dependencies-0-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## 业务场景

**问题**：企业知识库问答（客服、内部文档、规章制度）直接问大模型会编造答案；只用关键词检索又漏掉语义相近的说法，答案还无法核查来源。

**方案**：文档切片保留语义完整 → BM25 + 向量混合召回 → 重排序精排 → 答案带引用编号，来源可点击核查；SSE 流式输出，FastAPI 一键服务化。

**效果**：内置评估集实测 Recall@5 = 1.0、MRR = 0.95（12 篇文档 / 10 个标注问题基线）；换模型、调参数后重跑评估，用指标而不是感觉判断好坏。

## 为什么需要它

很多 RAG Demo 只做「向量检索 + 拼 Prompt」，一到真实场景就暴露问题：
关键词精确匹配召回不到、回答没有引用无法核查、流式输出格式各写各的。
这个模板把工程上必须有的四件事做成可运行、可测试的最小实现：

```
文档切片 → BM25 + 向量混合召回（RRF 融合）→ 带引用编号的 Prompt → SSE 流式帧
```

## 核心能力

| 能力 | 说明 |
|---|---|
| 文档切片 | 段落优先、超长段落滑窗切分并保留重叠，片段带 `doc_id#index` 引用标识 |
| 混合召回 | BM25 关键词检索 + 向量余弦相似度，RRF 融合两路排名，兼顾精确匹配与语义相似 |
| 引用溯源 | Prompt 中资料带编号，引用列表可直接给前端渲染来源 |
| SSE 输出 | 增量文本与引用事件统一编码为 `text/event-stream` 帧 |
| 零依赖 | 纯标准库实现，向量部分为哈希嵌入占位，接口预留替换真实嵌入模型 |

## 快速开始

```python
from rag_playbook import HybridRetriever, chunk_document, compose_answer

chunks = chunk_document("rag-guide", "RAG 混合召回结合 BM25 与向量检索……")
retriever = HybridRetriever(chunks)
results = retriever.search("混合召回怎么做？", top_k=3)
answer = compose_answer("混合召回怎么做？", results)
print(answer["prompt"])      # 带 [1] [2] 引用编号，可直接交给大模型
print(answer["citations"])   # 引用来源列表
```

## 运行示例与测试

```bash
python3 examples/demo.py                 # 最小可运行示例
python3 -m unittest discover -s tests -v # 6 个单元测试
docker build -t rag-playbook . && docker run --rm rag-playbook
```

## 项目结构

```
rag_playbook/
├── chunking.py    文档切片与引用标识
├── retrieval.py   BM25 + 向量混合召回（RRF 融合）
├── answer.py      带引用的 Prompt 组装
└── sse.py         SSE 流式帧编码
examples/demo.py   端到端示例
tests/             单元测试
```

## 召回质量评估

内置 12 篇文档 + 10 个标注问题的评估集，一条命令跑出基线：

```bash
python3 examples/run_eval.py
# Recall@5 = 1.0 / MRR = 0.95 / HitRate = 1.0（小规模基线集）
```

换嵌入模型、调切片参数、改融合权重后重跑，用指标变化判断改动是否有效。

## 路线图

- [x] 切片、混合召回、引用溯源、SSE 格式
- [x] ONNX 本地嵌入模型接入（替换哈希嵌入占位）
- [x] 召回质量评估集（Recall@K / MRR / HitRate）
- [x] 重排序（Rerank）
- [x] FastAPI 服务化示例与前端引用渲染

## License

[MIT](LICENSE)
