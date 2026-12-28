"""文档切片：按段落优先、超长段落滑窗切分，保留来源与位置信息以便引用溯源。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str

    @property
    def citation_id(self) -> str:
        return f"{self.doc_id}#{self.index}"


def chunk_document(doc_id: str, text: str, max_chars: int = 500, overlap: int = 80) -> list[Chunk]:
    """把文档切成不超过 max_chars 的片段，相邻滑窗保留 overlap 重叠避免语义断裂。"""
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("max_chars 必须为正数且 overlap 必须小于 max_chars")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    buffer = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if buffer:
                pieces.append(buffer)
                buffer = ""
            step = max_chars - overlap
            for start in range(0, len(para), step):
                pieces.append(para[start:start + max_chars])
                if start + max_chars >= len(para):
                    break
        elif len(buffer) + len(para) + 2 <= max_chars:
            buffer = f"{buffer}\n\n{para}" if buffer else para
        else:
            pieces.append(buffer)
            buffer = para
    if buffer:
        pieces.append(buffer)
    return [Chunk(doc_id=doc_id, index=i, text=p) for i, p in enumerate(pieces)]
