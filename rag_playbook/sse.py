"""SSE 流式输出格式：把增量文本与引用事件编码为 text/event-stream 帧。"""
from __future__ import annotations

import json


def sse_event(event: str, data) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    lines = [f"event: {event}"]
    lines.extend(f"data: {line}" for line in payload.splitlines() or [""])
    return "\n".join(lines) + "\n\n"
