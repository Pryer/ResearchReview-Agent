"""确定性紧凑 JSON 序列化与跨厂商保守 Token 上界估算。"""

from __future__ import annotations

import json
from typing import Any


def encode(value: Any) -> str:
    """将值序列化为键序稳定、无多余空白的紧凑 JSON 字符串。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def estimate_tokens(messages: list[dict], tools: list[dict]) -> int:
    """按 UTF-8 字节上界加消息/工具固定开销保守估算请求输入 Token 数。"""
    # WHY: 不混用不同厂商的 tokenizer；UTF-8 字节上界加消息开销是保守估算，
    # 实际 usage 单独记录。窗口必须配置为主备模型可用窗口的较小值。
    return len(encode({"messages": messages, "tools": tools}).encode("utf-8")) + 32 * (
        len(messages) + len(tools)
    )
