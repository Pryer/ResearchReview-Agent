"""按页和章节做 token 切块，保留页面文本或 full_text 的字符偏移。"""

from __future__ import annotations

import re
from typing import Any

from app.core.chunk_tokenizer import (
    DEFAULT_CHUNK_TOKENS,
    MAX_CHUNK_TOKENS,
    MIN_CHUNK_TOKENS,
    token_windows,
)


_HEADING = re.compile(
    r"(?im)^\s*(?:\d+(?:\.\d+)*\.?\s*)?"
    r"(abstract|introduction|(?:materials?\s+and\s+)?methods?|methodology|approach|model|proposed|"
    r"experimental\s+(?:results?|setup)|experiments?|evaluation|results?|discussion|"
    r"conclusions?(?:\s+and\s+future\s+work)?|summary|limitations?|references|bibliography|"
    r"appendi(?:x|ces)(?:[ \t]+[A-Z])?|supplementary[ \t]+(?:materials?|information|methods?)|"
    r"摘要|引言|绪论|方法|研究方法|研究设计|模型|实验结果|实验设置|实验|评估|评价|结果分析|结果|讨论|"
    r"结论与展望|总结与展望|结论|局限性|参考文献|附录|补充材料)\s*[:：]?\s*$"
)

CROSS_PAGE_CONTEXT_TAIL_CHARS = 300


def cross_page_continuation_prev(
    chunk: dict[str, Any],
    by_id: dict[int, dict[str, Any]],
) -> dict[str, Any] | None:
    """判断 chunk 是否为跨页同章节续接头部；若是则返回上一页同章节的末尾 chunk。"""
    chunk_id = chunk.get("chunk_id")
    page = chunk.get("page")
    if type(chunk_id) is not int or type(page) is not int or chunk.get("char_start") != 0:
        return None
    prev = by_id.get(chunk_id - 1)
    if prev is None or type(prev.get("page")) is not int:
        return None
    if prev["page"] != page - 1 or prev.get("section") != chunk.get("section"):
        return None
    if prev.get("excluded") or chunk.get("excluded"):
        return None
    # WHY: 相同的 section family 可能包含不同小节；页首标题是新内容的起点。
    if _HEADING.match(chunk["text"]):
        return None
    return prev


def chunk_text_with_continuation(
    chunk: dict[str, Any],
    by_id: dict[int, dict[str, Any]],
    *,
    tail_chars: int = CROSS_PAGE_CONTEXT_TAIL_CHARS,
    mark_current_page: bool = False,
) -> str:
    """为跨页续接头部拼接上页末尾上下文，仅用于送模或向量化，不改动原始 chunk['text']。"""
    text = chunk["text"]
    prev = cross_page_continuation_prev(chunk, by_id)
    if prev is None or tail_chars <= 0:
        return text
    prev_tail = str(prev.get("text") or "")[-tail_chars:]
    if not prev_tail:
        return text
    # WHY: 仅修改送给 LLM / embedding 的临时文本；chunk["text"] 必须保持原文不变以维持引用与位置校验。
    # WHY: 只给抽取提示词标明可摘录正文的起点，上页尾文可能有多行。
    current_page_marker = "【当前页正文】\n" if mark_current_page else ""
    return f"……(接上页末尾)\n{prev_tail}\n{current_page_marker}{text}"


def section_family(name):
    name = name.lower()
    if name.startswith(("appendix", "appendices", "supplementary", "附录", "补充材料")):
        return "appendix"
    for family, terms in (
        ("method", ("method", "approach", "setup", "model", "proposed", "方法", "设置", "研究设计", "模型")),
        ("results", ("result", "experiment", "evaluation", "实验", "结果", "评估", "评价")),
        ("limitations", ("limitation", "局限")),
        ("discussion", ("discussion", "讨论")),
        ("conclusion", ("conclusion", "summary", "结论", "总结")),
        ("abstract", ("abstract", "摘要")),
        ("introduction", ("introduction", "引言", "绪论")),
        ("references", ("references", "bibliography", "参考文献")),
    ):
        if any(term in name for term in terms):
            return family
    return name


def section_headings(text, *, initial_section="full_text"):
    """解析与切块共享标题位置，防止两条路径对同一章节产生不同身份。"""
    headings = []
    section = initial_section
    for match in _HEADING.finditer(text):
        family = section_family(match.group(1))
        # WHY: 文献题名换行后可能恰好是“model”；参考文献只能由明确附录标题结束。
        if section == "references" and family not in {"references", "appendix"}:
            continue
        headings.append((match.start(), family))
        section = family
    return headings


def chunk_pdf(parsed: dict[str, Any], *, max_tokens: int = DEFAULT_CHUNK_TOKENS,
              paper_id: str | None = None) -> list[dict[str, Any]]:
    """逐页识别章节，在每个页内章节段中独立切块。"""
    if not MIN_CHUNK_TOKENS <= max_tokens <= MAX_CHUNK_TOKENS:
        raise ValueError(f"max_tokens 必须介于 {MIN_CHUNK_TOKENS} 和 {MAX_CHUNK_TOKENS}")
    pages = parsed.get("pages") or []
    sources = [(item.get("page"), str(item.get("text") or "")) for item in pages]
    if not any(text.strip() for _, text in sources):
        sources = [(None, str(parsed.get("full_text") or ""))]
    chunks = []
    section = "full_text"
    for page, text in sources:
        boundaries = [(0, section)]
        boundaries.extend(section_headings(text, initial_section=section))
        for i, (start, name) in enumerate(boundaries):
            end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
            section = name
            if start == end:
                continue
            for left, right in token_windows(text[start:end], max_tokens):
                cursor, stop = start + left, start + right
                source_slice = text[cursor:stop]
                content = source_slice.strip()
                if not content:
                    continue
                trivial = len(content) < 2
                chunks.append(dict(
                    paper_id=paper_id or parsed.get("paper_id"),
                    chunk_id=len(chunks), text=source_slice, page=page,
                    section=name, char_start=cursor, char_end=stop,
                    offset_basis="page" if page is not None else "full_text",
                    element_type="noise" if trivial else "text",
                    excluded=trivial or name == "references",
                ))
    return chunks
