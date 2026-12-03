"""最终答案组装（final_answer_node）。"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from app.agent.decorators import node, optional, provides, requires
from app.agent.execution_budget import is_control_exception
from app.agent.nodes.base import (
    _compact_debug_value,
    _latest_step,
    _needs_current_time_tool,
    _paper_debug_item,
    _paper_identity_key,
    _preview_text,
    _select_branch_diverse_keywords,
    _select_search_keywords,
    _summarize_papers,
    append_step,
)
from app.agent.public_errors import FINAL_ANSWER_FAILURE_MESSAGE
from app.core.config import get_review_threshold_policy, get_settings
from app.core.logger import get_logger
from app.schemas.paper_schema import SourceDiagnostic

if TYPE_CHECKING:
    from app.agent.state import ResearchAgentState

logger = get_logger(__name__)

from app.agent.nodes.synthesis.quality_gate import _global_gate_warning_banner



# ============================================================
# Final Answer 节点
# ============================================================
@node(name="final_answer", category="execution", description="组装最终输出")
@optional(
    "ranked_papers", "paper_details", "review", "related_work", "introduction",
    "references", "writing_plans", "quality_gate", "generation_blocked"
)
@provides("answer", "body")
def final_answer_node(state: "ResearchAgentState", *, prevalidated: bool = False) -> "ResearchAgentState":
    """组装最终输出。"""
    t0 = time.time()
    try:
        if not prevalidated:
            from app.agent.nodes.synthesis import _apply_final_quality_gate
            _apply_final_quality_gate(state)
        gate = state.get("quality_gate") or {}
        can_release_draft = (
            gate.get("passed") is True
            or gate.get("draft_released") is True
        )
        state["body"] = (
            state.get("review")
            or state.get("related_work")
            or state.get("introduction")
            or ""
        ) if can_release_draft else ""
        answer = _assemble_answer(state)
        state["answer"] = answer
        gate = state.get("quality_gate") or {}
        final_status = (
            "partial"
            if gate.get("passed") is False and gate.get("partial_success")
            else "blocked"
            if gate.get("passed") is False
            else "success"
        )
        if state.get("intent") == "search_papers":
            search_quality = state.get("search_result_quality") or {}
            final_status = (
                "blocked" if not search_quality.get("actual")
                else "partial" if not search_quality.get("passed")
                else "success"
            )
        append_step(
            state, "final_answer", final_status,
            input_data={
                "threshold_policy": get_review_threshold_policy().snapshot(),
                "intent": state.get("intent"),
                "review_length": len(state.get("review", "")),
                "references": len(state.get("references") or []),
                "paper_cards": len(state.get("paper_cards") or []),
                "errors": state.get("errors", []),
            },
            output_data={
                "answer_length": len(answer),
                "answer_preview": _preview_text(answer, limit=1200),
            },
            duration_ms=int((time.time() - t0) * 1000),
        )
    except Exception as exc:
        if is_control_exception(exc):
            raise
        logger.exception("Final answer assembly failed")
        # WHY: Main 从这里读取终态，而 errors 和 steps 会随任务结果返回给用户。
        state["result_status"] = "failed"
        state["body"] = ""
        state["answer"] = FINAL_ANSWER_FAILURE_MESSAGE
        state.setdefault("errors", []).append({
            "code": "final_answer_failed", "message": FINAL_ANSWER_FAILURE_MESSAGE,
        })
        append_step(state, "final_answer", "failed", error=FINAL_ANSWER_FAILURE_MESSAGE)
    return state


def _assemble_answer(state: "ResearchAgentState") -> str:
    """根据 review + references 组装最终回复文本。"""
    parts: list[str] = []

    quality_gate = state.get("quality_gate") or {}
    if quality_gate.get("passed") is False:
        # 只有显式 best-effort 授权才可发布未完全通过门禁的草稿。
        if quality_gate.get("draft_released") is True:
            draft = state.get("quarantined_draft") or state.get("review") or ""
            issues = quality_gate.get("blocking_issues") or []
            issue_lines = "\n".join(f"> - {item.get('message')}" for item in issues if item.get('message'))
            gate_warnings = quality_gate.get("warnings") or []
            warning_lines = "\n".join(
                f"> - {item.get('message')}" for item in gate_warnings if item.get("message")
            )
            warning_block = f"\n{warning_lines}" if warning_lines else ""
            warning_banner = (
                "\n\n> ⚠️ **质量门禁提示（部分满足）**\n>\n"
                f"{issue_lines}{warning_block}\n>\n"
                "> 以下内容为未完全达标草稿，仅供参考，请补充检索或降低引用要求后重新生成。\n\n"
            )
            references = state.get("references") or []
            reference_block = ""
            if references:
                reference_block = "\n\n## 参考文献\n\n" + "\n".join(
                    f"[{index}] {reference}"
                    for index, reference in enumerate(references, 1)
                )
            return warning_banner + draft + reference_block

        # 原有硬拦截逻辑
        if quality_gate.get("phase") == "pre_generation" and state.get("review"):
            return str(state["review"])
        issues = quality_gate.get("blocking_issues") or []
        options = quality_gate.get("recovery_options") or []
        issue_lines = "\n".join(f"- {item.get('message')}" for item in issues)
        option_lines = "\n".join(f"- {item}" for item in options)
        return (
            "## 正式正文已被质量门禁阻止\n\n"
            "系统已完成草稿验证，但结果未达到可交付标准，因此未展示未经验证的正文。\n\n"
            f"### 阻断原因\n\n{issue_lines}\n\n"
            f"### 建议处理\n\n{option_lines or '- 补充或修正证据后重新生成'}"
        )

    banner = _global_gate_warning_banner(state)
    if banner:
        parts.append(banner)

    if state.get("intent") == "search_papers":
        from app.agent.nodes.base import _paper_identity_key

        seen_papers: set[str] = set()
        papers = []
        for paper in state.get("ranked_papers") or []:
            identity = _paper_identity_key(paper)
            if identity not in seen_papers:
                seen_papers.add(identity)
                papers.append(paper)
        search_quality = state.get("search_result_quality") or {}
        if search_quality.get("issues"):
            prefix = "检索结果部分满足要求：" if papers else "检索结果未满足要求："
            parts.append(prefix + "；".join(search_quality["issues"]) + "。")
        if search_quality.get("warnings"):
            parts.append("；".join(search_quality["warnings"]) + "。")
        topic = state.get("canonical_topic") or state.get("topic") or state.get("user_query", "")
        parts.append(f"# {topic} 相关论文\n")
        if not papers:
            parts.append("未检索到相关论文。")
            return "\n".join(parts)
        for i, paper in enumerate(papers, 1):
            title = paper.get("title", "Untitled")
            year = paper.get("year") or "未知年份"
            venue = paper.get("venue") or "未知来源"
            url = paper.get("url") or paper.get("pdf_url") or ""
            reason = paper.get("ranking_reason") or paper.get("relevance_reason") or ""
            line = f"{i}. **{title}** ({year}, {venue})"
            if paper.get("authors"):
                line += "\n   作者：" + "、".join(str(author) for author in paper["authors"])
            if paper.get("doi"):
                line += "\n   DOI：" + str(paper["doi"])
            if url:
                line += f"\n   {url}"
            if reason:
                line += f"\n   入选理由：{reason}"
            parts.append(line)
        return "\n\n".join(parts)

    # 综述正文
    review = (
        state.get("review")
        or state.get("related_work")
        or state.get("introduction")
        or ""
    )
    references = state.get("references") or []
    if review:
        parts.append(review)

    # 参考文献
    if (
        state.get("max_papers_explicit", False)
        and not references
        and review.startswith("## 未生成相关工作")
    ):
        return "\n".join(parts)

    if references:
        parts.append("\n\n## 参考文献\n")
        for i, ref in enumerate(references, 1):
            parts.append(f"[{i}] {ref}")

    return "\n".join(parts)
