"""主张验证的前置文本、引用和范围准备。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.agent.state import ResearchAgentState


def resolve_verifiable_text(
    state: ResearchAgentState,
) -> tuple[str, bool]:
    """选择待核验正文，并标记是否取自与渲染稿匹配的可信来源。"""
    generated_text = (
        state.get("review")
        or state.get("related_work")
        or state.get("introduction")
        or ""
    )
    if generated_text == state.get("citation_rendered_text") and state.get("citation_source_text"):
        return state["citation_source_text"], True
    return generated_text, False


def check_citation_identity_or_fail(
    state: ResearchAgentState,
    generated_text: str,
    read_only: bool,
) -> bool:
    """对身份未确认的数字引用写入失败诊断，返回是否应结束节点。"""
    from app.core.citation_syntax import extract_citation_ids

    if not any(value.isdigit() for value in extract_citation_ids(generated_text)):
        return False
    # WHY: 旧会话只有数字正文而没有可证实的渲染前版本时，不能按
    # 当前卡片顺序猜测论文。保持未验证，由质量门禁阻止正式交付。
    if not read_only:
        state.pop("citation_source_text", None)
    prior = state.get("claim_verification")
    state["claim_verification"] = {
        "status": "identity_unverified", "valid": False,
        "prior_report": prior if isinstance(prior, dict) else None,
    }
    state["generation_quality"] = {
        "passed": False, "reason": "citation_identity_unverified",
        "verification_coverage": 0.0,
    }
    if state.get("evidence_quality_report") is None:
        from app.tools.verify_claims import build_evidence_quality_report

        # WHY: 证据池摘要只读取卡片，引用身份未确认时仍可提供访问等级和限制。
        state["evidence_quality_report"] = build_evidence_quality_report(
            state.get("paper_cards") or []
        )
    return True


def collect_citable_paper_ids(
    state: ResearchAgentState,
) -> set[str]:
    """收集可用于引用语法规范化的论文标识。"""
    citable_ids = {
        str(card.get("paper_id") or "")
        for card in state.get("paper_cards") or []
        if card.get("paper_id")
    }
    return citable_ids


def normalize_citation_syntax_in_place(
    state: ResearchAgentState,
    generated_text: str,
    citable_ids: set[str],
    read_only: bool,
) -> str:
    """规范化可写正文，返回传给验证器的文本。"""
    from app.core.citation_syntax import normalize_citation_syntax

    normalized_text = normalize_citation_syntax(generated_text, citable_ids)
    if normalized_text != generated_text and not read_only:
        generated_text = normalized_text
        if state.get("review"):
            state["review"] = normalized_text
        elif state.get("related_work"):
            state["related_work"] = normalized_text
        elif state.get("introduction"):
            state["introduction"] = normalized_text
    return generated_text


def build_dynamic_concept_aliases(
    state: ResearchAgentState,
) -> dict[str, list[str]]:
    """根据必需概念组建立中文到英文的别名表。"""
    dynamic_aliases: dict[str, list[str]] = {}
    for group in state.get("required_concepts") or []:
        chinese = [
            str(term) for term in group
            if re.search(r"[\u4e00-\u9fff]", str(term))
        ]
        english = [
            str(term) for term in group
            if re.search(r"[A-Za-z]", str(term))
        ]
        for term in chinese:
            if english:
                dynamic_aliases[term] = english
    return dynamic_aliases


def resolve_verification_scope(
    state: ResearchAgentState,
    verification_scope: dict[str, Any] | str | None,
    target_sentence_indices: list[int] | None,
    target_claim_ids: list[str] | None,
) -> tuple[
    dict[str, Any], str | None, dict[str, Any] | None,
    list[int] | None, list[str] | None, set[int],
]:
    """解析验证模式、上一份报告、目标列表及目标句集合。"""
    scope = verification_scope if isinstance(verification_scope, dict) else {}
    scope_mode = (
        verification_scope if isinstance(verification_scope, str)
        else scope.get("mode") or scope.get("scope")
    )
    previous_report = (
        scope.get("previous_report")
        or scope.get("prior_report")
        or state.get("claim_verification")
    )
    effective_scope: dict[str, Any] = dict(scope)
    if scope_mode:
        effective_scope["mode"] = scope_mode
    if previous_report:
        effective_scope["previous_report"] = previous_report
    effective_sentence_targets = target_sentence_indices
    if effective_sentence_targets is None:
        effective_sentence_targets = effective_scope.get("target_sentence_indices")
    effective_claim_targets = target_claim_ids
    if effective_claim_targets is None:
        effective_claim_targets = effective_scope.get("target_claim_ids")
    target_sentence_set = collect_target_sentence_set(
        effective_sentence_targets, effective_claim_targets
    )
    return (
        scope, scope_mode, previous_report, effective_sentence_targets,
        effective_claim_targets, target_sentence_set,
    )


def collect_target_sentence_set(
    effective_sentence_targets: list[int] | None,
    effective_claim_targets: list[str] | None,
) -> set[int]:
    """从显式句子索引和目标主张 ID 汇总目标句。"""
    target_sentence_set = set()
    for index in effective_sentence_targets or []:
        try:
            target_sentence_set.add(int(index))
        except (TypeError, ValueError):
            continue
    for claim_id in effective_claim_targets or []:
        match = re.match(r"^c(\d+)", str(claim_id or ""))
        if match:
            target_sentence_set.add(int(match.group(1)))
    return target_sentence_set
