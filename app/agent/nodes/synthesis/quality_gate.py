"""最终质量门禁（_apply_final_quality_gate）及独立规则函数。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.agent.state import ResearchAgentState

# 写作根本没有开始时，必须保留内部状态/契约错误的真实阶段。否则
# best-effort 标记会把“没有正文”改写成“正文验证失败”，误导恢复路由。
_PRESERVE_PRE_GENERATION_CODES = frozenset(
    {
        "state_time_window_mismatch",
        "stale_evidence_snapshot",
        "recovery_readiness_conflict",
        "deliverable_generation_failed",
    }
)


def _should_preserve_pre_generation_gate(state: "ResearchAgentState") -> bool:
    """判断本轮是否跳过生成后门禁（纯检索或应保留的写作前阻断）。"""
    if state.get("intent") == "search_papers":
        return True
    existing = state.get("quality_gate") or {}
    pre_generation_issues = {
        str(item.get("code") or "")
        for item in existing.get("blocking_issues") or []
        if isinstance(item, dict) and item.get("code")
    }
    if (
        existing.get("passed") is False
        and existing.get("phase") == "pre_generation"
        and pre_generation_issues & _PRESERVE_PRE_GENERATION_CODES
    ):
        state["generation_blocked"] = True
        return True
    if (
        existing.get("passed") is False
        and existing.get("phase") == "pre_generation"
        and (
            not state.get("best_effort_generation")
            or str(state.get("review") or "").lstrip().startswith(
                "## 正文生成已阻止"
            )
        )
    ):
        return True
    return False


def _check_prior_claim_verification(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
) -> None:
    """检查已有主张核验报告的版本兼容性与原文可信边界。"""
    prior_report = state.get("claim_verification") or {}
    if not prior_report.get("claims"):
        return
    from app.tools.verify_claims import _ENTAILMENT_VERIFIER_VERSION

    if prior_report.get("verifier_version") != _ENTAILMENT_VERIFIER_VERSION:
        # WHY: 旧检查点的通过结论不能越过新证据规则直接释放正文。
        issues.append(
            {
                "code": "claim_verification_incomplete",
                "message": "证据验证规则已更新，需重新核验正文",
            }
        )
        recovery.append("按当前证据规则重新核验正文")
    if any(
        set(claim.get("issues") or []) & {"source_unverified", "insufficient_context"}
        for claim in prior_report.get("claims") or []
    ):
        issues.append(
            {
                "code": "claim_evidence_quality_not_met",
                "message": "正文包含缺少可信原文或完整核验上下文的主张",
            }
        )
        recovery.append("补充独立原文或完整上下文，或删除对应主张")


def _check_best_effort_generation_flag(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
) -> None:
    """若处于 best-effort 生成模式，显式记录未达正式标准原因。"""
    if not state.get("best_effort_generation"):
        return
    forced_issues = list(state.get("forced_generation_issues") or [])
    taxonomy_validation = state.get("taxonomy_validation") or {}
    automatic_best_effort = bool(state.get("automatic_best_effort_generation"))
    issues.append(
        {
            "code": (
                "recovery_exhausted_best_effort_generation"
                if automatic_best_effort
                else "user_accepted_best_effort_generation"
            ),
            "message": (
                "自动恢复已耗尽，系统基于当前可用证据生成最佳可用草稿；"
                "部分研究重点或质量要求仍未完全达标"
                if automatic_best_effort
                else "用户已确认基于当前证据直接生成；动态分类或部分证据重点未完全达标"
                if forced_issues or not taxonomy_validation.get("valid", False)
                else "用户已确认基于当前证据直接生成最佳可用草稿"
            ),
            "details": forced_issues,
        }
    )


def _check_minimum_cited_references(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
) -> None:
    """校验用户显式要求的最低唯一有效引用篇数。"""
    if not (state.get("max_papers_explicit", False) and state.get("citation_validation")):
        return
    requested = int(state.get("required_reference_count") or state.get("max_papers") or 0)
    consistency = state.get("claim_citation_consistency") or {}
    cited = int(
        (
            state.get("unique_valid_cited_paper_count")
            if consistency
            else state.get("unique_cited_paper_count")
        )
        or 0
    )
    # “至少引用 N 篇”是用户明确硬约束，不能再把 80% 当成达标。
    # 旧逻辑使 40 篇要求在 32 篇时被错误放行。
    effective_target = requested
    if requested and cited < effective_target:
        issues.append(
            {
                "code": "minimum_cited_references_not_met",
                "message": (
                    f"要求正文至少引用 {requested} 篇（达标线 {effective_target} 篇），"
                    f"实际有效引用 {cited} 篇"
                ),
                "requested": requested,
                "actual": cited,
            }
        )
        from app.agent.quality_recovery_policy import forbidden_quality_actions

        recovery.append("在原范围和年份内补充检索与证据")
        if "accept_available" not in forbidden_quality_actions(state):
            recovery.append("经用户确认降低最低引用篇数")


def _check_citation_scope(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
) -> None:
    """校验实际引用文献是否落在用户已确认的研究范围内。"""
    selected_scope = state.get("selected_scope") or {}
    if not (selected_scope and state.get("reference_papers")):
        return
    from app.tools.rank_papers import evaluate_scope_filter

    off_scope = []
    for paper in state.get("reference_papers") or []:
        passed, reason = evaluate_scope_filter(paper, selected_scope)
        if not passed:
            off_scope.append(
                {
                    "title": str(paper.get("title") or ""),
                    "reason": reason,
                }
            )
    if off_scope:
        issues.append(
            {
                "code": "citation_scope_not_met",
                "message": f"有 {len(off_scope)} 条实际引用文献不满足已确认研究范围",
                "details": off_scope[:20],
            }
        )
        recovery.append("移除越界引用并从已确认范围内重新分配证据")


def _check_language_coverage(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
) -> None:
    """按最终有效引用复核双语覆盖契约，并写回 ``language_coverage``。"""
    language_target = state.get("language_coverage_target") or {}
    if not language_target.get("enabled"):
        return
    from app.tools.language_router import detect_paper_language

    cited_papers = state.get("reference_papers") or []
    cited_zh = sum(
        1 for paper in cited_papers if detect_paper_language(paper) == "zh"
    )
    cited_en = sum(
        1 for paper in cited_papers if detect_paper_language(paper) == "en"
    )
    minimum_zh = int(language_target.get("minimum_zh") or 0)
    minimum_en = int(language_target.get("minimum_en") or 0)
    deficits = {
        "zh": max(0, minimum_zh - cited_zh),
        "en": max(0, minimum_en - cited_en),
    }
    state["language_coverage"] = {
        **language_target,
        "cited_zh": cited_zh,
        "cited_en": cited_en,
        "deficits": deficits,
        "satisfied": not any(deficits.values()),
    }
    if any(deficits.values()):
        issues.append(
            {
                "code": "language_coverage_not_met",
                "message": (
                    "最终有效引用未满足双语覆盖契约："
                    f"中文 {cited_zh}/{minimum_zh}，英文 {cited_en}/{minimum_en}"
                ),
                "details": deficits,
            }
        )
        recovery.append("按缺失语言补充检索与证据卡片，并重新执行引用分配")


def _check_final_text_integrity(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
) -> None:
    """执行最终正文完整性检查并记录 ``final_review_integrity``。"""
    from app.tools.validate_deliverable import validate_final_review_integrity

    final_integrity = validate_final_review_integrity(
        state.get("review")
        or state.get("related_work")
        or state.get("introduction")
        or "",
        state,
    )
    state["final_review_integrity"] = final_integrity
    if not final_integrity.get("valid", True):
        integrity_errors = list(final_integrity.get("errors") or [])
        issues.append(
            {
                "code": "final_text_integrity_not_met",
                "message": (
                    "最终正文完整性检查未通过：" + "；".join(integrity_errors)
                    if integrity_errors
                    else "最终正文完整性检查未通过"
                ),
                "details": integrity_errors,
            }
        )
        recovery.append("按章节重新生成并在引用检查前后各执行一次成文完整性验证")


def _check_citation_validation(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
    warnings: list[dict[str, Any]],
) -> None:
    """聚合引用映射、参考文献元数据核验及出版状态未知提示。"""
    citation_validation = state.get("citation_validation") or {}
    if (state.get("generation_readiness") or {}).get(
        "partial_writing_allowed"
    ) and not citation_validation:
        # WHY: 85% 只放宽进入 Writer 的篇数条件；该路径若未完成最终引用
        # 校验，不能把缺失报告解释为引用有效或直接发布正文。
        issues.append(
            {
                "code": "citation_verification_incomplete",
                "message": "正文引用校验尚未完成，无法确认有效引用篇数",
            }
        )
        recovery.append("完成引用与参考文献校验后重新判定")
    unknown_publication_status = list(
        citation_validation.get("unknown_publication_status") or []
    )
    if unknown_publication_status:
        warnings.append(
            {
                "code": "publication_status_unknown",
                "message": (
                    f"有 {len(unknown_publication_status)} 条实际引用文献的出版状态尚未确认；"
                    "不得据此宣称均已正式发表"
                ),
                "details": unknown_publication_status[:20],
            }
        )
    if citation_validation and (
        not citation_validation.get("valid", True)
        or not citation_validation.get("metadata_quality_valid", True)
    ):
        suggestions = citation_validation.get("suggestions") or []
        metadata_errors = (
            list(citation_validation.get("incomplete_metadata") or [])
            + list(citation_validation.get("unverified_metadata") or [])
            + list(citation_validation.get("duplicate_dois") or [])
        )
        if metadata_errors:
            issues.append(
                {
                    "code": "citation_metadata_not_verified",
                    "message": "参考文献元数据未通过最终核验",
                    "details": metadata_errors,
                }
            )
            recovery.append("补齐题名、作者、年份、来源及稳定标识后重新生成参考文献")
        missing_citations = citation_validation.get("missing_citations") or []
        # 复合引用（如 [1; 2; 3]）缺失属于格式问题，降级为警告
        # 仅当有非复合的缺失引用时才阻塞
        single_missing = [
            m for m in missing_citations if not re.search(r"[;；,，、]", m)
        ]
        if single_missing:
            issues.append(
                {
                    "code": "invalid_citations",
                    "message": "正文存在无效、未闭合或无法映射的引用",
                    "details": suggestions,
                }
            )
            recovery.append("修复引用映射和参考文献元数据后重新验证")
        else:
            # 仅有复合引用缺失或元数据不完整，降级为警告
            warnings.append(
                {
                    "code": "incomplete_citation_metadata",
                    "message": "部分参考文献元数据不完整或无法校验，但不阻塞生成",
                    "details": suggestions,
                }
            )


def _check_claim_evidence_quality(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
    warnings: list[dict[str, Any]],
) -> None:
    """校验未完成语义核验主张及支持率阈值（区分摘要主导与全文主导）。"""
    quality = state.get("generation_quality") or {}
    # support_rate 为 None 时视为未计算，降级为 0（阻断而非放行）
    raw_support = quality.get("support_rate")
    support_rate = float(raw_support) if raw_support is not None else 0.0

    paper_cards = state.get("paper_cards") or []
    abstract_or_meta_count = sum(
        1
        for card in paper_cards
        if (card.get("evidence_state") or {}).get("access_level")
        in ("abstract", "metadata_only", "title_and_keywords")
        or str(card.get("evidence_source") or "metadata") in ("metadata", "abstract")
    )
    # WHY: 保持从包命名空间局部读取，兼容测试对 synthesis.get_review_threshold_policy 的打桩。
    from app.agent.nodes.synthesis import get_review_threshold_policy

    policy = get_review_threshold_policy()
    is_abstract_dominant = (
        len(paper_cards) > 0
        and (abstract_or_meta_count / len(paper_cards))
        >= policy.synthesis_abstract_dominance
    )
    blocking_support_threshold = (
        policy.synthesis_abstract_support_rate
        if is_abstract_dominant
        else policy.synthesis_fulltext_support_rate
    )

    unverified_claims = int(quality.get("unverified_claims") or 0)
    verified_unsupported_claims = int(
        quality.get("verified_unsupported_claims")
        if quality.get("verified_unsupported_claims") is not None
        else max(int(quality.get("unsupported_claims") or 0) - unverified_claims, 0)
    )
    if unverified_claims:
        issues.append(
            {
                "code": "claim_verification_incomplete",
                "message": (
                    f"仍有 {unverified_claims} 条事实性主张未完成语义核验，"
                    f"当前核验覆盖率为 {float(quality.get('verification_coverage') or 0.0):.1%}"
                ),
                "details": {
                    "claim_ids": [
                        str(item.get("claim_id") or "")
                        for item in (state.get("claim_verification") or {}).get("claims")
                        or []
                        if item.get("verification_status") == "not_completed"
                    ],
                },
            }
        )
        recovery.append("保留当前正文与已完成判定，仅重试未完成的语义主张验证")

    if verified_unsupported_claims and support_rate < blocking_support_threshold:
        issues.append(
            {
                "code": "claim_evidence_quality_not_met",
                "message": (
                    f"主张—证据加权支持率为 {float(quality.get('support_rate') or 0.0):.1%}，"
                    f"仍有 {verified_unsupported_claims} 条已完成核验的事实性主张缺少充分证据"
                ),
            }
        )
        recovery.append("删除、弱化或补证后重新执行逐句主张验证")
    elif verified_unsupported_claims and support_rate >= blocking_support_threshold:
        warnings.append(
            {
                "code": "claim_evidence_quality_low",
                "message": (
                    f"主张—证据加权支持率为 {float(quality.get('support_rate') or 0.0):.1%}，"
                    f"仍有 {verified_unsupported_claims} 条已完成核验的事实性主张缺少充分证据（已降级为警告）"
                ),
            }
        )


def _check_claim_citation_consistency(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
) -> None:
    """校验句级引用是否获得匹配主张的证据授权。"""
    # 主张—引用一致性：正文每句的引用应由其匹配主张的证据授权。此前该指标只由
    # graph 写一条 warning 日志，实测 9/43 句错配既不阻断也不降级（规则 5）。
    consistency = state.get("claim_citation_consistency") or {}
    mismatched_sentences = int(consistency.get("inconsistent_sentences") or 0)
    if not mismatched_sentences:
        return
    consistency_rate = float(consistency.get("consistency_rate") or 0.0)
    consistency_samples = [
        str(item.get("sentence") or "")[:120]
        for item in consistency.get("inconsistent_samples") or []
    ][:3]
    # 引用错配不是可按总体比例稀释的软质量指标：哪怕只有一句，引用也没有
    # 获得对应主张的证据授权，必须阻断交付并触发定点修复。
    issues.append(
        {
            "code": "claim_citation_consistency_not_met",
            "message": (
                f"正文引用与主张授权证据的一致率为 {consistency_rate:.1%}，"
                f"有 {mismatched_sentences} 句引用了未由匹配主张授权的文献"
            ),
            "details": consistency_samples,
        }
    )
    recovery.append("按主张计划重新分配引用，或移除未获授权的引用后重新生成")


def _check_deliverable_and_section_structure(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
) -> None:
    """检查章节降级失败与交付物结构/边界校验结果。"""
    invalid_deliverables = [
        validation
        for validation in state.get("deliverable_validation") or []
        if not validation.get("valid", False)
    ]
    failed_sections = [
        item
        for run in state.get("writer_section_diagnostics") or []
        for item in run.get("sections") or []
        if item.get("status") in {"evidence_limited", "fallback"}
    ]
    if failed_sections:
        issues.append(
            {
                "code": "section_generation_failed",
                "message": "部分章节未能完成可靠改写，已按证据边界降级",
                "details": [
                    {
                        "section_id": item.get("section_id"),
                        "status": item.get("status"),
                        "errors": item.get("errors") or [],
                    }
                    for item in failed_sections
                ],
            }
        )
        recovery.append("仅重写失败章节，或补充该章节所需证据后重新生成")
    if invalid_deliverables:
        invalid_section_ids = list(
            dict.fromkeys(
                section_id
                for validation in invalid_deliverables
                for section_id in [
                    *[
                        str(finding.get("section_id") or "")
                        for finding in (validation.get("metrics") or {}).get(
                            "section_evidence_floors"
                        )
                        or []
                        if finding.get("section_id") and finding.get("status") != "ok"
                    ],
                    *[
                        str(value)
                        for value in (validation.get("metrics") or {}).get(
                            "duplicate_section_ids"
                        )
                        or []
                        if value
                    ],
                ]
                if section_id
            )
        )
        issues.append(
            {
                "code": "deliverable_structure_invalid",
                "message": "交付物结构或写作边界检查未通过",
                "details": {
                    "section_ids": invalid_section_ids,
                    "errors": [
                        error
                        for item in invalid_deliverables
                        for error in item.get("errors") or []
                    ],
                },
            }
        )
        recovery.append("修复章节、主题、引用或越权表述后重新验证")


def _collect_coverage_and_route_warnings(
    state: "ResearchAgentState",
    warnings: list[dict[str, Any]],
) -> None:
    """汇总引用数量缺口与路线/章节级证据缺口非阻断警告。"""
    # 引用数量缺口：成文后实际引用数低于用户要求时显式提示，
    # 避免草稿静默低于“不少于 N 篇”的显式约束。
    required_refs = int(state.get("required_reference_count") or 0)
    reference_count = len(state.get("references") or [])
    if required_refs and reference_count and reference_count < required_refs:
        warnings.append(
            {
                "code": "citation_count_shortfall",
                "message": (
                    f"草稿实际引用 {reference_count} 篇，低于要求的 {required_refs} 篇"
                ),
            }
        )

    # 路线级证据缺口：定向补检索耗尽后仍未达目标的方向如实报告。这些路线随后
    # 由 merge_weak_routes_for_writing 合并，不单独阻断交付。
    route_deficits = [
        item
        for item in (state.get("route_evidence_deficits") or [])
        if int(item.get("core_evidence_deficit") or 0) > 0
    ]
    section_deficits = [
        deficit
        for plan in (state.get("citation_allocation_plans") or [])
        for deficit in (plan.get("section_floor_deficits") or [])
        if deficit
    ]
    if route_deficits or section_deficits:
        details = [
            f"{item.get('route_name') or item.get('route_id')}："
            f"{item.get('core_evidence_count')}/{item.get('target_core_evidence')} 篇"
            for item in route_deficits
        ]
        warnings.append(
            {
                "code": "route_evidence_target_not_met",
                "message": (
                    "以下研究方向的证据篇数未达目标，已按现有证据合并或降级："
                    + "；".join(details)
                    if details
                    else "部分章节的授权证据不足，已按现有证据分配"
                ),
                "routes": route_deficits,
                "sections": section_deficits,
            }
        )


def _finalize_quality_gate_verdict(
    state: "ResearchAgentState",
    issues: list[dict[str, Any]],
    recovery: list[str],
    warnings: list[dict[str, Any]],
) -> None:
    """根据汇总的问题与警告写回最终 ``quality_gate`` 与草稿隔离/释放处置。"""
    issue_codes = {
        str(item.get("code") or "")
        for item in issues
        if isinstance(item, dict) and item.get("code")
    }
    # WHY: 保持从包命名空间局部读取，兼容测试对 synthesis.get_settings 的打桩。
    from app.agent.nodes.synthesis import get_settings

    settings = get_settings()
    requested_count = int(state.get("required_reference_count") or 0)
    valid_count = int(state.get("unique_valid_cited_paper_count") or 0)
    if not (state.get("claim_citation_consistency") or {}):
        valid_count = int(state.get("unique_cited_paper_count") or 0)
    coverage_ratio = (
        valid_count / requested_count if requested_count > 0 else 1.0
    )
    from app.agent.delivery import draft_first

    reference_best_effort_release = bool(
        draft_first(state)
        and settings.enable_reference_coverage_best_effort_release
        and state.get("best_effort_on_failure") is not False
        and (state.get("generation_quality") or {}).get("passed") is True
        and (state.get("citation_validation") or {}).get("valid") is True
        and (
            not state.get("claim_plans")
            or bool(state.get("claim_citation_consistency"))
        )
        and issue_codes == {"minimum_cited_references_not_met"}
        and coverage_ratio >= float(settings.reference_coverage_best_effort_ratio)
    )
    if reference_best_effort_release:
        # WHY: 原始 required_reference_count 不变，门禁仍为未通过；这里只在
        # 没有其他质量失败且最终有效引用达到比例时释放 partial 草稿，
        # 避免篇数缺口隐藏已验证正文，也不稀释主张或引用正确性问题。
        warnings.append(
            {
                "code": "reference_coverage_best_effort_released",
                "message": (
                    f"有效引用覆盖率为 {coverage_ratio:.1%}（{valid_count}/{requested_count}），"
                    f"达到最佳可用草稿阈值 {float(settings.reference_coverage_best_effort_ratio):.1%}；"
                    "原始引用篇数要求仍未完全满足"
                ),
                "requested": requested_count,
                "actual": valid_count,
                "coverage_ratio": coverage_ratio,
                "threshold": float(settings.reference_coverage_best_effort_ratio),
            }
        )

    if issues:
        draft = (
            state.get("review")
            or state.get("related_work")
            or state.get("introduction")
            or ""
        )
        if draft:
            state["quarantined_draft"] = draft
        state["generation_blocked"] = True
        automatic_count_allowed = bool(
            not state.get("automatic_best_effort_generation")
            or not state.get("max_papers_explicit")
            or requested_count <= 0
            or coverage_ratio >= float(settings.reference_coverage_best_effort_ratio)
        )
        from app.agent.recovery.generation_recovery import draft_has_unsafe_quality

        best_effort_released = not draft_has_unsafe_quality(state, issues) and bool(
            (state.get("best_effort_generation") and automatic_count_allowed)
            or reference_best_effort_release
        )
        state["quality_gate"] = {
            "passed": False,
            "draft_available": bool(draft),
            "draft_released": best_effort_released and bool(draft),
            "draft_disposition": (
                "released_best_effort"
                if best_effort_released and draft
                else "quarantined"
            )
            if draft
            else "none",
            "partial_success": best_effort_released and bool(draft),
            "reference_coverage_best_effort_release": reference_best_effort_release,
            "reference_coverage_ratio": coverage_ratio,
            "reference_coverage_threshold": float(
                settings.reference_coverage_best_effort_ratio
            ),
            "phase": "post_generation",
            "blocking_issues": issues,
            "warnings": warnings,
            "recovery_options": list(dict.fromkeys(recovery)),
        }
    else:
        state["quality_gate"] = {
            "passed": True,
            "draft_available": bool(state.get("review")),
            "draft_released": True,
            "draft_disposition": "approved",
            "partial_success": False,
            "phase": "post_generation",
            "blocking_issues": [],
            "warnings": warnings,
            "recovery_options": [],
        }


def _apply_final_quality_gate(state: "ResearchAgentState") -> None:
    """聚合生成后验证结果；失败时隔离草稿而不是继续正式交付。"""
    if _should_preserve_pre_generation_gate(state):
        return

    issues: list[dict[str, Any]] = []
    recovery: list[str] = []
    warnings: list[dict[str, Any]] = []

    # WHY: 规则执行顺序决定 blocking_issues/warnings/recovery_options 的稳定顺序，
    # 不可随意重排；由 tests/test_quality_gate_snapshots.py 锁死。
    _check_prior_claim_verification(state, issues, recovery)
    _check_best_effort_generation_flag(state, issues)
    _check_minimum_cited_references(state, issues, recovery)
    _check_citation_scope(state, issues, recovery)
    _check_language_coverage(state, issues, recovery)
    _check_final_text_integrity(state, issues, recovery)
    _check_citation_validation(state, issues, recovery, warnings)
    _check_claim_evidence_quality(state, issues, recovery, warnings)
    _check_claim_citation_consistency(state, issues, recovery)
    _check_deliverable_and_section_structure(state, issues, recovery)
    _collect_coverage_and_route_warnings(state, warnings)
    _finalize_quality_gate_verdict(state, issues, recovery, warnings)


def _global_gate_warning_banner(state: "ResearchAgentState") -> str:
    """渲染全局证据门的阻断缺口提示；只展示 blocking 缺口。

    non_blocking 缺口不在此展示，仍可通过 API 的 global_evidence_gate 字段读取。
    """
    gate = state.get("global_evidence_gate") or {}
    if gate.get("status") != "EVALUATED" or gate.get("passed", True):
        return ""
    lines = []
    for deficit in gate.get("deficits") or []:
        if deficit.get("severity") != "blocking":
            continue
        d_type = deficit.get("type")
        if d_type == "citation_count":
            lines.append(
                f"检索到 {deficit.get('available')}/{deficit.get('required')} 篇论文，"
                "未满足引用数量要求。"
            )
        elif d_type == "recency":
            lines.append(
                f"仅 {deficit.get('available')}/{deficit.get('required')} 篇论文落在要求的年份范围内"
                f"（{state.get('start_year')}-{state.get('end_year')}）。"
            )
        elif d_type == "route_coverage":
            lines.append("研究路线证据分布明显不均，部分路线支撑论文过少。")
        elif d_type == "quality":
            lines.append(f"同行评审论文占比约 {deficit.get('ratio', 0):.0%}，未达到要求。")
    non_blocking = sum(
        1 for d in gate.get("deficits") or [] if d.get("severity") != "blocking"
    )
    if non_blocking:
        lines.append(f"另有 {non_blocking} 项非阻断性提示。")
    if not lines:
        return ""
    body = "\n".join(f"> {line}" for line in lines)
    return (
        "\n\n> ⚠️ **全局证据门提示（部分满足）**\n>\n"
        f"{body}\n>\n"
        "> 综述已按现有证据继续生成；建议补充检索或调整要求后重新生成。\n\n"
    )
