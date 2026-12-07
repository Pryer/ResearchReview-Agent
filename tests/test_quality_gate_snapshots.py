"""`_apply_final_quality_gate` 拆分前录制的逐字段输出快照与规则顺序回归测试。

覆盖全部 12 组门禁规则及最终裁决路径：预生成保留、旧验证器版本、best-effort、
最低引用篇数、范围过滤、双语覆盖、正文完整性、引用/元数据校验、主张支持率、
主张引用一致性、章节/交付物结构、缺口预警、以及草稿隔离与最佳可用释放。
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

from app.agent.nodes.synthesis import _apply_final_quality_gate
from app.tools.verify_claims import _ENTAILMENT_VERIFIER_VERSION


def _valid_review_text() -> str:
    return (
        "# 研究综述\n\n"
        "## 1. 背景\n"
        "检索增强生成能够结合外部语料提升开放域问答的事实一致性 [1]。\n\n"
        "## 2. 方法\n"
        "双塔稠密检索与重排模块协同工作以降低大语言模型的幻觉风险 [2]。\n"
    )


def test_snapshot_approved_clean_review():
    state = {
        "intent": "literature_review",
        "review": _valid_review_text(),
        "references": ["[1] Paper A.", "[2] Paper B."],
        "reference_papers": [
            {"paper_id": "p1", "title": "Retrieval-Augmented Generation", "year": 2022},
            {"paper_id": "p2", "title": "检索增强生成综述", "year": 2023},
        ],
        "paper_cards": [
            {"paper_id": "p1", "evidence_state": {"access_level": "full_text"}},
            {"paper_id": "p2", "evidence_state": {"access_level": "full_text"}},
        ],
        "language_coverage_target": {"enabled": True, "minimum_zh": 1, "minimum_en": 1},
        "citation_validation": {"valid": True, "metadata_quality_valid": True},
        "claim_verification": {
            "verifier_version": _ENTAILMENT_VERIFIER_VERSION,
            "claims": [{"claim_id": "c1", "issues": []}],
        },
        "generation_quality": {
            "passed": True,
            "support_rate": 0.95,
            "unverified_claims": 0,
            "verified_unsupported_claims": 0,
        },
        "claim_citation_consistency": {
            "inconsistent_sentences": 0,
            "consistency_rate": 1.0,
        },
        "deliverable_validation": [{"valid": True, "errors": []}],
        "required_reference_count": 2,
        "max_papers_explicit": True,
        "unique_valid_cited_paper_count": 2,
    }
    _apply_final_quality_gate(state)
    assert state["language_coverage"]["satisfied"] is True
    assert state["final_review_integrity"]["valid"] is True
    assert state["quality_gate"] == {
        "passed": True,
        "draft_available": True,
        "draft_released": True,
        "draft_disposition": "approved",
        "partial_success": False,
        "phase": "post_generation",
        "blocking_issues": [],
        "warnings": [],
        "recovery_options": [],
    }


def test_snapshot_preserves_pre_generation_internal_error_even_under_best_effort():
    pre_gate = {
        "passed": False,
        "phase": "pre_generation",
        "blocking_issues": [
            {"code": "stale_evidence_snapshot", "message": "快照过期"}
        ],
    }
    state = {
        "intent": "literature_review",
        "best_effort_generation": True,
        "review": _valid_review_text(),
        "quality_gate": copy.deepcopy(pre_gate),
    }
    _apply_final_quality_gate(state)
    assert state["generation_blocked"] is True
    assert state["quality_gate"] == pre_gate


def test_snapshot_multi_rule_ordering_and_quarantine():
    """多条规则同时命中时，blocking_issues / warnings / recovery_options 保持确定性顺序。"""
    review = _valid_review_text()
    state = {
        "intent": "literature_review",
        "review": review,
        "references": ["[1] Paper A."],
        "reference_papers": [
            {"paper_id": "p1", "title": "Unrelated Cooking Topic", "year": 2022},
        ],
        "selected_scope": {
            "include_terms": ["retrieval"],
            "exclude_terms": ["cooking"],
        },
        "language_coverage_target": {"enabled": True, "minimum_zh": 1, "minimum_en": 1},
        "required_reference_count": 5,
        "max_papers_explicit": True,
        "unique_valid_cited_paper_count": 1,
        "claim_verification": {
            "verifier_version": "legacy-v0",
            "claims": [
                {
                    "claim_id": "c-unverified",
                    "verification_status": "not_completed",
                    "issues": ["source_unverified"],
                }
            ],
        },
        "citation_validation": {
            "valid": False,
            "metadata_quality_valid": False,
            "unknown_publication_status": [{"paper_id": "p1"}],
            "incomplete_metadata": ["p1:year"],
            "missing_citations": ["[99]"],
            "suggestions": ["fix [99]"],
        },
        "paper_cards": [
            {"paper_id": "p1", "evidence_state": {"access_level": "full_text"}},
        ],
        "generation_quality": {
            "passed": False,
            "support_rate": 0.4,
            "unverified_claims": 1,
            "verified_unsupported_claims": 2,
            "verification_coverage": 0.5,
        },
        "claim_citation_consistency": {
            "inconsistent_sentences": 1,
            "consistency_rate": 0.8,
            "inconsistent_samples": [{"sentence": "错配句样本"}],
        },
        "writer_section_diagnostics": [
            {
                "sections": [
                    {"section_id": "sec_1", "status": "fallback", "errors": ["err"]}
                ]
            }
        ],
        "deliverable_validation": [
            {
                "valid": False,
                "errors": ["missing heading"],
                "metrics": {
                    "section_evidence_floors": [
                        {"section_id": "sec_1", "status": "short"}
                    ]
                },
            }
        ],
        "route_evidence_deficits": [
            {
                "route_id": "r1",
                "route_name": "稠密检索",
                "core_evidence_count": 1,
                "target_core_evidence": 3,
                "core_evidence_deficit": 2,
            }
        ],
    }

    _apply_final_quality_gate(state)
    gate = state["quality_gate"]

    assert state["quarantined_draft"] == review
    assert state["generation_blocked"] is True
    assert gate["passed"] is False
    assert gate["draft_available"] is True
    assert gate["draft_released"] is False
    assert gate["draft_disposition"] == "quarantined"
    assert gate["partial_success"] is False
    assert gate["phase"] == "post_generation"

    assert [item["code"] for item in gate["blocking_issues"]] == [
        "claim_verification_incomplete",
        "claim_evidence_quality_not_met",
        "minimum_cited_references_not_met",
        "citation_scope_not_met",
        "language_coverage_not_met",
        "citation_metadata_not_verified",
        "invalid_citations",
        "claim_verification_incomplete",
        "claim_evidence_quality_not_met",
        "claim_citation_consistency_not_met",
        "section_generation_failed",
        "deliverable_structure_invalid",
    ]
    assert [item["code"] for item in gate["warnings"]] == [
        "publication_status_unknown",
        "citation_count_shortfall",
        "route_evidence_target_not_met",
    ]
    assert gate["recovery_options"] == [
        "按当前证据规则重新核验正文",
        "补充独立原文或完整上下文，或删除对应主张",
        "在原范围和年份内补充检索与证据",
        "经用户确认降低最低引用篇数",
        "移除越界引用并从已确认范围内重新分配证据",
        "按缺失语言补充检索与证据卡片，并重新执行引用分配",
        "补齐题名、作者、年份、来源及稳定标识后重新生成参考文献",
        "修复引用映射和参考文献元数据后重新验证",
        "保留当前正文与已完成判定，仅重试未完成的语义主张验证",
        "删除、弱化或补证后重新执行逐句主张验证",
        "按主张计划重新分配引用，或移除未获授权的引用后重新生成",
        "仅重写失败章节，或补充该章节所需证据后重新生成",
        "修复章节、主题、引用或越权表述后重新验证",
    ]


def test_snapshot_reference_best_effort_release_in_draft_first(monkeypatch):
    """仅篇数缺口且达覆盖率阈值时，在 draft_first 模式下释放 partial 草稿。"""
    monkeypatch.setattr(
        "app.agent.nodes.synthesis.get_settings",
        lambda: SimpleNamespace(
            enable_reference_coverage_best_effort_release=True,
            reference_coverage_best_effort_ratio=0.75,
        ),
    )
    review = _valid_review_text()
    state = {
        "intent": "literature_review",
        "delivery_mode": "draft_first",
        "review": review,
        "references": ["[1] A", "[2] B", "[3] C"],
        "required_reference_count": 4,
        "max_papers_explicit": True,
        "unique_valid_cited_paper_count": 3,
        "citation_validation": {"valid": True, "metadata_quality_valid": True},
        "generation_quality": {
            "passed": True,
            "support_rate": 0.9,
            "unverified_claims": 0,
            "verified_unsupported_claims": 0,
        },
        "claim_citation_consistency": {
            "inconsistent_sentences": 0,
            "consistency_rate": 1.0,
        },
        "deliverable_validation": [{"valid": True, "errors": []}],
        "paper_cards": [
            {"paper_id": f"p{i}", "evidence_state": {"access_level": "full_text"}}
            for i in range(3)
        ],
    }

    _apply_final_quality_gate(state)
    gate = state["quality_gate"]

    assert gate["passed"] is False
    assert gate["draft_released"] is True
    assert gate["draft_disposition"] == "released_best_effort"
    assert gate["partial_success"] is True
    assert gate["reference_coverage_best_effort_release"] is True
    assert gate["reference_coverage_ratio"] == 0.75
    assert [i["code"] for i in gate["blocking_issues"]] == [
        "minimum_cited_references_not_met"
    ]
    assert [w["code"] for w in gate["warnings"]] == [
        "citation_count_shortfall",
        "reference_coverage_best_effort_released",
    ]


def test_snapshot_abstract_dominant_support_rate_downgrades_to_warning(monkeypatch):
    """摘要主导且支持率高于摘要阈值时，未支持主张降级为警告而非阻断。"""
    monkeypatch.setattr(
        "app.agent.nodes.synthesis.get_review_threshold_policy",
        lambda: SimpleNamespace(
            synthesis_abstract_dominance=0.5,
            synthesis_abstract_support_rate=0.6,
            synthesis_fulltext_support_rate=0.85,
        ),
    )
    state = {
        "intent": "literature_review",
        "review": _valid_review_text(),
        "paper_cards": [
            {"paper_id": "p1", "evidence_state": {"access_level": "abstract"}},
            {"paper_id": "p2", "evidence_state": {"access_level": "abstract"}},
        ],
        "citation_validation": {"valid": True, "metadata_quality_valid": True},
        "generation_quality": {
            "passed": True,
            "support_rate": 0.7,
            "unverified_claims": 0,
            "verified_unsupported_claims": 1,
        },
        "deliverable_validation": [{"valid": True, "errors": []}],
    }

    _apply_final_quality_gate(state)
    gate = state["quality_gate"]
    assert gate["passed"] is True
    assert gate["blocking_issues"] == []
    assert [w["code"] for w in gate["warnings"]] == ["claim_evidence_quality_low"]
