"""路线验证与聚类节点（validate_routes_node / cluster_node）。"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from app.agent.decorators import node, optional, provides, requires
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
from app.core.config import get_review_threshold_policy, get_settings
from app.core.logger import get_logger
from app.schemas.paper_schema import SourceDiagnostic

if TYPE_CHECKING:
    from app.agent.state import ResearchAgentState

logger = get_logger(__name__)



@node(name="validate_routes", category="generation", description="用检索证据验证和修正候选路线")
@requires("paper_cards")
@provides("validated_routes", "route_decisions", "route_validation_report")
@optional("provisional_framework", "canonical_topic", "dynamic_taxonomy", "taxonomy_validation")
def validate_routes_node(state: "ResearchAgentState", llm=None) -> "ResearchAgentState":
    """验证候选路线的证据。已有聚类候选时沿用其定义和 ID。"""
    t0 = time.time()
    provisional = state.get("provisional_framework") or {}
    from app.agent.candidate_routes import route_definitions

    evidence_first = "candidate_routes" in state
    provisional_routes = route_definitions(state)

    if not provisional_routes:
        # 回退：没有候选路线时保持原聚类行为
        logger.info("No provisional routes available, skipping validation")
        state["validated_routes"] = []
        state["route_decisions"] = []
        state["route_validation_report"] = {
            "validated_routes": [],
            "decisions": [],
            "coverage": {},
            "assignment_map": {},
        }
        append_step(state, "validate_routes", "skipped",
                    output_data={"reason": "no provisional routes"},
                    duration_ms=int((time.time() - t0) * 1000))
        return state

    try:
        from app.agent.provisional_routes import validate_routes_against_evidence

        result = validate_routes_against_evidence(
            provisional_routes,
            state.get("paper_cards") or [],
            llm=llm,
            topic=str(state.get("canonical_topic") or state.get("topic") or ""),
            semantic_frame=state.get("research_semantic_frame") or {},
            **({"preserve_definitions": True} if evidence_first else {}),
        )
        state["validated_routes"] = result.get("validated_routes") or []
        state["route_decisions"] = result.get("decisions") or []
        # 保存完整诊断，供 Evidence Gap Diagnosis 使用。此前只保留最终路线和
        # action，导致 coverage / unassigned / assignment 信息在节点边界丢失。
        state["route_validation_report"] = result
        state["coverage"] = result.get("coverage") or {}
        if evidence_first and not any(route.get("paper_ids") for route in state["validated_routes"]):
            state.pop("dynamic_taxonomy", None)
            state.pop("taxonomy_validation", None)
        prepared_routes = result.get("prepared_routes") or []
        if prepared_routes and not evidence_first:
            state["provisional_framework"] = {
                **provisional,
                "provisional_routes": prepared_routes,
            }

        # 写作读取验证后的路线；诊断继续保留各条路线自己的证据状态。
        if state["validated_routes"]:
            from app.agent.route_validator import merge_weak_routes_for_writing

            writing_routes = merge_weak_routes_for_writing(
                state["validated_routes"], require_overlap=evidence_first,
            )
            themes = []
            assignments = []
            evidence_backed_routes = [
                route for route in writing_routes
                if route.get("paper_ids")
            ]
            route_theme_ids = [
                (str(route["route_id"]) if evidence_first else f"VR{i}", route)
                for i, route in enumerate(evidence_backed_routes, 1)
            ]
            for theme_id, route in route_theme_ids:
                themes.append({
                    "theme_id": theme_id,
                    "name": route.get("name", ""),
                    "description": route.get("research_question", ""),
                    "inclusion_criteria": route.get("core_concepts", []),
                })
            # primary_theme_id 必须唯一：路线 paper_ids 含 cross_route 成员，
            # 逐路线直接写入会让同一论文获得多个“primary”归属，下游
            # synthesize_themes 按该字段聚合后主题互相吞并（实测 5 个主题
            # 各 72-81 篇、两两重叠 65-77 篇），主题节授权面随之铺满全池，
            # 造成跨小节重复引用。
            # 归属判据优先复用路线验证阶段已算出的逐篇最佳匹配
            # （assignment_map[pid]["primary_route"]，基于 token fit 排序），
            # 而不是路线书写顺序；该路线被合并或缺少记录时退回“核心成员
            # 优先 + 路线顺序”的确定性兜底。
            theme_id_by_route = {
                str(route.get("route_id") or ""): theme_id
                for theme_id, route in route_theme_ids
                if route.get("route_id")
            }
            assignment_map = result.get("assignment_map") or {}
            primary_owner: dict[str, str] = {}
            for paper_id, info in assignment_map.items():
                theme_id = theme_id_by_route.get(
                    str((info or {}).get("primary_route") or "")
                )
                if theme_id:
                    primary_owner.setdefault(str(paper_id), theme_id)
            for theme_id, route in route_theme_ids:
                for paper_id in route.get("core_paper_ids") or []:
                    primary_owner.setdefault(str(paper_id), theme_id)
            for theme_id, route in route_theme_ids:
                for paper_id in route.get("paper_ids") or []:
                    primary_owner.setdefault(str(paper_id), theme_id)
            seen_assignment_ids: set[str] = set()
            for theme_id, route in route_theme_ids:
                for paper_id in route.get("paper_ids", []):
                    paper_id = str(paper_id)
                    if paper_id in seen_assignment_ids:
                        continue
                    seen_assignment_ids.add(paper_id)
                    assignments.append({
                        "paper_id": paper_id,
                        "primary_theme_id": primary_owner.get(paper_id, theme_id),
                        "confidence": 0.8,
                    })
            if themes:
                state["dynamic_taxonomy"] = {
                    "organizing_principle": "evidence_validated_routes",
                    "themes": themes,
                    "assignments": assignments,
                }
                state["taxonomy_validation"] = {
                    "valid": True,
                    "requires_revision": False,
                    "status": "valid",
                    "paper_coverage": len(
                        set(a["paper_id"] for a in assignments)
                    ) / max(1, len(state.get("paper_cards") or [])),
                }

        decisions_summary = [
            f"{d.get('action')}: {d.get('route_id', '')} ({d.get('reason', '')})"
            for d in (result.get("decisions") or [])[:10]
        ]
        append_step(
            state, "validate_routes", "success",
            tool_name="validate_routes_against_evidence",
            input_data={"provisional_routes": len(provisional_routes)},
            output_data={
                "validated_count": len(state["validated_routes"]),
                "decisions": decisions_summary,
            },
            duration_ms=int((time.time() - t0) * 1000),
        )
        logger.info(
            "Route validation: %d provisional → %d validated (%d decisions)",
            len(provisional_routes),
            len(state["validated_routes"]),
            len(state["route_decisions"]),
        )
    except Exception as e:
        from app.agent.execution_budget import is_control_exception

        if is_control_exception(e):
            raise
        logger.warning("validate_routes_node failed: %s", e)
        state["validated_routes"] = []
        state["route_decisions"] = []
        state["route_validation_report"] = {
            "validated_routes": [],
            "decisions": [],
            "coverage": {},
            "assignment_map": {},
            "error": str(e),
        }
        append_step(state, "validate_routes", "failed", error=str(e))

    return state




# ============================================================
# Cluster 节点
# ============================================================
@node(name="cluster_papers", category="generation", description="按方法、任务、数据集、年份聚类论文")
@requires("paper_cards", "topic")
@provides("clusters", "dynamic_taxonomy", "taxonomy_validation")
@optional("canonical_topic", "selected_scope", "research_semantic_frame", "force_taxonomy_remediation", "taxonomy_remediation")
def cluster_node(state: "ResearchAgentState", llm=None) -> "ResearchAgentState":
    """按方法、任务、数据集、年份聚类论文。"""
    t0 = time.time()
    try:
        from app.tools.cluster_papers import cluster_papers

        from app.agent.candidate_routes import uses_candidate_routes

        evidence_first = uses_candidate_routes(state)
        scope = dict(state.get("selected_scope") or {})
        research_mode = (state.get("research_semantic_frame") or {}).get("research_mode")
        if research_mode:
            scope["research_mode"] = research_mode
        effective_llm = None if state.get("force_taxonomy_remediation") else llm
        cluster_result = cluster_papers(
            state.get("paper_cards") or [],
            llm=effective_llm,
            topic=state.get("canonical_topic") or state.get("topic", ""),
            scope=scope,
        )
        if not evidence_first:
            cluster_result = _remediate_invalid_taxonomy(state, cluster_result)
        clusters = cluster_result["clusters"]
        state["clusters"] = clusters
        state["dynamic_taxonomy"] = cluster_result["dynamic_taxonomy"]
        state["taxonomy_validation"] = cluster_result["taxonomy_validation"]
        append_step(
            state, "cluster", "success",
            tool_name="cluster_papers",
            input_data={
                "cards": len(state.get("paper_cards") or []),
                "topic": state.get("canonical_topic") or state.get("topic", ""),
                "scope": state.get("selected_scope") or {},
            },
            output_data={
                "clusters": len(clusters),
                "cluster_sample": clusters[:8],
                "taxonomy_validation": state["taxonomy_validation"],
            },
            duration_ms=int((time.time() - t0) * 1000),
        )
    except Exception as e:
        from app.agent.execution_budget import is_control_exception

        if is_control_exception(e):
            raise
        from app.agent.exceptions import LLMGenerationError

        error = LLMGenerationError(str(e), step="cluster", original_error=e)
        logger.error("cluster_node failed: %s", error.message)
        state.setdefault("errors", []).append(f"cluster: {e}")
        append_step(state, "cluster", "failed", error=str(e))
    return state


def _remediate_invalid_taxonomy(
    state: "ResearchAgentState",
    cluster_result: Dict[str, Any],
) -> Dict[str, Any]:
    """在仍满足篇数约束时，排除兜底/碎片主题论文并确定性重建分类。"""
    validation = cluster_result.get("taxonomy_validation") or {}
    taxonomy = cluster_result.get("dynamic_taxonomy") or {}
    themes = taxonomy.get("themes") or []
    problem_theme_ids = {
        str(theme.get("theme_id") or "")
        for theme in themes
        if re.search(r"其他|其它|未分类|other|misc", str(theme.get("name") or ""), re.I)
    }
    problem_theme_ids.update(str(value) for value in validation.get("undersized_theme_ids") or [])
    if not problem_theme_ids:
        return cluster_result
    excluded_ids = {
        str(item.get("paper_id") or "")
        for item in taxonomy.get("assignments") or []
        if str(item.get("primary_theme_id") or "") in problem_theme_ids
    }
    if not excluded_ids:
        return cluster_result

    semantic_frame = state.get("research_semantic_frame") or {}
    protected_ids: set[str] = set()
    if semantic_frame.get("evidence_requirements"):
        from app.agent.evidence_roles import evidence_coverage

        coverage = evidence_coverage(semantic_frame, state.get("paper_cards") or [])
        protected_ids = {
            str(paper_id)
            for ids in coverage.get("matched_paper_ids", {}).values()
            for paper_id in ids
        }
        excluded_ids -= protected_ids
        if not excluded_ids:
            return cluster_result

    remaining_cards = [
        card for card in state.get("paper_cards") or []
        if str(card.get("paper_id") or "") not in excluded_ids
    ]
    usable_remaining = [
        card for card in remaining_cards
        if card.get("quality_status") != "invalid"
        and str((card.get("evidence_state") or {}).get("access_level") or card.get("evidence_source") or "")
        in {"abstract", "partial_full_text", "full_text"}
    ]
    minimum = (
        int(state.get("required_reference_count") or 0)
        if state.get("max_papers_explicit", False)
        else 4
    )
    eligible_remaining_count = len(usable_remaining)
    if semantic_frame.get("evidence_requirements"):
        from app.agent.evidence_roles import citation_eligible_paper_ids

        usable_ids = {
            str(card.get("paper_id") or "") for card in usable_remaining
        }
        eligible_remaining_count = len(
            citation_eligible_paper_ids(semantic_frame, usable_remaining) & usable_ids
        )
    if eligible_remaining_count < max(1, minimum):
        return cluster_result

    from app.tools.cluster_papers import cluster_papers

    rebuilt = cluster_papers(
        remaining_cards,
        llm=None,
        topic=state.get("canonical_topic") or state.get("topic", ""),
        scope=state.get("selected_scope") or {},
    )
    old_validation = cluster_result.get("taxonomy_validation") or {}
    new_validation = rebuilt.get("taxonomy_validation") or {}
    old_errors = len(old_validation.get("errors") or []) + len(old_validation.get("undersized_theme_ids") or [])
    new_errors = len(new_validation.get("errors") or []) + len(new_validation.get("undersized_theme_ids") or [])
    if new_errors >= old_errors and not new_validation.get("valid", False):
        return cluster_result

    state["paper_cards"] = remaining_cards
    state["paper_details"] = [
        paper for paper in state.get("paper_details") or []
        if str(paper.get("paper_id") or "") not in excluded_ids
    ]
    state["taxonomy_remediation"] = {
        "applied": True,
        "excluded_paper_ids": sorted(excluded_ids),
        "excluded_count": len(excluded_ids),
        "protected_direct_evidence_count": len(protected_ids),
        "eligible_remaining_count": eligible_remaining_count,
        "remaining_cards": len(remaining_cards),
        "reason": "fallback_or_undersized_themes",
    }
    append_step(
        state,
        "taxonomy_remediation",
        "success",
        tool_name="deterministic_taxonomy_remediation",
        input_data={
            "problem_theme_ids": sorted(problem_theme_ids),
            "previous_cards": len(state.get("paper_cards") or []) + len(excluded_ids),
        },
        output_data={
            **state["taxonomy_remediation"],
            "taxonomy_validation": new_validation,
        },
        duration_ms=0,
    )
    return rebuilt
