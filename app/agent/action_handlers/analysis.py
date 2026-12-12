"""证据缺口诊断、范围修订、证据卡提取和路线分析动作。"""

from __future__ import annotations

from typing import Any

from app.agent.action_handlers import ActionHandlerContext
from app.agent.state import ResearchAgentState


def handle_diagnose_evidence_gaps(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph
    from app.agent.nodes import diagnose_evidence_gaps_node, recovery_controller_node
    from app.agent.recovery.evidence_recovery import route_recovery_stop_reason

    diagnostic_llm = (
        None if "candidate_routes" in current and route_recovery_stop_reason(current)
        else graph._role_llm(ctx.llm, "analysis")
    )
    diagnose_evidence_gaps_node(current, llm=diagnostic_llm)
    recovery_controller_node(current)
    if (current.get("evidence_gap_report") or {}).get("diagnosis_source") == "failed":
        current["evidence_recovery_status"] = current["recovery_decision"]["status"]
        current.pop("quality_recovery_decision", None)
        return
    if "candidate_routes" in current and current.get("recovery_decision"):
        from app.agent.recovery.recovery_loop import _record_route_evidence_deficits

        current["evidence_recovery_status"] = current["recovery_decision"]["status"]
        _record_route_evidence_deficits(current)
    from app.agent.recovery.quality_feedback import diagnose_quality_recovery
    diagnose_quality_recovery(current)


def handle_revise_scope(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph
    from app.agent.execution_budget import consume
    from app.agent.nodes import scope_revision_node
    from app.agent.recovery.evidence_recovery import route_recovery_stop_reason
    from app.agent.recovery.generation_recovery import recovery_action_count
    from app.agent.recovery.recovery_loop import refresh_recovery_queries_from_framework
    if (route_recovery_stop_reason(current)
            or int(current.get("scope_revision_count") or 0) >= ctx.settings.evidence_recovery_max_scope_revisions
            or (current.get("recovery_decision") or {}).get("action") != "SCOPE_REVISION"):
        raise ValueError("scope revision is not authorized")
    consume("recovery")
    current["recovery_action_count"] = recovery_action_count(current) + 1
    scope_revision_node(current, llm=graph._role_llm(ctx.llm, "analysis"))
    if not current.get("scope_revision_failed"):
        refresh_recovery_queries_from_framework(current)
        current.pop("recovery_decision", None)


def handle_extract_paper_cards(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph

    card_llm = graph._role_llm(ctx.llm, "analysis")
    graph.extract_card_node(current, llm=card_llm, should_cancel=ctx.should_cancel)
    pending = current.get("pending_evidence_recovery") or {}
    if pending.get("kind") in {"route", "prewriting"}:
        pending["cards_extracted"] = True


def handle_validate_routes(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph

    graph.validate_routes_node(current, llm=graph._role_llm(ctx.llm, "analysis"))
    evidence_first = "candidate_routes" in current
    if not evidence_first and not any(route.get("paper_ids") for route in (current.get("validated_routes") or [])):
        # WHY: 恢复动作可能强制先重验路线；没有可写路线时，仍须在同一
        # 授权动作内建立证据驱动的回退分类，随后才能重建主张授权。
        graph.cluster_node(
            current,
            llm=graph._role_llm(ctx.llm, "analysis") if ctx.settings.enable_llm_clustering else None,
        )
    from app.agent.recovery.delegation_recovery import settle_after_analysis
    if (current.get("pending_evidence_recovery") or {}).get("kind") != "prewriting":
        settle_after_analysis(current)
    if evidence_first and (current.get("evidence_gap_report") or {}).get("diagnosis_source") != "failed":
        # WHY: 新证据一轮结算后，恢复决策必须基于新报告和已执行查询重算。
        current.pop("recovery_decision", None)


def handle_cluster_papers(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph
    from app.agent.candidate_routes import build_candidate_routes, uses_candidate_routes

    if "candidate_routes" in current:
        return
    graph.cluster_node(
        current,
        llm=graph._role_llm(ctx.llm, "analysis") if ctx.settings.enable_llm_clustering else None,
    )
    if uses_candidate_routes(current):
        current["candidate_taxonomy"] = current.get("dynamic_taxonomy") or {}
        current["candidate_routes"] = build_candidate_routes(current)
        current.pop("route_validation_report", None)
        current.pop("evidence_gap_report", None)
        current.pop("recovery_decision", None)
