"""单次补检索与分析结算；角色之间始终返回 Main，不嵌套整条生成链。"""
from __future__ import annotations

from app.agent.execution_budget import check_execution, consume
from app.agent.recovery.recovery_loop import (
    _append_recovery_history,
    _record_route_evidence_deficits,
    _refresh_evidence_snapshot,
    _route_core_counts,
)
from app.core.config import get_settings


def search_once(state, *, search, rank, should_cancel=None):
    from app.agent.recovery.evidence_recovery import targeted_search_kind
    from app.agent.recovery.generation_recovery import recovery_action_count
    kind = targeted_search_kind(state)
    if not kind:
        raise ValueError("targeted search is unavailable in current state")
    settings = get_settings()
    decision = state.get("recovery_decision") or {}
    if kind == "route" and (decision.get("action") not in {"TARGETED_SEARCH", "QUERY_FILTER_REVISION"}
                             or not decision.get("queries")):
        raise ValueError("route search requires queries diagnosed by Analysis and selected by Main")
    active = state.get("active_quality_recovery") or {}
    # WHY: Main已通过统一恢复账本预留本轮时不重复扣费；普通路线恢复保留原计数。
    reserved = active.get("origin") == "main" and active.get("action") == "TARGETED_SEARCH"
    if not reserved:
        consume("recovery")
        state["recovery_action_count"] = recovery_action_count(state) + 1
    pending = {
        "kind": kind, "decision": dict(decision),
        "before_card_ids": [str(card.get("paper_id")) for card in state.get("paper_cards") or []],
        "coverage_before": float((state.get("evidence_gap_report") or {}).get("coverage_score") or 0),
        "core_before": _route_core_counts(state),
    }
    if kind == "citation":
        if decision.get("queries"):
            state["keywords"]=list(dict.fromkeys([*decision["queries"],*(state.get("keywords") or [])]))
            state.setdefault("search_branches",[]).append({"branch_type":"citation_gap_recovery",
                "queries":list(decision["queries"]),"constraint_level":"targeted_recovery"})
        state["citation_gap_repair_attempted"] = True
        state["_citation_gap_repair_previous_cited"] = int(state.get("unique_cited_paper_count") or 0)
        state["citation_shortfall_count"] = max(0, int(state.get("required_reference_count") or 0)
                                                - int(state.get("unique_cited_paper_count") or 0))
    else:
        queries = list(dict.fromkeys(str(q).strip() for q in decision["queries"] if str(q).strip()))
        round_number = int(state.get("recovery_round") or 0) + 1
        state["recovery_round"] = round_number
        attempts = dict(state.get("route_recovery_attempts") or {})
        for route_id in decision.get("affected_route_ids") or []:
            attempts[route_id] = int(attempts.get(route_id) or 0) + 1
        state["route_recovery_attempts"] = attempts
        state["keywords"] = list(dict.fromkeys([*(state.get("keywords") or []), *queries]))
        state.setdefault("search_branches", []).append({
            "branch_type": f"evidence_recovery_{round_number}", "queries": queries,
            "required_concepts": decision.get("missing_constraints") or [],
            "rationale": decision.get("reason") or "route evidence recovery",
            "constraint_level": "targeted_recovery", "affected_route_ids": decision.get("affected_route_ids") or [],
        })
    state["incremental_retrieval"] = True
    state["incremental_search_window"] = {key: state[key] for key in ("start_year", "end_year") if state.get(key) is not None}
    state["incremental_required_new_evidence"] = settings.evidence_recovery_min_new_evidence
    state["last_search_new_results"] = 0
    state["pending_evidence_recovery"] = pending
    frozen_routes = kind == "prewriting" or (kind == "route" and "candidate_routes" in state)
    if frozen_routes:
        from app.agent.action_registry import admitted_ranked_papers
        from app.agent.nodes.base import _paper_identity_key

        retained = admitted_ranked_papers(state)
        state["incremental_new_paper_keys"] = []
    check_execution()
    search(state, should_cancel=should_cancel)
    check_execution()
    if int(state.get("last_search_new_results") or 0) > 0:
        rank(state)
        if frozen_routes:
            newly_admitted = admitted_ranked_papers(state)
            new_keys = {_paper_identity_key(paper) for paper in newly_admitted}
            state["ranked_papers"] = [
                *newly_admitted, *(paper for paper in retained if _paper_identity_key(paper) not in new_keys),
            ]
    if kind == "prewriting":
        old_details = {_paper_identity_key(paper) for paper in state.get("paper_details") or []}
        pending["no_new_materials"] = not any(
            _paper_identity_key(paper) not in old_details for paper in admitted_ranked_papers(state)
        )
    # WHY: 新论文只能提交为候选；详情、证据与写作由 Main 另行委派，预算不跨检查点重置。


def settle_after_analysis(state):
    """新证据经过路线分析后才结算边际收益，不能把搜索命中数当证据数。"""
    from app.agent.nodes import diagnose_evidence_gaps_node, global_evidence_gate_node
    from app.agent.recovery.evidence_recovery import count_new_relevant_evidence
    from app.schemas.recovery_schema import RecoveryAction, RecoveryStatus
    pending = state.get("pending_evidence_recovery")
    if not pending:
        return
    settings = get_settings()
    _refresh_evidence_snapshot(state)
    has_routes = state.get("route_decisions") is not None and state.get("route_validation_report") is not None
    diagnose_routes = pending["kind"] == "route" or has_routes
    if diagnose_routes:
        diagnose_evidence_gaps_node(state, llm=None)
    if diagnose_routes and (state.get("evidence_gap_report") or {}).get("diagnosis_source") == "failed":
        from app.agent.nodes.planning import recovery_controller_node

        recovery_controller_node(state)
        state["evidence_recovery_status"] = RecoveryStatus.DEGRADED.value
        _append_recovery_history(state, round=int(state.get("recovery_round") or 0),
            action=RecoveryAction(pending["decision"].get("action") or RecoveryAction.TARGETED_SEARCH),
            status=RecoveryStatus.DEGRADED,
            affected_route_ids=pending["decision"].get("affected_route_ids") or [],
            queries=pending["decision"].get("queries") or [], stop_reason=state["recovery_decision"]["reason"])
    elif pending["kind"] == "quality":
        new_cards = [c for c in state.get("paper_cards") or []
                     if str(c.get("paper_id")) not in pending["before_card_ids"]
                     and c.get("quality_status") != "invalid" and c.get("evidence_spans")]
        state["evidence_recovery_status"] = (RecoveryStatus.RECOVERABLE.value if new_cards
                                             else RecoveryStatus.EXHAUSTED.value)
        _append_recovery_history(state, round=int(state.get("recovery_round") or 0),
            action=RecoveryAction.TARGETED_SEARCH, status=RecoveryStatus(state["evidence_recovery_status"]),
            affected_route_ids=[], queries=pending["decision"].get("queries") or [],
            new_evidence=len(new_cards), new_relevant_evidence=len(new_cards),
            coverage_before=0, coverage_after=0, coverage_gain=0,
            query_novelty=0, stop_reason="" if new_cards else "补检索没有新增可用内容证据")
    elif pending["kind"] == "route":
        decision = pending["decision"]
        validation = state.get("route_validation_report") or {}
        after_coverage = float((validation.get("coverage") or {}).get("evidence_understood_rate") or 0)
        new_ids = sorted({str(c.get("paper_id")) for c in state.get("paper_cards") or []}
                         - set(pending["before_card_ids"]))
        core_after = _route_core_counts(state)
        attempts = state.get("route_recovery_attempts") or {}
        progress = {route: {
            "target": int((decision.get("route_targets") or {}).get(route) or 0),
            "core_before": int(pending["core_before"].get(route) or 0),
            "core_after": int(core_after.get(route) or 0),
            "new_relevant": count_new_relevant_evidence(validation, new_ids, route_id=route),
            "attempts": int(attempts.get(route) or 0),
        } for route in decision.get("affected_route_ids") or []}
        gain = after_coverage - pending["coverage_before"]
        unmet = any(p["target"] and p["core_after"] < p["target"] for p in progress.values())
        from app.schemas.recovery_schema import RouteGapType
        remaining = {gap.get("route_id", "") for gap in (state.get("evidence_gap_report") or {}).get("gaps") or []
                     if gap.get("gap_type") in {RouteGapType.SEARCH_COVERAGE_GAP.value,
                                               RouteGapType.SEARCH_PRECISION_GAP.value}}
        status, reason = RecoveryStatus.RECOVERABLE, ""
        if not remaining and not unmet:
            status, reason = RecoveryStatus.NOT_REQUIRED, "route evidence gaps resolved"
        elif "candidate_routes" in state:
            for route_id, result in progress.items():
                if route_id in remaining and result["core_after"] <= result["core_before"]:
                    # A weak route can stop independently of other routes in the same search.
                    result["no_progress"] = int(result["new_relevant"] < settings.evidence_recovery_min_new_evidence
                                                or gain < settings.evidence_recovery_min_coverage_gain)
        elif sum(p["new_relevant"] for p in progress.values()) < settings.evidence_recovery_min_new_evidence:
            status, reason = RecoveryStatus.EXHAUSTED, "new route-bound evidence below marginal-gain minimum"
        elif gain < settings.evidence_recovery_min_coverage_gain:
            status, reason = RecoveryStatus.EXHAUSTED, "coverage gain below marginal-gain minimum"
        state["route_recovery_progress"] = {**(state.get("route_recovery_progress") or {}), **progress}
        state["evidence_recovery_status"] = status.value
        _append_recovery_history(state, round=int(state.get("recovery_round") or 0),
            action=RecoveryAction(decision["action"]), status=status,
            affected_route_ids=list(progress), queries=decision.get("queries") or [],
            new_evidence=len(new_ids), new_relevant_evidence=count_new_relevant_evidence(validation, new_ids),
            coverage_before=pending["coverage_before"], coverage_after=after_coverage, coverage_gain=gain,
            query_novelty=float(decision.get("query_novelty") or 0), stop_reason=reason, route_progress=progress)
    if state.get("paper_details") and settings.enable_global_evidence_gate:
        global_evidence_gate_node(state)
    _record_route_evidence_deficits(state)
    for field in ("pending_evidence_recovery", "incremental_retrieval", "incremental_search_window",
                  "incremental_required_new_evidence", "_citation_gap_repair_previous_cited"):
        state.pop(field, None)
    state["citation_shortfall_count"] = 0
