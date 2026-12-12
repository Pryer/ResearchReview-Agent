"""Schedule recovery of an explicit citation minimum before the first draft."""
from app.core.config import get_settings
from app.core.source_capabilities import sanitize_search_keyword

COUNT_ISSUES = {"minimum_references_not_met", "minimum_planned_references_not_met"}


def _search_queries(state):
    from app.agent.recovery.evidence_recovery import (
        _query_tokens,
        _route_query_anchors,
        _scoped_route_candidates,
        query_novelty,
    )

    settings = get_settings()
    history = list(state.get("searched_keywords") or [])
    keys = {frozenset(_query_tokens(query)) for query in history}
    planned = [*(state.get("scope_search_queries") or []), *(state.get("keywords") or []),
               *(state.get("global_recall_queries") or [])]
    for branch in state.get("search_branches") or []:
        if branch.get("constraint_level") != "targeted_recovery":
            planned.extend(branch.get("queries") or [])
    anchors = _route_query_anchors(state)
    routes = state.get("candidate_routes") or []
    deficits = {item["route_id"]: item.get("core_evidence_deficit", 0)
                for item in state.get("route_evidence_deficits") or [] if item.get("route_id")}
    ordered_routes = sorted(routes, key=lambda route: -deficits.get(route["route_id"], 0))
    scoped_queries = []
    for route in ordered_routes:
        scoped_queries.extend(next((
            [query] for query in _scoped_route_candidates(route, anchors)
            if frozenset(_query_tokens(query)) not in keys
        ), []))
    result = []
    # WHY: 已冻结路线的任务只从已知路线择词；背景综述才使用全局检索计划。
    for value in (scoped_queries if routes else planned):
        if isinstance(value, dict):
            value = value.get("keyword") or value.get("query")
        query = sanitize_search_keyword(value)
        key = frozenset(_query_tokens(query or ""))
        if not query or not key or key in keys:
            continue
        if query not in scoped_queries and query_novelty(query, history) < settings.evidence_recovery_min_query_novelty:
            continue
        keys.add(key)
        result.append(query)
        if len(result) >= settings.max_search_keywords:
            break
    return result


def _refresh_ids(state, authorized_ids, limit):
    from app.agent.action_registry import admitted_ranked_papers
    from app.services.evidence_support import independent_spans

    usable = {card.get("paper_id") for card in state.get("paper_cards") or []
              if card.get("quality_status") != "invalid" and independent_spans(card)}
    details = {paper.get("paper_id") for paper in state.get("paper_details") or []}
    return list(dict.fromkeys(
        paper["paper_id"] for paper in admitted_ranked_papers(state)
        if paper.get("paper_id") in details and paper["paper_id"] not in usable | authorized_ids
    ))[:limit]


def remaining_recovery(state):
    from app.agent.recovery.generation_recovery import recovery_action_count

    settings = get_settings()
    ledger = state.get("agent_execution_budget") or {}
    return (recovery_action_count(state) < settings.recovery_total_action_budget
            and ("recovery_limit" not in ledger
                 or int(ledger.get("recovery_used") or 0) < ledger["recovery_limit"]))


def charge_prewriting_recovery(state):
    from app.agent.execution_budget import consume
    from app.agent.recovery.generation_recovery import recovery_action_count

    consume("recovery")
    state["recovery_action_count"] = recovery_action_count(state) + 1


def settle_prewriting_analysis(state):
    from app.agent.context_builder import _prewriting_projection

    journal = state.get("prewriting_recovery") or {}
    phase = journal.get("phase")
    if not phase:
        return
    readiness = _prewriting_projection(state)
    journal["phase"] = ""
    if phase == "refill" and readiness.authorized_reference_count <= journal["before_authorized"]:
        journal["refill_stalled"] = True
    if phase == "search" and (
        readiness.authorized_reference_count <= journal.get("before_authorized", 0)
        and readiness.usable_reference_count <= journal.get("before_usable", 0)
    ):
        journal["search_stalled"] = True
    pending = state.get("pending_evidence_recovery") or {}
    if pending.get("kind") == "prewriting":
        for field in ("pending_evidence_recovery", "incremental_retrieval",
                      "incremental_search_window", "incremental_required_new_evidence",
                      "incremental_new_paper_ids", "incremental_new_paper_keys"):
            state.pop(field, None)
        if (state.get("recovery_decision") or {}).get("kind") == "prewriting":
            state.pop("recovery_decision", None)


def prepare_prewriting_recovery(state, handlers):
    """Return a server-selected operation or record the unmet minimum before Writing."""
    from app.agent.context_builder import _prewriting_projection
    from app.agent.deliverable_router import permits_reference_coverage_writing

    if (state.get("agent_operation_mode") != "initial" or not state.get("max_papers_explicit")
            or state.get("writing_version") or state.get("review")
            or state.get("pending_result_validation") or state.get("active_quality_recovery")
            or state.get("intent") == "search_papers" or not state.get("core_deliverables")
            or not (state.get("claim_plans") or "claim_evidence_gate" in state
                    or "prewriting_recovery" in state)):
        return ""
    pending = state.get("pending_evidence_recovery") or {}
    if pending:
        if pending.get("kind") != "prewriting" or state.get("finalization_phase") != "finalizing":
            return ""
        settle_prewriting_analysis(state)
    readiness = _prewriting_projection(state)
    issues = {issue["code"] for issue in readiness.blocking_issues}
    if not issues or not issues <= COUNT_ISSUES:
        return ""
    journal = state.setdefault("prewriting_recovery", {})
    requested = readiness.requested_minimum_references
    missing = requested - readiness.authorized_reference_count

    # WHY: 先穷尽当前授权证据的用途，再花外部检索预算。阶段随主控检查点持久化。
    settings = get_settings()
    if remaining_recovery(state) and state.get("finalization_phase") != "finalizing":
        if (not journal.get("refill_stalled") and readiness.usable_reference_count >= requested
                and "plan_claims" in handlers):
            journal.update(phase="refill", before_authorized=readiness.authorized_reference_count)
            return "plan_claims"
        if settings.enable_evidence_recovery and state.get("allow_evidence_expansion") is not False:
            from app.agent.claim_plan import claim_authorized_paper_ids

            authorized = claim_authorized_paper_ids(state.get("claim_plans"))
            if not journal.get("refresh_attempted") and {"fetch_metadata", "extract_paper_cards", "plan_claims"} <= handlers.keys():
                refresh_ids = _refresh_ids(state, authorized, missing)
                if refresh_ids:
                    journal.update(phase="refresh", refresh_attempted=True)
                    state["pending_evidence_recovery"] = {"kind": "prewriting", "refresh_paper_ids": refresh_ids}
                    return "fetch_metadata"
            if (not journal.get("search_stalled")
                    and int(state.get("recovery_round") or 0) < settings.evidence_recovery_max_rounds
                    and {"targeted_search", "fetch_metadata", "extract_paper_cards", "plan_claims"} <= handlers.keys()):
                queries = _search_queries(state)
                if queries:
                    journal.update(phase="search", before_authorized=readiness.authorized_reference_count,
                                   before_usable=readiness.usable_reference_count)
                    state["recovery_decision"] = {
                        "kind": "prewriting", "action": "TARGETED_SEARCH", "status": "RECOVERABLE",
                        "queries": queries, "reason": "按原研究范围补足写作授权缺口",
                    }
                    return "targeted_search"

    journal.update(phase="", exhausted=True)
    if permits_reference_coverage_writing(state, readiness):
        return ""
    state["generation_readiness"] = readiness.model_dump(mode="json")
    state["quality_gate"] = {"passed": False, "phase": "pre_generation", "draft_available": False,
                             "draft_released": False, "blocking_issues": readiness.blocking_issues,
                             "recovery_options": readiness.recovery_options}
    return "report_blocked"
