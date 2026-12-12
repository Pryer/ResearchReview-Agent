"""Bounded candidate replenishment before the first evidence extraction."""

from app.agent.execution_budget import consume
from app.agent.nodes.base import _paper_identity_key
from app.core.config import get_settings
from app.utils.deduplicate import deduplicate_papers


def metadata_is_verified(paper, state):
    year = paper.get("year")
    start, end = state.get("start_year"), state.get("end_year")
    return bool(
        paper.get("paper_id") and paper.get("title") and paper.get("authors")
        and not paper.get("_metadata_mismatch") and type(year) is int
        and (not start or year >= start) and (not end or year <= end)
    )


def verified_metadata_keys(state):
    verified = [dict(paper) for paper in state.get("paper_details") or []
                if metadata_is_verified(paper, state)]
    return {_paper_identity_key(paper) for paper in deduplicate_papers(verified)}


def _before_evidence(state):
    return (
        state.get("agent_operation_mode") == "initial"
        and state.get("intent") != "search_papers"
        and state.get("max_papers_explicit")
        and not state.get("paper_cards")
        and not state.get("review")
        and not state.get("pending_result_validation")
        and not state.get("active_quality_recovery")
        and not state.get("pending_evidence_recovery")
    )


def _can_continue(state, progress):
    from app.agent.recovery.generation_recovery import recovery_action_count

    settings = get_settings()
    return (
        settings.enable_evidence_recovery
        and state.get("allow_evidence_expansion") is not False
        and state.get("finalization_phase") != "finalizing"
        and int(progress.get("rounds") or 0) < settings.evidence_recovery_max_rounds
        and recovery_action_count(state) < settings.recovery_total_action_budget
    )


def metadata_search_needed(state):
    progress = state.get("metadata_recovery") or {}
    return (
        _before_evidence(state)
        and progress.get("status") == "shortfall"
        and 0 <= progress["verified_count"] < int(state.get("required_reference_count") or 0)
        and _can_continue(state, progress)
    )


def _complete_round(state, progress, status):
    state["metadata_recovery"] = {**progress, "status": status}
    state.pop("incremental_retrieval", None)
    state.pop("incremental_search_window", None)


def record_metadata_fetch(state):
    if not _before_evidence(state) or "paper_details" not in state:
        return
    progress = state.get("metadata_recovery") or {}
    verified = len(verified_metadata_keys(state))
    required = int(state.get("required_reference_count") or 0)
    state["retrieval_requirement_met"] = verified >= required
    status = "sufficient" if state["retrieval_requirement_met"] else "shortfall"
    # WHY: 按新增核验通过数结算，不把新命中或重复论文计入本轮收益。
    if progress.get("status") == "awaiting_metadata":
        if status == "shortfall" and verified <= progress["verified_count"]:
            status = "no_progress"
        _complete_round(state, {**progress, "verified_count": verified}, status)
    else:
        if progress.get("status") == "no_progress" and status == "shortfall":
            status = "no_progress"
        state["metadata_recovery"] = {**progress, "verified_count": verified, "status": status}


def search_metadata_round(state, *, search):
    from app.agent.action_registry import admitted_ranked_papers
    from app.agent.recovery.generation_recovery import recovery_action_count
    from app.services.retrieval_ranking_service import (
        admission_scope_fingerprint,
        is_semantically_admitted,
    )

    if not metadata_search_needed(state):
        raise ValueError("metadata replenishment is not authorized")
    verified = verified_metadata_keys(state)
    previous = list(state.get("paper_details") or [])
    if not previous:
        previous = admitted_ranked_papers(state)
    required = int(state["required_reference_count"])
    reserve = max(required, int(state.get("retrieval_target") or required))
    # WHY: 只有低于硬下限才补搜；召回按带余量的缺口计算，使用 2 倍上沿。
    if len(verified) >= required:
        record_metadata_fetch(state)
        return
    candidate_limit = 2 * (reserve - len(verified))
    consume("recovery")
    state["recovery_action_count"] = recovery_action_count(state) + 1
    progress = {
        "status": "searching",
        "rounds": int(state["metadata_recovery"].get("rounds") or 0) + 1,
        "verified_count": len(verified),
        "candidate_limit": candidate_limit,
    }
    state["metadata_recovery"] = progress
    state["incremental_retrieval"] = True
    state["incremental_search_window"] = {
        key: state[key] for key in ("start_year", "end_year") if state.get(key) is not None
    }
    state["incremental_search_new_candidates"] = 0
    search(state)

    scope = admission_scope_fingerprint(state)
    retained = [paper for paper in previous if is_semantically_admitted(paper, scope_fingerprint=scope)]
    retained_keys = {_paper_identity_key(paper) for paper in retained if metadata_is_verified(paper, state)}
    new_ranked = [paper for paper in admitted_ranked_papers(state)
                  if _paper_identity_key(paper) not in retained_keys]
    new_keys = {_paper_identity_key(paper) for paper in new_ranked}
    state["ranked_papers"] = [*new_ranked, *(paper for paper in retained if _paper_identity_key(paper) not in new_keys)]
    if new_ranked:
        state["metadata_recovery"] = {**progress, "status": "awaiting_metadata"}
    else:
        _complete_round(state, progress, "no_progress")
