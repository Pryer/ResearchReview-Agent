"""从权威研究状态构建最新 Agent Status Bar，与追加式 ReAct Trajectory 分离。"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from app.agent.recovery.quality_feedback import quality_feedback
from app.core.config import get_settings
from app.schemas.context_schema import (
    AgentStateContext,
    ContextSnapshot,
    DecisionRecord,
    GoalContext,
    KeyEvidence,
    MainAgentContext,
    OpenQuestion,
)
from app.utils.search_constraints import exact_search_title, search_count_bounds


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:20]


def _prewriting_projection(state):
    from app.agent.deliverable_router import check_generation_readiness
    from app.agent.execution_budget import active_budget
    from app.core.config import get_review_threshold_policy
    # WHY: 仅是状态栏派生缓存；篇数、准入、分配、重点与改约均影响就绪，Writer入口仍直接运行权威门禁。
    fields = ("paper_cards", "paper_details", "claim_plans", "citation_allocation_plans",
              "research_semantic_frame", "core_deliverables", "required_reference_count", "max_papers",
              "max_papers_explicit", "unique_cited_paper_count", "unique_valid_cited_paper_count",
              "quality_original_query", "research_request", "user_query", "quality_constraint_changes")
    active = active_budget()
    if active is None:
        return check_generation_readiness(dict(state))
    key = _stable_hash({"inputs": {k: state.get(k) for k in fields},
                        "policy": get_review_threshold_policy().snapshot()})
    cache = active.setdefault("prewriting_projection", {})
    if key not in cache:
        cache[key] = check_generation_readiness(dict(state))
        if len(cache) > 8:
            cache.pop(next(iter(cache)))
    else:
        cache[key] = cache.pop(key)
    # WHY: 投影/权威视图交替也能命中；只存有界结果与输入hash，随执行作用域释放。
    return cache[key].model_copy(deep=True)


def context_source_payload(state: dict[str, Any]) -> dict[str, Any]:
    """只纳入会改变主控判断的权威字段，避免运行日志令快照无意义失效。"""
    return {
        "request": state.get("research_request") or {"original_query": state.get("user_query")},
        "explicit_constraints": {
            "year_range_explicit": bool(state.get("year_range_explicit")),
            "max_papers_explicit": bool(state.get("max_papers_explicit")),
            "start_year": state.get("start_year"),
            "end_year": state.get("end_year"),
            "required_reference_count": state.get("required_reference_count"),
            "target_length": state.get("target_length"),
        },
        "plan": state.get("research_plan") or {},
        "semantic_frame": state.get("research_semantic_frame") or {},
        "selected_scope": state.get("selected_scope") or {},
        "deliverables": state.get("core_deliverables") or [],
        "evidence_snapshot": state.get("evidence_snapshot_fingerprint") or "",
        "evidence_version": state.get("evidence_snapshot_version") or 0,
        "evidence_content": _stable_hash(state.get("paper_cards") or []),
        "source_material": _stable_hash({key: state.get(key) for key in (
            "candidate_papers", "paper_details", "parsed_papers", "pdf_paths",
        )}),
        "claim_authorization": _stable_hash(state.get("claim_plans") or []),
        "writer_attempt_issues": state.get("writer_attempt_issues") or [],
        "writer_authorization_coverage": state.get("writer_authorization_coverage") or {},
        "writing_version": state.get("writing_version") or 0,
        "writing_content": _stable_hash({
            "review": state.get("review") or "",
            "writing_plans": state.get("writing_plans") or [],
            "citation_map": state.get("citation_map") or {},
        }),
        "candidate_routes": state.get("candidate_routes"),
        "routes": state.get("route_decisions") or [],
        "recovery": state.get("recovery_decision") or state.get("quality_recovery_decision") or {},
        "quality_gate": state.get("quality_gate") or {},
        "pending_validation": bool(state.get("pending_result_validation")),
        "check_report": state.get("check_report") or {},
        "delegation_recovery": {
            "pending": state.get("pending_evidence_recovery") or {},
            "metadata": state.get("metadata_recovery") or {},
            "round": state.get("recovery_round") or 0,
            "attempts": state.get("route_recovery_attempts") or {},
        },
        "global_evidence_gate": state.get("global_evidence_gate") or {},
        "clarification": state.get("clarification") or {},
        "user_clarifications": state.get("user_clarifications") or [],
    }


def context_source_fingerprint(state: dict[str, Any]) -> str:
    return _stable_hash(context_source_payload(state))


def source_state_version(state: dict[str, Any]) -> str:
    return ":".join([
        str(state.get("state_schema_version") or "1"),
        str(state.get("state_revision") or 0),
        str(state.get("evidence_snapshot_version") or 0),
        str(state.get("writing_version") or 0),
    ])


def _clean_text(value: Any, limit: int = 360) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: max(0, limit - 1)].rstrip() + "…"


def _explicit_constraints(state: dict[str, Any]) -> list[dict[str, Any]]:
    request = state.get("research_request") or {}
    constraints: list[dict[str, Any]] = []
    if state.get("target_length") or request.get("target_length"):
        constraints.append({"name": "target_length", "value": state.get("target_length") or request["target_length"], "source": "user", "hard": False})
    title = exact_search_title(state)
    if title:
        constraints.append({"name": "exact_title", "value": title, "source": "user", "hard": True})
    if state.get("year_range_explicit") or request.get("year_range_explicit"):
        constraints.append({
            "name": "time_range",
            "value": {key: state.get(key) if state.get(key) is not None else request.get(key)
                      for key in ("start_year", "end_year")},
            "source": "user",
            "hard": True,
        })
    if state.get("max_papers_explicit") or request.get("max_papers_explicit"):
        bounds = search_count_bounds(state)
        constraints.append({
            "name": "search_result_count" if bounds and bounds["maximum"] is not None else "required_reference_count",
            "value": bounds if bounds and bounds["maximum"] is not None else state.get("required_reference_count") or request.get("required_reference_count"),
            "source": "user",
            "hard": True,
        })
    # WHY: 语义帧的真实生产字段是 evidence_requirements；仅 user_explicit 可升为
    # 硬约束。同时保留原始请求，避免未被解析器识别的否定或尾部条件被静默裁掉。
    semantic = state.get("research_semantic_frame") or {}
    for item in semantic.get("evidence_requirements") or []:
        if (item.get("source") == "user_explicit" or item.get("explicit")) and not (
            item.get("inferred") or item.get("source") in {"llm_inference", "mixed"}
        ):
            constraints.append({"name": "evidence_requirement", "value": item, "source": "user", "hard": True})
    for answer in state.get("user_clarifications") or []:
        constraints.append({"name": "user_clarification", "value": answer, "source": "user", "hard": True})
    return constraints


def _goal(state: dict[str, Any]) -> GoalContext:
    request = state.get("research_request") or {}
    semantic = state.get("research_semantic_frame") or {}
    bounds = search_count_bounds(state)
    return GoalContext(
        request=str(request.get("original_query") or state.get("user_query") or ""),
        topic=_clean_text(state.get("canonical_topic") or state.get("topic"), 240),
        deliverables=[str(item) for item in state.get("core_deliverables") or []],
        scope=dict(state.get("selected_scope") or {}),
        constraints={
            "start_year": state.get("start_year"),
            "end_year": state.get("end_year"),
            "required_reference_count": None if bounds and bounds["maximum"] is not None else state.get("required_reference_count"),
            **({"search_result_count": bounds} if bounds is not None else {}),
            "language": state.get("language"),
            "citation_style": state.get("citation_style"),
            "required_focuses": semantic.get("required_focuses") or [],
        },
        explicit_constraints=_explicit_constraints(state),
    )


def _current_stage(state: dict[str, Any]) -> str:
    steps = state.get("steps") or []
    if steps:
        return str(
            steps[-1].get("step_name")
            or steps[-1].get("step")
            or steps[-1].get("name")
            or "planned"
        )
    return "planned" if state.get("research_plan") else "created"


def _next_actions(state: dict[str, Any]) -> list[str]:
    from app.agent.action_registry import recovery_handoff_action
    if state.get("intent") != "search_papers" and state.get("pending_result_validation"):
        return ["validate_result"]

    plan = state.get("research_plan") or {}
    pending = [
        str(item.get("operation") or item.get("id") or "")
        for item in plan.get("task_graph") or []
        if str(item.get("status") or "pending") in {"pending", "running"}
    ]
    decision = state.get("quality_recovery_decision") or state.get("recovery_decision") or {}
    if decision.get("action") and str(decision.get("action")) not in pending:
        pending.insert(0, str(decision["action"]))
    handoff = recovery_handoff_action(state)
    if handoff:
        pending.insert(0, handoff)
    from app.agent.recovery.evidence_recovery import targeted_search_kind
    return [item for item in dict.fromkeys(pending) if item and (
        item.lower() != "targeted_search" or targeted_search_kind(state)
    )][:8]


def _gate_status(state):
    quality = state.get("quality_gate") or {}
    global_gate = state.get("global_evidence_gate") or {}
    return {
            "delivery_mode": state.get("delivery_mode", "strict"),
            "delivery_status": state.get("delivery_status", "none"),
            "published_draft_version": state.get("published_draft_version"),
            "finalization_phase": state.get("finalization_phase", "research"),
            "finalization_reason": state.get("finalization_reason", ""),
            "quality": quality.get("passed"),
            "quality_phase": quality.get("phase"),
            "evidence": global_gate.get("status"),
            "explicit_constraint_unmet": bool(global_gate.get("explicit_constraint_unmet")),
            "generation_blocked": bool(state.get("generation_blocked")),
            "pending_result_validation": bool(state.get("pending_result_validation")),
            "route_recovery_status": state.get("evidence_recovery_status"),
        }


def _budget_remaining(state):
    settings = get_settings()
    ledger = state.get("agent_execution_budget") or {}
    used = int(state.get("recovery_action_count") or 0)
    model_request_limit = int(ledger.get("model_request_limit", settings.agent_model_request_limit) or 0)
    model_request_budget = ({"model_requests": max(0, model_request_limit
        - int(ledger.get("llm_requests") or 0) - int(ledger.get("retrieval_model_requests") or 0))}
        if model_request_limit > 0 else {})
    return {
            **model_request_budget,
            "deadline_seconds": max(0, int(settings.agent_execution_deadline_seconds - float(ledger.get("elapsed_seconds") or 0))),
            "finalization_requests": int((ledger.get("finalization_reserve") or {}).get("requests") or 0),
            "finalization_tokens": int((ledger.get("finalization_reserve") or {}).get("tokens") or 0),
            "retrieval_model_requests": max(0, int(ledger.get("retrieval_model_request_limit", settings.retrieval_model_request_limit)) - int(ledger.get("retrieval_model_requests") or 0)),
            "retrieval_token_usage_unknown_requests": int(ledger.get("retrieval_usage_unknown_count") or 0),
            "main_rounds": max(0, int(ledger.get("main_round_limit", settings.agent_main_max_rounds)) - int(ledger.get("decision_rounds") or 0)),
            "actions": max(0, int(ledger.get("action_limit", settings.agent_execution_action_budget)) - int(ledger.get("actions_reserved") or 0)),
            "tokens": max(0, int(ledger.get("token_limit", settings.agent_main_token_budget)) - int(ledger.get("llm_tokens") or 0) - int(ledger.get("retrieval_model_tokens") or 0) - int(ledger.get("tokens_reserved") or 0)),
            "retrieval": max(0, int(ledger.get("retrieval_limit", settings.agent_retrieval_budget)) - int(ledger.get("retrieval_used") or 0)),
            "recovery": max(0, int(ledger.get("recovery_limit", settings.recovery_total_action_budget)) - max(used, int(ledger.get("recovery_used") or 0))),
            "route_recovery_rounds": max(0, int(settings.evidence_recovery_max_rounds) - int(state.get("recovery_round") or 0)),
        }


def _failure_reasons(state):
    failures: list[str] = []
    failures.extend(str(item.get("reason") or "") for item in (state.get("main_agent_rejections") or [])[-3:])
    for item in (state.get("errors") or [])[-6:]:
        value = (
            item.get("message") or item.get("error") or item.get("code")
            if isinstance(item, dict)
            else item
        )
        cleaned = _clean_text(value, 240)
        if cleaned:
            failures.append(cleaned)
    return list(dict.fromkeys(failures))


def _agent_state(state: dict[str, Any]) -> AgentStateContext:
    remaining = _budget_remaining(state)
    steps = state.get("steps") or []
    completed = [
        str(item.get("step_name") or item.get("step") or item.get("name") or "")
        for item in steps
        if str(item.get("status") or "") in {"success", "completed"}
    ]
    # WHY: 把"语义待验"与"结构性失败"分开呈现给主 Agent。前者可靠重验补齐，
    # 后者（无引用/缺片段）重验永远无进展，必须改走引用修复/弱化/删除/补证，
    # 否则主 Agent 会反复申请重验或误判为接近完成。
    semantic_verification = (state.get("claim_verification") or {}).get("semantic_verification") or {}
    generation_quality = state.get("generation_quality") or {}
    execution_status = str(state.get("agent_execution_status") or "idle")
    research_status = str(
        state.get("result_status")
        or ("blocked" if state.get("generation_blocked") else "running")
    )
    recent = [{
        "action": str(
            item.get("step_name") or item.get("step") or item.get("name") or ""
        ),
        "status": str(item.get("status") or "unknown"),
        "error": _clean_text(item.get("error"), 180),
    } for item in steps[-8:]]
    # ReAct observation: expose concise, verified post-action feedback, not
    # the specialist's full working context or unbounded raw tool output.
    # Task results are already persisted by the Controller.
    for item in (state.get("agent_task_results") or [])[-4:]:
        if not isinstance(item, dict):
            continue
        findings = item.get("findings") or []
        recent.append({
            "action": str(item.get("operation") or ""),
            "status": str(item.get("status") or "unknown"),
            "outcome": str(item.get("outcome") or "unknown"),
            "findings": [_clean_text(f, 200) for f in findings[:3]],
            "error": _clean_text(item.get("error"), 180),
            "evidence_refs": [str(ref) for ref in (item.get("evidence_refs") or [])[:3]],
        })
    recent = recent[-8:]
    allowed = [
        str(item) for item in state.get("allowed_agent_actions") or _next_actions(state)
    ]
    # WHY: 就绪统计直接取当前证据/授权，不能将“尚未调用Writer”误报为授权0篇；副本隔离派生写入。
    prewriting = _prewriting_projection(state) if state.get('core_deliverables') else None
    return AgentStateContext(
        status=research_status,
        execution_status=execution_status,
        research_status=research_status,
        current_stage=_current_stage(state),
        next_actions=_next_actions(state),
        allowed_actions=list(dict.fromkeys(item for item in allowed if item))[:16],
        completed_actions=list(dict.fromkeys(item for item in completed if item))[-10:],
        recent_trajectory=recent,
        research_memory=list((state.get("research_memory_context") or {}).get("matches") or []),
        memory_retrieval={**dict(state.get("research_memory_status") or {}), **{
            key: value for key, value in (state.get("research_memory_context") or {}).items()
            if key in {"query", "kind", "cursor", "current_cursor", "search_complete", "result_limited"}
        }},
        agent_messages=[
            {key: message[key] for key in ("sender", "recipient", "kind", "content", "suggested_actions") if key in message}
            for session in (state.get("subagent_sessions") or {}).values()
            for message in (session.get("messages") or [])[-2:]
            if message.get("recipient") == "main"
        ],
        context_budget={
            **dict(state.get("agent_context_usage") or {}),
            **{"last_" + key: int(value) for key, value in (state.get("agent_context_last_usage") or {}).items()},
        },
        failure_reasons=_failure_reasons(state),
        quality_feedback=quality_feedback(state, include_blocking_claims=True),
        last_task_result={key: (state.get("agent_task_results") or [{}])[-1].get(key)
                          for key in ("role", "operation", "status", "outcome", "error", "check_report_ref")},
        gate_status=_gate_status(state),
        artifact_summary={
            "candidate_papers": len(state.get("candidate_papers") or []),
            "paper_details": len(state.get("paper_details") or []),
            "verified_metadata_count": (state.get("metadata_recovery") or {}).get("verified_count"),
            "paper_cards": len(state.get("paper_cards") or []),
            "claim_plans": len(state.get("claim_plans") or []),
            "writer_candidate_count": len(state.get("writer_candidates") or []),
            'claim_authorized_paper_count': (prewriting.authorized_reference_count
                if prewriting is not None and 'claim_plans' in state else 'not_planned'),
            'writer_authorized_paper_count': ((state.get('writer_authorization_coverage') or {}).get('papers_with_claims', 'not_projected')),
            'prewriting_ready': prewriting.ready if prewriting is not None else 'not_applicable',
            "has_review": bool(str(state.get("review") or "").strip()),
            'valid_citations': (int(state.get('unique_valid_cited_paper_count') or 0)
                if state.get('claim_verification') or state.get('check_report') else 'not_checked'),
            "unverified_claims": int(
                semantic_verification.get("not_completed")
                or generation_quality.get("unverified_claims")
                or 0
            ),
            "structural_claim_failures": int(semantic_verification.get("structural_failures") or 0),
        },
        remaining_action_budget=remaining["recovery"],
        budget_remaining=remaining,
        source_state_version=source_state_version(state),
    )


def _key_evidence(state: dict[str, Any], limit: int) -> list[KeyEvidence]:
    refs = {str(item.get("paper_id")): item["ref"]
            for item in (state.get("artifact_manifest") or {}).get("paper_cards", {}).get("items", [])}
    cards = {str(card.get("paper_id") or ""): card for card in state.get("paper_cards") or []}
    items: list[KeyEvidence] = []
    seen: set[str] = set()
    for plan in state.get("claim_plans") or []:
        for claim in plan.get("claims") or []:
            finding = _clean_text(
                claim.get("claim_text") or claim.get("claim") or claim.get("statement"),
                420,
            )
            if not finding:
                continue
            paper_ids = [str(pid) for pid in claim.get("supporting_paper_ids") or claim.get("paper_ids") or [] if pid]
            if not paper_ids:
                paper_ids = list(dict.fromkeys(
                    str(evidence_id).rsplit(":", 1)[0]
                    for evidence_id in claim.get("evidence_ids") or []
                    if ":" in str(evidence_id)
                ))
            key = _stable_hash([finding, paper_ids])
            if key in seen:
                continue
            seen.add(key)
            levels = [
                str((cards.get(pid, {}).get("evidence_state") or {}).get("access_level") or cards.get(pid, {}).get("evidence_source") or "unknown")
                for pid in paper_ids
            ]
            items.append(KeyEvidence(
                evidence_id=str(claim.get("claim_id") or key),
                finding=finding,
                paper_ids=paper_ids,
                source_refs=[refs.get(pid, f"state://paper-card/{pid}") for pid in paper_ids],
                evidence_level=", ".join(dict.fromkeys(levels)) or "unknown",
                uncertainty=_clean_text(claim.get("uncertainty") or claim.get("limitation"), 220) or None,
                supports=[str(plan.get("section_id") or plan.get("route_id") or "")],
            ))
            if len(items) >= limit:
                return items
    for theme in state.get("theme_synthesis") or []:
        for raw in theme.get("reported_findings") or []:
            finding = _clean_text(raw.get("claim") if isinstance(raw, dict) else raw, 420)
            if not finding:
                continue
            paper_ids = [str(pid) for pid in (raw.get("supporting_paper_ids") or [raw.get("paper_id")]) if pid] if isinstance(raw, dict) else []
            key = _stable_hash([finding, paper_ids])
            if key in seen:
                continue
            seen.add(key)
            items.append(KeyEvidence(
                evidence_id=str(raw.get("claim_id") or key) if isinstance(raw, dict) else key,
                finding=finding,
                paper_ids=paper_ids,
                source_refs=[refs.get(pid, f"state://paper-card/{pid}") for pid in paper_ids],
                evidence_level="mixed",
                supports=[str(theme.get("theme_id") or theme.get("theme_name") or "")],
            ))
            if len(items) >= limit:
                return items
    return items


def _decisions(state: dict[str, Any], limit: int) -> list[DecisionRecord]:
    output: list[DecisionRecord] = []
    selected = state.get("selected_scope") or {}
    if selected:
        output.append(DecisionRecord(
            decision_id="selected-scope",
            category="scope",
            decision=_clean_text(selected.get("label") or selected.get("description") or selected, 420),
            reason=_clean_text(selected.get("reason") or "用户确认或范围消歧结果", 260),
            source="user" if selected.get("confirmed_by_user") else "agent",
            invalidated_by=["user_scope_change"],
        ))
    for index, raw in enumerate(state.get("route_decisions") or []):
        output.append(DecisionRecord(
            decision_id=str(raw.get("decision_id") or raw.get("route_id") or f"route-{index}"),
            category="route",
            decision=_clean_text(raw.get("decision") or raw.get("action") or raw, 420),
            reason=_clean_text(raw.get("reason"), 260),
            source="evidence",
            invalidated_by=["evidence_snapshot_change", "scope_change"],
        ))
    for category, raw in (
        ("recovery", state.get("recovery_decision") or {}),
        ("quality_recovery", state.get("quality_recovery_decision") or {}),
    ):
        if raw.get("action"):
            output.append(DecisionRecord(
                decision_id=f"{category}-{_stable_hash(raw)}",
                category=category,
                decision=str(raw.get("action")),
                reason=_clean_text(raw.get("reason"), 260),
                source="policy",
                invalidated_by=["state_progress", "budget_change"],
            ))
    planned = next((item for item in reversed(state.get("main_agent_decisions") or []) if item.get("plan")), {})
    for index, step in enumerate(planned.get("plan") or []):
        output.append(DecisionRecord(
            decision_id=f"plan-{planned.get('decision_id', 'main')}-{index}",
            category="execution_plan", decision=str(step["action"]),
            reason=_clean_text(step.get("objective"), 240), source="agent",
            valid_for="advisory_only", invalidated_by=["new_observation", "user_scope_change"],
        ))
    user = [item for item in output if item.source == "user"]
    others = [item for item in output if item.source != "user"]
    remaining = max(0, limit - len(user))
    return user + (others[-remaining:] if remaining else [])


def _open_questions(state: dict[str, Any], limit: int) -> list[OpenQuestion]:
    output: list[OpenQuestion] = []
    clarification = state.get("clarification") or (state.get("research_plan") or {}).get("clarification") or {}
    if clarification.get("needed") and clarification.get("question"):
        output.append(OpenQuestion(
            question_id="clarification",
            category="user_input",
            question=_clean_text(clarification.get("question"), 420),
            blocking=True,
            next_action="request_user_input",
        ))
    gap = state.get("evidence_gap_report") or {}
    for index, item in enumerate(gap.get("gaps") or []):
        output.append(OpenQuestion(
            question_id=str(item.get("route_id") or f"evidence-gap-{index}"),
            category="evidence_gap",
            question=_clean_text(item.get("reason") or item.get("gap_type"), 420),
            blocking=bool(gap.get("needs_recovery")),
            needed_evidence=[str(value) for value in item.get("missing_constraints") or []],
            next_action="targeted_search" if item.get("suggested_queries") else "review_scope",
        ))
    for index, item in enumerate((state.get("quality_gate") or {}).get("blocking_issues") or []):
        output.append(OpenQuestion(
            question_id=str(item.get("code") or f"quality-{index}"),
            category="quality_gate",
            question=_clean_text(item.get("message") or item.get("code"), 420),
            blocking=True,
            next_action="quality_recovery",
        ))
    # WHY: blocking 问题决定是否能安全继续，必须在数量限制前优先保留。
    blocking = [item for item in output if item.blocking]
    advisory = [item for item in output if not item.blocking]
    return blocking + advisory[:max(0, limit - len(blocking))]


def build_main_agent_context(state: dict[str, Any]) -> MainAgentContext:
    settings = get_settings()
    return MainAgentContext(
        goal=_goal(state),
        state=_agent_state(state),
        key_evidence=_key_evidence(state, int(settings.main_context_max_evidence)),
        decisions=_decisions(state, int(settings.main_context_max_decisions)),
        open_questions=_open_questions(state, int(settings.main_context_max_open_questions)),
    )


def build_context_snapshot(state: dict[str, Any]) -> ContextSnapshot:
    from app.agent.context_compaction import compact_main_context, validate_context_snapshot

    settings = get_settings()
    # WHY: 字符上限继续约束可重建的五字段视图；前缀/输出保留历史预留余量。
    # 完整轨迹、system/tools 与实际输出预留另由 react_context 按 Token 预算预检。
    max_chars = max(
        2000,
        int(settings.main_context_max_chars)
        - int(settings.main_context_system_reserve_chars)
        - int(settings.main_context_output_reserve_chars),
    )
    context = compact_main_context(
        build_main_agent_context(state),
        max_chars=max_chars,
    )
    estimated_chars = len(json.dumps(context.model_dump(mode="json"), ensure_ascii=False))
    snapshot = ContextSnapshot(
        context=context,
        source_fingerprint=context_source_fingerprint(state),
        source_state_version=source_state_version(state),
        estimated_chars=estimated_chars,
        max_chars=max_chars,
    )
    errors = validate_context_snapshot(snapshot, state)
    return snapshot.model_copy(update={"validation_errors": errors})


def refresh_main_agent_context(state: dict[str, Any]) -> ContextSnapshot:
    snapshot = build_context_snapshot(state)
    state["main_agent_context"] = snapshot.context.model_dump(mode="json")
    state["main_context_snapshot"] = snapshot.model_dump(mode="json")
    return snapshot
