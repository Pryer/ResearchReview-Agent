"""路线证据恢复闭环与 Claim Evidence Gate 测试。"""

from __future__ import annotations

import json

import pytest

from app.agent.claim_plan import apply_claim_budget, enforce_claim_evidence_gate
from app.agent.graph import _run_route_evidence_recovery
from app.agent.nodes import validate_routes_node
from app.agent.recovery.evidence_recovery import (
    _source_health,
    decide_recovery,
    diagnose_evidence_gaps,
    query_novelty,
)
from app.agent.state_invariants import validate_research_state_invariants
from app.core.config import Settings
from app.runtime_kernel import AgentBudgetExceeded, AgentExecutionCancelled, AgentExecutionStale
from app.schemas.recovery_schema import RecoveryAction, RouteGapType


def _route_state() -> dict:
    return {
        "user_query": "调研少样本视频动作识别",
        "topic": "少样本视频动作识别",
        "canonical_topic": "few-shot video action recognition",
        "start_year": 2024,
        "end_year": 2026,
        "keywords": ["few-shot video action recognition"],
        "searched_keywords": ["few-shot video action recognition"],
        "provisional_framework": {
            "provisional_routes": [{
                "route_id": "route_temporal",
                "name": "时序对齐",
                "research_question": "少样本条件下如何进行时序对齐？",
                "core_concepts": ["few-shot", "temporal alignment", "video action"],
                "search_queries": ["few-shot temporal alignment action recognition"],
            }],
        },
        "route_decisions": [{
            "route_id": "route_temporal",
            "route_name": "时序对齐",
            "diagnosis": "INSUFFICIENT_EVIDENCE",
            "action": "DROP",
            "scores": {
                "paper_count": 0,
                "core_paper_count": 0,
                "mean_route_fit": 0.0,
                "supporting_threshold": 0.08,
            },
        }],
        "route_validation_report": {
            "coverage": {"evidence_understood_rate": 0.1},
            "assignment_map": {},
        },
        "source_diagnostics": [{"source": "openalex", "status": "success"}],
        "paper_cards": [],
        "paper_details": [],
        "candidate_papers": [],
        "ranked_papers": [],
        "required_reference_count": 2,
        "max_papers": 2,
        "retrieval_target": 6,
        "generation_limit": 4,
        "steps": [],
        "errors": [],
    }


class DiagnosisLLM:
    def complete(self, prompt: str, **kwargs) -> str:
        assert kwargs.get("operation") == "diagnose_evidence_gaps"
        return json.dumps({
            "route_diagnoses": [{
                "route_id": "route_temporal",
                "gap_type": "SEARCH_COVERAGE_GAP",
                "reason": "缺少 temporal matching 相关术语的覆盖",
                "suggested_queries": ["temporal matching few-shot video recognition"],
                "missing_constraints": ["few-shot"],
                "exclusion_candidates": ["fully supervised"],
            }],
            "scope_revision_recommended": False,
            "notes": [],
        })


def test_query_novelty_rejects_near_duplicate_variants():
    novelty = query_novelty(
        "few shot video action recognition",
        ["few-shot action recognition"],
    )
    assert novelty < 0.35


def test_source_health_does_not_treat_empty_results_as_healthy():
    assert _source_health({"source_diagnostics": [
        {"source": "cnki", "status": "success"},
        {"source": "openalex", "status": "empty"},
    ]}) == "partial"
    assert _source_health({"source_diagnostics": [
        {"source": "openalex", "status": "empty"},
        {"source": "semantic_scholar", "status": "empty"},
    ]}) == "empty"
    assert _source_health({"source_diagnostics": [
        {"source": "openalex", "status": "success"},
    ]}) == "healthy"


def test_claim_budget_prefers_stronger_evidence_and_preserves_each_route():
    plans = []
    for route_index in range(3):
        claims = [
            {
                "claim_id": f"r{route_index}:c{claim_index}",
                "support_level": "strong" if claim_index == 5 else "single",
            }
            for claim_index in range(10)
        ]
        plans.append({
            "route_id": f"r{route_index}",
            "route_name": f"路线{route_index}",
            "claims": claims,
            "total_claims": len(claims),
            "single_evidence_claims": 9,
            "strong_plus_claims": 1,
        })

    limited, report = apply_claim_budget(
        plans, required_reference_count=10, minimum_per_route=2,
    )

    assert report == {
        "total_before": 30, "total_after": 10, "budget": 10, "dropped": 20,
    }
    assert all(plan["claims"] for plan in limited)
    assert all(
        any(claim["support_level"] == "strong" for claim in plan["claims"])
        for plan in limited
    )


def test_recovery_control_limits_are_configurable_and_clamped():
    settings = Settings(
        evidence_recovery_max_rounds=-1,
        evidence_recovery_min_query_novelty=1.5,
        evidence_recovery_scope_gap_ratio=-0.2,
    )

    assert settings.evidence_recovery_max_rounds == 0
    assert settings.evidence_recovery_min_query_novelty == 1.0
    assert settings.evidence_recovery_scope_gap_ratio == 0.0


def test_gap_diagnosis_uses_metrics_as_base_and_llm_for_terms():
    report = diagnose_evidence_gaps(_route_state(), llm=DiagnosisLLM())

    assert report.needs_recovery is True
    assert report.diagnosis_source == "hybrid"
    assert report.affected_route_ids == ["route_temporal"]
    assert report.gaps[0].suggested_queries == [
        "temporal matching few-shot video recognition"
    ]


def test_recovery_controller_stops_at_round_budget():
    state = _route_state()
    state["recovery_round"] = 2
    report = diagnose_evidence_gaps(state, llm=DiagnosisLLM())

    decision = decide_recovery(
        state,
        report,
        max_rounds=2,
        max_route_attempts=2,
        min_query_novelty=0.35,
        max_scope_revisions=1,
        max_queries=4,
    )

    assert decision.action == RecoveryAction.DEGRADE
    assert decision.status.value == "EXHAUSTED"


def test_recovery_controller_does_not_rewrite_queries_when_sources_failed():
    state = _route_state()
    state["source_diagnostics"] = [{"source": "openalex", "status": "failed"}]
    report = diagnose_evidence_gaps(state, llm=DiagnosisLLM())

    decision = decide_recovery(
        state,
        report,
        max_rounds=2,
        max_route_attempts=2,
        min_query_novelty=0.35,
        max_scope_revisions=1,
        max_queries=4,
    )

    assert decision.action == RecoveryAction.DEGRADE
    assert "数据源不可用" in decision.reason


def test_claim_gate_weakens_overclaim_and_drops_unbound_optional_claim():
    cards = [{
        "paper_id": "p1",
        "source": "openalex",
        "evidence_spans": [{"evidence_id": "p1:results:1", "text": "方法在该数据集上提升了准确率",
                            "source_type": "abstract", "source_url": "https://example.org/p1"}],
        "field_claims": {
            "results": [{
                "claim": "方法在该数据集上提升了准确率",
                "evidence_id": "p1:results:1",
                "explicitly_reported": True,
            }],
        },
    }]
    plans = [{
        "route_id": "r1",
        "route_name": "方法",
        "claims": [
            {
                "claim_id": "c1",
                "claim_text": "方法在该数据集上提升了准确率",
                "claim_type": "finding",
                "evidence_ids": ["p1:results:1"],
                "evidence_count": 7,
                "support_level": "established",
                "allowed_language": "已成为共识",
            },
            {
                "claim_id": "c2",
                "claim_text": "该方向已经形成统一趋势",
                "claim_type": "trend",
                "evidence_ids": ["missing:evidence"],
                "evidence_count": 4,
                "support_level": "strong",
                "allowed_language": "多项研究表明",
            },
        ],
        "total_claims": 2,
        "single_evidence_claims": 0,
        "strong_plus_claims": 2,
    }]

    repaired, report = enforce_claim_evidence_gate(plans, cards)

    assert report["weakened_claims"] == 1
    assert report["dropped_claims"] == 1
    assert repaired[0]["total_claims"] == 1
    assert repaired[0]["claims"][0]["support_level"] == "single"


def test_validate_routes_node_preserves_full_validation_report(monkeypatch):
    expected = {
        "validated_routes": [],
        "decisions": [],
        "coverage": {"evidence_understood_rate": 0.5},
        "assignment_map": {"p1": {"type": "single_route"}},
        "unassigned_paper_ids": [],
    }
    monkeypatch.setattr(
        "app.agent.provisional_routes.validate_routes_against_evidence",
        lambda *args, **kwargs: expected,
    )
    state = {
        "provisional_framework": {"provisional_routes": [{"route_id": "r1"}]},
        "paper_cards": [{"paper_id": "p1"}],
        "steps": [],
        "errors": [],
    }

    validate_routes_node(state, llm=None)

    assert state["route_validation_report"] == expected


def test_recovery_loop_runs_incrementally_and_stops_when_route_recovers(monkeypatch):
    state = _route_state()
    llm = DiagnosisLLM()
    monkeypatch.setattr("app.agent.recovery.recovery_loop._get_llm", lambda: llm)

    def fake_search(current, should_cancel=None):
        current["last_search_new_results"] = 1
        current["candidate_papers"] = [{"paper_id": "p-new", "title": "Temporal Matching"}]
        return current

    def fake_fetch(current, should_cancel=None):
        current["paper_details"] = [{"paper_id": "p-new", "title": "Temporal Matching"}]
        current["incremental_new_paper_ids"] = ["p-new"]
        return current

    def fake_extract(current, llm=None):
        current["paper_cards"] = [{"paper_id": "p-new", "title": "Temporal Matching"}]
        return current

    def fake_validate(current, llm=None):
        current["validated_routes"] = [{
            "route_id": "route_temporal",
            "name": "时序对齐",
            "paper_ids": ["p-new"],
            "core_paper_ids": ["p-new"],
        }]
        current["route_decisions"] = [{
            "route_id": "route_temporal",
            "diagnosis": "NICHE_ROUTE",
            "action": "KEEP",
            "scores": {"core_paper_count": 1},
        }]
        current["route_validation_report"] = {
            "coverage": {"evidence_understood_rate": 1.0},
            "assignment_map": {"p-new": {"type": "single_route"}},
        }
        return current

    monkeypatch.setattr("app.agent.recovery.recovery_loop.search_node", fake_search)
    def fake_rank(current, llm=None):
        assert llm is None
        return current

    monkeypatch.setattr("app.agent.recovery.recovery_loop.rank_node", fake_rank)
    monkeypatch.setattr("app.agent.recovery.recovery_loop.fetch_detail_node", fake_fetch)
    monkeypatch.setattr("app.agent.recovery.recovery_loop.download_pdf_node", lambda current: current)
    monkeypatch.setattr("app.agent.recovery.recovery_loop.should_parse_pdf", lambda current: False)
    monkeypatch.setattr("app.agent.recovery.recovery_loop.extract_card_node", fake_extract)
    monkeypatch.setattr("app.agent.recovery.recovery_loop.validate_routes_node", fake_validate)

    _run_route_evidence_recovery(state)

    assert state["recovery_round"] == 1
    assert state["evidence_recovery_status"] == "NOT_REQUIRED"
    assert state["recovery_history"][0]["new_relevant_evidence"] == 1
    assert state["recovery_history"][0]["stop_reason"] == "route evidence gaps resolved"
    assert "incremental_retrieval" not in state
    assert "temporal matching few-shot video recognition" in state["keywords"]
    assert state["evidence_gap_report"]["needs_recovery"] is False
    assert state["evidence_gap_report"]["evidence_snapshot_version"] == state["evidence_snapshot_version"]
    assert state["evidence_gap_report"]["evidence_snapshot_fingerprint"] == state["evidence_snapshot_fingerprint"]
    # 恢复轮同时改写了 validated_routes，全局门禁必须一并针对新快照重算；
    # 否则 derive_result_status 会继续按补检索前的路线论域判定终态。
    gate = state["global_evidence_gate"]
    assert gate["status"] == "EVALUATED"
    assert gate["evidence_snapshot_version"] == state["evidence_snapshot_version"]
    assert gate["evidence_snapshot_fingerprint"] == state["evidence_snapshot_fingerprint"]
    assert validate_research_state_invariants(state)["valid"] is True


def test_recovery_does_not_treat_off_target_evidence_as_progress(monkeypatch):
    """补来的证据全落在已达标路线时，缺证路线仍未达标，不能判为已解决。"""
    state = _route_state()
    state["core_deliverables"] = ["research_status"]
    state["required_reference_count"] = 12
    state["provisional_framework"]["provisional_routes"].append({
        "route_id": "route_other",
        "name": "已达标方向",
        "research_question": "另一方向？",
        "core_concepts": ["other concept"],
        "search_queries": ["other direction query"],
    })
    llm = DiagnosisLLM()
    monkeypatch.setattr("app.agent.recovery.recovery_loop._get_llm", lambda: llm)

    def fake_search(current, should_cancel=None):
        current["last_search_new_results"] = 1
        return current

    def fake_validate(current, llm=None):
        # 新证据全部落到 route_other，缺证的 route_temporal 仍是 0 篇。
        current["validated_routes"] = [
            {
                "route_id": "route_temporal",
                "name": "时序对齐",
                "paper_ids": [],
                "core_paper_ids": [],
            },
            {
                "route_id": "route_other",
                "name": "已达标方向",
                "paper_ids": ["p-off"],
                "core_paper_ids": ["p-off"],
            },
        ]
        current["route_decisions"] = [{
            "route_id": "route_temporal",
            "status": "WEAK",
            "action": "TARGETED_SEARCH",
            "diagnosis": "INSUFFICIENT_EVIDENCE",
            "scores": {"core_paper_count": 0},
        }]
        current["route_validation_report"] = {
            "coverage": {"evidence_understood_rate": 1.0},
            "assignment_map": {"p-off": {"type": "single_route"}},
            "validated_routes": current["validated_routes"],
        }
        return current

    monkeypatch.setattr("app.agent.recovery.recovery_loop.search_node", fake_search)
    monkeypatch.setattr("app.agent.recovery.recovery_loop.rank_node", lambda current, llm=None: current)
    monkeypatch.setattr(
        "app.agent.recovery.recovery_loop.fetch_detail_node",
        lambda current, should_cancel=None: current,
    )
    monkeypatch.setattr("app.agent.recovery.recovery_loop.download_pdf_node", lambda current: current)
    monkeypatch.setattr("app.agent.recovery.recovery_loop.should_parse_pdf", lambda current: False)
    monkeypatch.setattr(
        "app.agent.recovery.recovery_loop.extract_card_node",
        lambda current, llm=None: current.update(
            {"paper_cards": [{"paper_id": "p-off", "title": "Off target"}]}
        ) or current,
    )
    monkeypatch.setattr("app.agent.recovery.recovery_loop.validate_routes_node", fake_validate)

    _run_route_evidence_recovery(state)

    assert state["evidence_recovery_status"] != "NOT_REQUIRED"
    progress = state["route_recovery_progress"]["route_temporal"]
    assert progress["core_after"] == 0
    assert progress["new_relevant"] == 0
    assert progress["target"] > 0
    # 未达标路线如实落盘，供质量门禁 warning 使用。
    deficits = {item["route_id"] for item in state["route_evidence_deficits"]}
    assert "route_temporal" in deficits


def _split_route_state() -> dict:
    """复现真实 blocked 运行：R1/R2 被 SPLIT，父路线 decision.scores 为空。

    scores 刻意不含 mean_route_fit / supporting_threshold，与生产 payload 一致。
    """
    return {
        "core_deliverables": ["research_status"],
        "required_reference_count": 40,
        "max_papers": 40,
        "searched_keywords": ["课堂行为分析"],
        "provisional_framework": {"provisional_routes": [
            {"route_id": "R1", "name": "视觉识别",
             "search_queries": ["classroom behavior recognition"]},
            {"route_id": "R2", "name": "多模态参与度",
             "search_queries": ["multimodal engagement"]},
            {"route_id": "R5", "name": "伦理隐私",
             "search_queries": ["learning analytics ethics"]},
        ]},
        "validated_routes": [
            {"route_id": "R1_S1", "name": "视觉识别-子1", "status": "KEEP",
             "core_paper_ids": [f"p{i}" for i in range(17)]},
            {"route_id": "R2_S1", "name": "多模态-子1", "status": "WEAK",
             "core_paper_ids": [f"q{i}" for i in range(18)]},
            {"route_id": "R5", "name": "伦理隐私", "status": "WEAK",
             "core_paper_ids": ["e1", "e2"]},
        ],
        "route_decisions": [
            {"route_id": "R1", "action": "KEEP", "status": "KEEP",
             "diagnosis": "STRONG_ROUTE",
             "route_validity": {"score": 0.96},
             "evidence_sufficiency": {"score": 1.0, "sufficient": True},
             "scores": {"paper_count": 93, "core_paper_count": 67}},
            {"route_id": "R2", "action": "ROUTE_REVISION", "status": "WEAK",
             "diagnosis": "ROUTE_REVISION_REQUIRED",
             "route_validity": {"score": 0.85},
             "evidence_sufficiency": {"score": 1.0, "sufficient": True},
             "scores": {"paper_count": 87, "core_paper_count": 54}},
            {"route_id": "R5", "action": "TARGETED_SEARCH", "status": "WEAK",
             "diagnosis": "INSUFFICIENT_EVIDENCE",
             "route_validity": {"score": 0.91},
             "evidence_sufficiency": {"score": 1.0, "sufficient": False},
             "scores": {"paper_count": 18, "core_paper_count": 2}},
            {"route_id": "R1", "action": "SPLIT_INTO", "status": "KEEP",
             "diagnosis": "OVERSIZED_ROUTE", "scores": None},
            {"route_id": "R2", "action": "SPLIT_INTO", "status": "KEEP",
             "diagnosis": "OVERSIZED_ROUTE", "scores": None},
        ],
        "route_validation_report": {
            "coverage": {"evidence_understood_rate": 0.68},
            "assignment_map": {},
        },
        "source_diagnostics": [{"source": "openalex", "status": "success"}],
    }


def test_split_parent_route_is_structural_gap_not_phantom_search_gap():
    report = diagnose_evidence_gaps(_split_route_state())

    structural = [g for g in report.gaps if g.route_id in {"R1", "R2"}]
    assert structural, "已拆分父路线仍应留痕为结构缺口"
    for gap in structural:
        assert gap.gap_type == RouteGapType.ROUTE_STRUCTURE_GAP
        assert gap.structurally_resolved is True
    # 幻影缺口会让 needs_recovery 永久为真并把补检索指向已不存在的父路线。
    assert report.affected_route_ids == ["R5"]


def test_weak_route_with_met_core_target_does_not_request_recovery():
    report = diagnose_evidence_gaps(_split_route_state())

    search_gaps = {
        g.route_id for g in report.gaps
        if g.gap_type in {
            RouteGapType.SEARCH_COVERAGE_GAP, RouteGapType.SEARCH_PRECISION_GAP,
        }
    }
    # R2 有 54 篇核心证据、充分性 1.00，仅因 status=WEAK 不应触发补检索。
    assert search_gaps == {"R5"}
    assert report.needs_recovery is True


def test_coverage_deficit_is_not_mislabeled_as_precision_gap():
    report = diagnose_evidence_gaps(_split_route_state())

    r5 = next(g for g in report.gaps if g.route_id == "R5")
    # scores 缺少 mean_route_fit/supporting_threshold 时不得按 0.0 互比判成精度
    # 缺口，否则 decide_recovery 会改用 QUERY_FILTER_REVISION 收窄过滤，
    # 真实的核心证据缺口反而补不上。
    assert r5.gap_type == RouteGapType.SEARCH_COVERAGE_GAP
    assert r5.core_evidence_deficit > 0

@pytest.mark.parametrize("signal", [AgentExecutionCancelled, AgentExecutionStale, AgentBudgetExceeded])
@pytest.mark.parametrize("stage", ["planning", "routes", "diagnosis", "revision", "rewrite", "keywords", "strategy"])
def test_control_signal_stops_at_first_model_call(stage, signal):
    from app.agent.nodes.planning import (
        diagnose_evidence_gaps_node,
        plan_node,
        provisional_route_node,
        scope_revision_node,
    )
    from app.agent.planner import generate_search_strategy
    from app.agent.query_rewrite import rewrite_research_query
    from app.tools.generate_search_keywords import generate_search_keywords

    calls = []
    failure = signal("stop")

    class InterruptedModel:
        def complete(self, *args, **kwargs):
            calls.append(kwargs.get("operation"))
            raise failure

    model = InterruptedModel()
    state = _route_state()
    state["research_semantic_frame"] = {}
    state["evidence_gap_report"] = diagnose_evidence_gaps(state).model_dump(mode="json")
    topic = state["topic"]
    operations = {
        "planning": lambda: plan_node({"user_query": topic, "steps": [], "errors": []}, llm=model),
        "routes": lambda: provisional_route_node(state, llm=model),
        "diagnosis": lambda: diagnose_evidence_gaps_node(state, llm=model),
        "revision": lambda: scope_revision_node(state, llm=model),
        "rewrite": lambda: rewrite_research_query(topic, "years?", "2020-2024", llm=model),
        "keywords": lambda: generate_search_keywords(topic, model),
        "strategy": lambda: generate_search_strategy(topic, model),
    }
    with pytest.raises(signal) as stopped:
        operations[stage]()
    assert stopped.value is failure
    assert len(calls) == 1
    assert not state.get("steps")


def test_recovery_does_not_disable_novelty_on_invalid_configuration(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "evidence_recovery_min_query_novelty", "invalid")
    with pytest.raises(ValueError):
        diagnose_evidence_gaps(_route_state())


def test_retrieval_checks_restore_outer_budget_and_cancellation():
    import time
    from threading import Event

    from app.agent.execution_budget import budget_scope
    from app.core.retry_policy import (
        bounded_request_timeout,
        check_retrieval_execution,
        retrieval_cancellation,
    )

    cancelled = Event()
    with budget_scope({}, cancelled.is_set) as outer:
        with budget_scope({}), retrieval_cancellation() as stop:
            remaining = outer["deadline"] - time.monotonic()
            assert 0 < bounded_request_timeout(10**9) <= remaining
            stop()
            with pytest.raises(InterruptedError):
                check_retrieval_execution()
        check_retrieval_execution()
        cancelled.set()
        with pytest.raises(AgentExecutionCancelled):
            check_retrieval_execution()
    check_retrieval_execution()


@pytest.mark.parametrize("failure", ["threshold", "coverage"])
def test_failed_gap_diagnosis_cannot_mark_recovery_unnecessary(monkeypatch, failure):
    from app.agent.nodes.planning import diagnose_evidence_gaps_node, recovery_controller_node
    from app.core.config import get_settings

    state = _route_state()
    if failure == "threshold":
        monkeypatch.setattr(get_settings(), "evidence_recovery_min_query_novelty", "invalid")
    else:
        state["route_validation_report"]["coverage"]["evidence_understood_rate"] = "invalid"
    diagnose_evidence_gaps_node(state)
    assert state["evidence_gap_report"]["diagnosis_source"] == "failed"
    assert state["evidence_gap_report"]["needs_recovery"]
    assert state["steps"][-1]["status"] == "failed"
    for legacy in (False, True):
        if legacy:
            state["evidence_gap_report"]["needs_recovery"] = False
        recovery_controller_node(state)
        decision = state["recovery_decision"]
        assert decision["action"] == "DEGRADE"
        assert decision["status"] == "DEGRADED"
        assert "诊断失败" in decision["reason"]
        assert not decision["queries"]


@pytest.mark.parametrize("invalid", [-0.1, float("nan"), float("inf")])
def test_novelty_threshold_rejects_invalid_input(invalid):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="evidence_recovery_min_query_novelty"):
        Settings(_env_file=None, evidence_recovery_min_query_novelty=invalid)


def test_failed_diagnosis_after_route_search_persists_degraded_status():
    from app.agent.recovery.delegation_recovery import settle_after_analysis

    state = _route_state()
    state["route_validation_report"]["coverage"]["evidence_understood_rate"] = "invalid"
    state.update(recovery_round=1, incremental_retrieval=True, pending_evidence_recovery={
        "kind": "route", "decision": {"action": "TARGETED_SEARCH", "queries": ["temporal alignment"]},
        "before_card_ids": [], "coverage_before": 0.2, "core_before": {},
    })
    settle_after_analysis(state)
    assert state["evidence_gap_report"]["diagnosis_source"] == "failed"
    assert state["evidence_recovery_status"] == state["recovery_decision"]["status"] == "DEGRADED"
    assert state["recovery_history"][-1]["status"] == "DEGRADED"
    assert state["recovery_history"][-1]["queries"] == ["temporal alignment"]
    assert "pending_evidence_recovery" not in state and "incremental_retrieval" not in state


def test_claim_recovery_does_not_replace_a_failed_route_diagnosis():
    from app.agent.graph import build_research_actions
    from app.agent.recovery.evidence_recovery import targeted_search_kind
    from tests.review_cases import check_task, reject_overclaim, review_case

    state = review_case("failed-diagnosis")
    check_task(state, reject_overclaim)
    assert state["claim_verification"]["unsupported"] == 1
    routes = _route_state()
    for field in ("route_decisions", "route_validation_report", "provisional_framework"):
        state[field] = routes[field]
    state["route_validation_report"]["coverage"]["evidence_understood_rate"] = "invalid"
    handlers, _ = build_research_actions(state, llm=DiagnosisLLM())
    handlers["diagnose_evidence_gaps"](state, {})
    assert state["evidence_gap_report"]["diagnosis_source"] == "failed"
    assert state["recovery_decision"]["action"] == "DEGRADE"
    assert state["evidence_recovery_status"] == "DEGRADED"
    assert targeted_search_kind(state) == ""
