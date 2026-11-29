"""Main repairs a first draft's authorized reference minimum before delegating Writing."""
import copy

import pytest

from app.agent import graph
from app.agent.deliverable_router import check_generation_readiness, permits_reference_coverage_writing
from app.agent.execution_budget import budget_scope
from app.agent.task_main import TaskMainLoop
from app.core.config import get_settings
from app.services.durable_execution_service import durable_scope
from app.services.research_artifact_service import ResearchArtifactService
from app.services.research_execution_service import _STORE
from tests.retrieval_fakes import admitted_paper
from tests.test_generation_quality_gate import _card as bare_card
from tests.test_subagent_react import ScriptedLLM
from tests.test_v2_delegation_runtime import db, state


TOPIC = "few-shot action recognition"
ROUTE_QUERY = f"{TOPIC} prototypical network"


def _card(index):
    card = bare_card(index)
    claim = card["field_claims"]["research_problem"][0]
    card["evidence_spans"] = [{"evidence_id": claim["evidence_id"], "text": claim["source_text"],
                               "source_type": "abstract", "source_url": "https://example.test"}]
    return card


def _plan(ids):
    return [{"route_id": "r1", "claims": [{
        "claim_id": "original", "evidence_ids": [pid + ":e001" for pid in ids],
    }]}]


def _case(usable=118, authorized=94, material_count=118):
    current = state()
    evidence_cards = [_card(i) for i in range(1, usable + 1)]
    papers = [{"paper_id": f"p{i}", "title": f"{TOPIC} fixture {i}", "authors": ["Fixture"],
               "doi": f"10.1000/{i}", "year": 2024} for i in range(1, material_count + 1)]
    current.update(
        topic=TOPIC, intent="generate_review", agent_operation_mode="initial", delivery_mode="strict",
        core_deliverables=["research_status"], required_reference_count=100,
        start_year=2020, end_year=2026, max_papers_explicit=True,
        core_keywords=[TOPIC], keywords=[TOPIC, "irrelevant broad term"], searched_keywords=[TOPIC],
        ranked_papers=copy.deepcopy(papers), paper_details=copy.deepcopy(papers),
        paper_cards=evidence_cards, claim_plans=_plan(f"p{i}" for i in range(1, authorized + 1)),
        candidate_routes=[{"route_id": "r1", "name": "prototype matching",
                           "core_concepts": ["prototype matching"],
                           "concept_aliases": {"prototype matching": ["prototypical network"]}}],
        route_validation_report={"decisions": []},
    )
    current["retrieval_profile"] = {"mode": "hybrid"}
    current["ranked_papers"] = [admitted_paper(current, **paper) for paper in papers]
    current["paper_details"] = copy.deepcopy(current["ranked_papers"])
    return current


@pytest.mark.parametrize("case, operations", [
    ("refill", ["refill", "write"]),
    ("search", ["search", "fetch", "extract", "validate", "replan", "write"]),
    ("refresh", ["refresh", "extract", "validate", "replan", "write"]),
    ("ready", ["write"]),
])
def test_main_repairs_first_draft_count_in_order(db, monkeypatch, case, operations):
    before = 118 if case in {"refill", "ready"} else 94
    current = _case(before, 100 if case == "ready" else 94, 94 if case == "search" else 118)
    calls = []
    settings = get_settings()
    monkeypatch.setattr(settings, "enable_pdf_pipeline", False)
    monkeypatch.setattr(settings, "enable_global_evidence_gate", False)
    monkeypatch.setattr(settings, "agent_v2_local_strategy", "deterministic")
    monkeypatch.setattr(settings, "agent_v2_analysis_strategy", "inherit")
    llm = ScriptedLLM({"main_agent_decision": [
        ("delegate_agent", {"profile": "draft_generation", "goal": "write"}),
        ("request_finish", {}),
    ]})
    real_gate = graph.claim_evidence_gate_node

    def gate(work, llm=None, *, refill_only=False):
        if refill_only:
            calls.append("refill")
            assert check_generation_readiness(dict(work)).authorized_reference_count == 94
        return real_gate(work, llm=None, refill_only=refill_only)

    def search(work, **kwargs):
        calls.append("search")
        assert work["pending_evidence_recovery"]["decision"]["queries"] == [ROUTE_QUERY]
        assert work["incremental_search_window"] == {"start_year": 2020, "end_year": 2026}
        work["last_search_new_results"] = 6

    def rank(work, **kwargs):
        work["ranked_papers"] = [
            admitted_paper(work, paper_id=f"p{i}", title=f"{TOPIC} additional {i}", year=2024, authors=["Fixture"])
            for i in range(95, 101)
        ]

    def fetch(work, **kwargs):
        pending = work["pending_evidence_recovery"]
        if pending.get("refresh_paper_ids"):
            calls.append("refresh")
            assert pending["refresh_paper_ids"] == [f"p{i}" for i in range(95, 101)]
        else:
            calls.append("fetch")
            known = {p["paper_id"] for p in work["paper_details"]}
            work["paper_details"] += [p for p in work["ranked_papers"] if p["paper_id"] not in known]

    def extract(work, **kwargs):
        calls.append("extract")
        work["paper_cards"] = [_card(i) for i in range(1, 101)]

    def validate(work, **kwargs):
        calls.append("validate")
        work["route_validation_report"] = {"decisions": []}

    def replan(work, **kwargs):
        calls.append("replan")
        work["claim_plans"] = []

    def write(work, args):
        calls.append("write")
        result = check_generation_readiness(work)
        assert result.ready and result.authorized_reference_count == 100
        assert "pending_evidence_recovery" not in work
        work["writing_version"] = 1

    monkeypatch.setattr(graph, "claim_evidence_gate_node", gate)
    monkeypatch.setattr(graph, "claim_plan_node", replan)
    monkeypatch.setattr(graph, "search_node", search)
    monkeypatch.setattr(graph, "rank_node", rank)
    monkeypatch.setattr(graph, "fetch_detail_node", fetch)
    monkeypatch.setattr(graph, "extract_card_node", extract)
    monkeypatch.setattr(graph, "validate_routes_node", validate)
    handlers, _ = graph.build_research_actions(current, llm=llm)
    handlers["generate_deliverables"] = write
    token = _STORE.set(ResearchArtifactService(db))
    try:
        with budget_scope(current), durable_scope(db, "v2", current, current["agent_execution_budget"]):
            TaskMainLoop(llm).run(current, handlers=handlers,
                                  finish_validator=lambda work: work.get("writing_version") == 1)
    finally:
        _STORE.reset(token)
    assert calls == operations


def test_strict_count_gate_keeps_best_effort_for_draft_first():
    current = _case()
    readiness = check_generation_readiness(current)
    assert readiness.authorized_reference_count == 94
    assert not permits_reference_coverage_writing(current, readiness)
    current["delivery_mode"] = "draft_first"
    assert permits_reference_coverage_writing(current, readiness)


@pytest.mark.parametrize("mode, operation", [("strict", "report_blocked"), ("draft_first", "")])
def test_exhaustion_respects_delivery_mode(mode, operation):
    from app.agent.recovery.prewriting_recovery import prepare_prewriting_recovery

    current = _case()
    current["delivery_mode"] = mode
    current["prewriting_recovery"] = {"refill_stalled": True, "search_stalled": True, "refresh_attempted": True}
    assert prepare_prewriting_recovery(current, {"plan_claims": object()}) == operation
    assert current["prewriting_recovery"]["exhausted"] is True
    if mode == "strict":
        assert current["quality_gate"]["blocking_issues"][0]["code"] == "minimum_planned_references_not_met"
