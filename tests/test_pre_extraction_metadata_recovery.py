"""First-review metadata replenishment uses the real Main, controller and detail merge."""

import copy

import pytest

from app.agent import graph
from app.agent.execution_budget import budget_scope
from app.agent.nodes.retrieval import search_node
from app.agent.task_main import TaskMainLoop
from app.core.config import get_settings
from app.services.durable_execution_service import durable_scope
from app.services.research_artifact_service import ResearchArtifactService
from app.services.research_execution_service import _STORE
from tests.retrieval_fakes import admitted_paper
from tests.test_subagent_react import ScriptedLLM
from tests.test_v2_delegation_runtime import db, state


def _paper(index):
    return {
        "paper_id": f"p{index}", "title": f"Study of Few-Shot Action Recognition {index}",
        "authors": ["Fixture Author"], "year": 2024, "abstract": "Few-shot action recognition",
        "source": "arxiv",
    }


@pytest.mark.parametrize("initial_count, batches, limits, final_count", [
    (98, [20], [84], 118),
    (98, [1, 1], [84, 82], 100),
    (98, [0], [84], 98),
    (100, [], [], 100),
    (118, [], [], 118),
])
def test_main_replenishes_before_extraction_and_stops_at_user_minimum(
    db, monkeypatch, initial_count, batches, limits, final_count,
):
    current = state()
    current.update(
        agent_operation_mode="initial", intent="generate_review",
        topic="few-shot action recognition", core_deliverables=["research_background"],
        start_year=2020, end_year=2026, max_papers_explicit=True,
        required_reference_count=100, max_papers=100, retrieval_target=140, generation_limit=140,
        delivery_mode="strict", keywords=["few-shot action recognition"],
    )
    settings = get_settings()
    monkeypatch.setattr(settings, "enable_pdf_pipeline", False)
    monkeypatch.setattr(settings, "agent_v2_local_strategy", "deterministic")
    monkeypatch.setattr(settings, "agent_v2_analysis_strategy", "inherit")
    llm = ScriptedLLM({"main_agent_decision": [
        ("delegate_agent", {"profile": "initial_research", "goal": "initial search"}),
        ("delegate_agent", {"profile": "evidence_build", "goal": "extract evidence"}),
        ("report_blocked", {"reason": "stop after extraction"}),
    ]})
    requested, fetched, extracted = [], [], []
    batches = iter(batches)

    def rank_with_fixture(work, **kwargs):
        progress = work.get("metadata_recovery") or {}
        if progress.get("status") == "searching":
            assert work["incremental_search_window"] == {"start_year": 2020, "end_year": 2026}
            assert work["retrieval_target"] == 140
            assert len(work["candidate_papers"]) == 260 + sum(len(batch) for batch in fetched[1:])
            requested.append(progress["candidate_limit"])
            current_ids = {p["paper_id"] for p in work["candidate_papers"]}
            new = [_paper(i) for i in range(len(current_ids), len(current_ids) + next(batches))]
            work["candidate_papers"] += copy.deepcopy(new)
            work["ranked_papers"] = [admitted_paper(work, **paper) for paper in new]
        else:
            work["candidate_papers"] = [_paper(i) for i in range(260)]
            work["ranked_papers"] = [admitted_paper(work, **_paper(i)) for i in range(initial_count)]

    def fetch_fixture(papers):
        fetched.append([paper["paper_id"] for paper in papers])
        return copy.deepcopy(papers)

    def extract_fixture(work, **kwargs):
        extracted.extend(paper["paper_id"] for paper in work["paper_details"])
        work["paper_cards"] = [{"paper_id": pid, "quality_status": "invalid"} for pid in extracted]

    monkeypatch.setattr(graph, "_search_rank_with_refinement", rank_with_fixture)
    monkeypatch.setattr("app.tools.fetch_metadata.fetch_batch_details", fetch_fixture)
    monkeypatch.setattr(graph, "extract_card_node", extract_fixture)
    handlers, finish = graph.build_research_actions(current, llm=llm)
    handlers["validate_routes"] = lambda work, args: work.update(validated_routes=[{"route_id": "fixture"}])
    handlers["plan_claims"] = lambda work, args: None
    token = _STORE.set(ResearchArtifactService(db))
    try:
        with budget_scope(current), durable_scope(db, current["session_id"], current, current["agent_execution_budget"]):
            TaskMainLoop(llm).run(current, handlers=handlers, finish_validator=finish)
    finally:
        _STORE.reset(token)

    assert requested == limits
    assert len(extracted) == len(set(extracted)) == final_count
    assert set(fetched[0]) <= set(extracted)
    assert set(fetched[0]).isdisjoint({pid for batch in fetched[1:] for pid in batch})
    assert len(current["candidate_papers"]) == 260 + final_count - initial_count
    assert current["required_reference_count"] == 100
    assert current["metadata_recovery"]["verified_count"] == final_count
    assert "incremental_search_window" not in current
    assert "incremental_retrieval" not in current


def test_metadata_round_targets_the_gap_and_caps_net_new_candidates(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "default_search_sources", "arxiv")
    monkeypatch.setattr(settings, "max_results_per_keyword", 120)
    existing = [_paper(i) for i in range(260)]
    requests = []

    def search_fixture(**kwargs):
        requests.append((kwargs["start_year"], kwargs["end_year"], kwargs["max_results"]))
        return [*existing[:4], *(_paper(i) for i in range(260, 400))]

    monkeypatch.setattr("app.tools.search_papers.search_papers", search_fixture)
    current = {
        "topic": "few-shot action recognition", "keywords": ["few-shot action recognition"],
        "start_year": 2020, "end_year": 2026, "retrieval_target": 140,
        "candidate_papers": existing,
        "incremental_retrieval": True, "incremental_search_window": {"start_year": 2020, "end_year": 2026},
        "metadata_recovery": {"status": "searching", "candidate_limit": 84},
        "steps": [], "errors": [],
    }
    search_node(current)
    assert requests == [(2020, 2026, 84)]
    assert current["last_search_new_results"] == 84
    assert len(current["candidate_papers"]) == 344
    assert {p["paper_id"] for p in existing} <= {p["paper_id"] for p in current["candidate_papers"]}


def test_metadata_search_can_refine_when_the_fusion_window_is_already_large(monkeypatch):
    from app.agent import retrieval_loop
    from app.services import retrieval_ranking_service

    calls = []
    current = {
        "topic": "few-shot action recognition", "keywords": ["initial"],
        "start_year": 2020, "end_year": 2026, "required_reference_count": 100,
        "retrieval_target": 140, "candidate_papers": [_paper(0)],
        "incremental_retrieval": True, "metadata_recovery": {"status": "searching", "candidate_limit": 84},
        "steps": [], "errors": [],
    }
    monkeypatch.setattr(get_settings(), "search_refinement_max_rounds", 2)

    def search(work, **kwargs):
        calls.append(("search", list(work["keywords"])))
        work["last_search_new_results"] = 0 if len(calls) == 1 else 8

    def rank(work, **kwargs):
        work["ranked_papers"] = [_paper(0)]
        work["screening_report"] = {"hybrid": {"window_count": 150}}

    def refine(work, **kwargs):
        work["keywords"] = ["new"]
        work["steps"].append({"step_name": "refine_search", "status": "success"})

    monkeypatch.setattr(retrieval_loop, "search_node", search)
    monkeypatch.setattr(retrieval_loop, "rank_node", rank)
    monkeypatch.setattr(retrieval_loop, "refine_search_node", refine)
    monkeypatch.setattr(retrieval_ranking_service, "rank_candidates", lambda *a, **k: ([_paper(0)], {}))
    monkeypatch.setattr(retrieval_ranking_service, "screen_candidates", lambda *a, **k: ([_paper(0)], {}))
    retrieval_loop.search_rank_with_refinement(current, llm=object())

    assert calls == [("search", ["initial"]), ("search", ["new"])]
    assert current["retrieval_eligible_count"] == 1
    assert current["retrieval_requirement_met"] is False
