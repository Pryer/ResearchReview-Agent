"""Route discovery and repair through the task Main with offline provider responses."""

import copy

import pytest

from app.agent import graph
from app.agent.action_registry import recovery_handoff_action
from app.agent.candidate_routes import build_candidate_routes
from app.agent.execution_budget import budget_scope
from app.agent.task_main import TaskMainLoop
from app.core.config import get_settings
from app.services.durable_execution_service import durable_scope
from app.services.research_artifact_service import ResearchArtifactService
from app.services.research_execution_service import _STORE
from tests.retrieval_fakes import admitted_paper
from tests.test_route_validator import _behavior_card, _route_with
from tests.test_subagent_react import ScriptedLLM
from tests.test_v2_delegation_runtime import db, state


ALIGNMENT = ["时序对齐", "帧间匹配", "动态时间规整"]
TRANSFER = ["跨模态迁移", "视觉语言对齐", "文本提示学习"]


def _taxonomy():
    return {
        "themes": [{"theme_id": "T1", "name": "时序对齐",
                    "inclusion_criteria": ALIGNMENT}],
        "assignments": [{"primary_theme_id": "T1", "paper_id": f"alignment-{i}"} for i in range(3)],
    }


def _priors():
    return {"provisional_routes": [
        _route_with("prior-alignment", ALIGNMENT[0], "如何实现帧间匹配？", ALIGNMENT),
        {**_route_with("prior-transfer", TRANSFER[0], "如何用文本提示学习迁移？", TRANSFER),
         "search_queries": ["少样本动作识别 跨模态迁移 视觉语言对齐"]},
    ]}


def _paper(paper_id, concepts):
    text = " ".join(concepts)
    distinctive_title = {
        "alignment-0": "利用骨架关节描述局部的连续运动",
        "alignment-1": "估计并修正不同表演者的速度变化",
        "alignment-2": "从稀疏观测重建事件发生顺序",
        "transfer-0": "通过自然语言描述辅助标注",
        "transfer-1": "将静态图像语义迁移到动态片段",
        "transfer-2": "利用外部文本定义区分细粒度类别",
    }[paper_id]
    return {
        "paper_id": paper_id, "title": f"{distinctive_title}的少样本动作识别", "abstract": text,
        "authors": ["Fixture Author"],
        "source": "arxiv", "year": 2024, "doi": f"10.1000/{paper_id}",
    }


@pytest.mark.parametrize("batch_sizes, rejected", [
    ([3], False), ([0], False), ([3], True), ([1, 2], False),
])
def test_main_clusters_once_then_searches_and_revalidates_frozen_routes(db, monkeypatch, batch_sizes, rejected):
    current = state()
    initial = [_paper(f"alignment-{i}", ALIGNMENT) for i in range(3)]
    added = [_paper(f"transfer-{i}", TRANSFER) for i in range(sum(batch_sizes))]
    batches = iter(batch_sizes)
    offset = 0
    current_batch = []
    cards = {p["paper_id"]: {**_behavior_card(p["paper_id"], p["abstract"]),
                             "title": p["title"], "doi": p["doi"]}
             for p in [*initial, *added]}
    accepted = 0 if rejected else len(added)
    current.update(
        agent_operation_mode="initial", intent="generate_review",
        topic="少样本动作识别", core_deliverables=["research_status"],
        start_year=2020, end_year=2026, delivery_mode="strict",
        research_semantic_frame={"research_mode": "technology_oriented"},
        keywords=["少样本动作识别"], searched_keywords=["少样本动作识别"],
        provisional_framework=_priors(),
        retrieval_profile={"mode": "hybrid"},
    )
    current["ranked_papers"] = [admitted_paper(current, **paper) for paper in initial]
    current["paper_details"] = copy.deepcopy(current["ranked_papers"])
    settings = get_settings()
    monkeypatch.setattr(settings, "enable_pdf_pipeline", False)
    monkeypatch.setattr(settings, "enable_global_evidence_gate", False)
    monkeypatch.setattr(settings, "agent_v2_local_strategy", "deterministic")
    monkeypatch.setattr(settings, "agent_v2_analysis_strategy", "inherit")
    llm = ScriptedLLM({"main_agent_decision": [
        ("delegate_agent", {"profile": "evidence_build", "goal": "build evidence"}),
        ("delegate_agent", {"profile": "evidence_build", "goal": "plan claims"}),
        ("report_blocked", {"reason": "stop after route recovery"}),
    ]})
    calls = []
    validated = []

    def extract(work, **kwargs):
        calls.append("extract")
        work["paper_cards"] = [copy.deepcopy(cards[p["paper_id"]]) for p in work["paper_details"]]

    def cluster(work, **kwargs):
        calls.append("cluster")
        work["dynamic_taxonomy"] = _taxonomy()

    def validate(work, **kwargs):
        calls.append("validate")
        original = copy.deepcopy(work["candidate_routes"])
        real_validate(work, llm=None)
        assert work["candidate_routes"] == original
        validated.append(copy.deepcopy(work["candidate_routes"]))

    def search(work, **kwargs):
        nonlocal offset, current_batch
        calls.append("search")
        count = next(batches)
        current_batch = added[offset:offset + count]
        offset += count
        pending = work["pending_evidence_recovery"]
        assert pending["decision"]["affected_route_ids"] == ["prior-transfer"]
        assert pending["decision"]["route_targets"] == {"prior-transfer": 3}
        assert work["incremental_search_window"] == {"start_year": 2020, "end_year": 2026}
        work["last_search_new_results"] = len(current_batch)
        work["searched_keywords"] += pending["decision"]["queries"]

    def rank(work, **kwargs):
        work["ranked_papers"] = [admitted_paper(work, **paper) for paper in current_batch]

    def fetch(papers):
        calls.append("fetch")
        assert {p["paper_id"] for p in papers} == {p["paper_id"] for p in current_batch}
        return [{**p, "year": 2019} for p in papers] if rejected else copy.deepcopy(papers)

    real_validate = graph.validate_routes_node
    monkeypatch.setattr(graph, "extract_card_node", extract)
    monkeypatch.setattr(graph, "cluster_node", cluster)
    monkeypatch.setattr(graph, "validate_routes_node", validate)
    monkeypatch.setattr(graph, "search_node", search)
    monkeypatch.setattr(graph, "rank_node", rank)
    monkeypatch.setattr("app.tools.fetch_metadata.fetch_batch_details", fetch)
    handlers, finish = graph.build_research_actions(current, llm=llm)
    handlers["plan_claims"] = lambda work, args: calls.append("plan")
    token = _STORE.set(ResearchArtifactService(db))
    try:
        with budget_scope(current), durable_scope(db, "v2", current, current["agent_execution_budget"]):
            TaskMainLoop(llm).run(current, handlers=handlers, finish_validator=finish)
    finally:
        _STORE.reset(token)

    expected = ["extract", "cluster", "validate"]
    for count in batch_sizes:
        expected.extend(["search", *(["fetch"] if count else []),
                         *(["extract"] if count and not rejected else []), "validate"])
    assert calls == [*expected, "plan"]
    assert all(routes == validated[0] for routes in validated)
    assert current["candidate_taxonomy"] == _taxonomy()
    cluster_route, prior = current["candidate_routes"]
    assert cluster_route["origins"] == ["cluster", "prior_anchor"]
    assert prior["route_id"] == "prior-transfer"
    assert prior["origins"] == ["prior_anchor"]
    assert prior["member_paper_ids"] == []
    assert prior["core_evidence_target"] == 3
    assert prior["merge_candidates"] == []
    assert current["route_recovery_attempts"] == {"prior-transfer": len(batch_sizes)}
    assert current["route_recovery_progress"]["prior-transfer"]["core_after"] == accepted
    assert len(current["paper_cards"]) == 3 + accepted
    assert {theme["theme_id"] for theme in current["dynamic_taxonomy"]["themes"]} == {
        cluster_route["route_id"], *({"prior-transfer"} if accepted else set()),
    }
    assert current["recovery_decision"]["action"] == ("CONTINUE" if accepted else "DEGRADE")
    assert recovery_handoff_action(current) == ""


def test_taxonomy_membership_is_a_seed_and_ignores_invalid_cards():
    current = {
        "dynamic_taxonomy": _taxonomy(), "provisional_framework": _priors(),
        "paper_cards": [dict(paper_id="alignment-0", quality_status="valid"),
                        dict(paper_id="alignment-1", quality_status="invalid")],
    }
    assert build_candidate_routes(current)[0]["member_paper_ids"] == ["alignment-0"]
    assert build_candidate_routes(current)[1]["member_paper_ids"] == []
