"""Offline replay of the few-shot action recognition route recovery trace."""
import copy
import json

import pytest

from app.agent.action_registry import recovery_handoff_action
from app.agent.candidate_routes import build_candidate_routes
from app.agent.nodes.synthesis import final_answer_node
from app.agent.recovery.delegation_recovery import search_once, settle_after_analysis
from app.agent.recovery.evidence_recovery import decide_recovery, diagnose_evidence_gaps
from app.agent.route_validator import extract_route_paper_features, validate_route_evidence
from app.core.config import get_settings
from app.tools.cluster_papers import compile_dynamic_taxonomy


TOPIC = "少样本动作识别"
ENGLISH_TOPIC = "few-shot action recognition"
SCOPE = {"research_mode": "technology_oriented"}
ALIGNMENT = f"{ENGLISH_TOPIC} DTW"
PROTOTYPES = f"{ENGLISH_TOPIC} prototypical network"
CHINESE_PROTOTYPES = f"{TOPIC} 原型网络"


class Themes:
    def complete(self, prompt, **kwargs):
        assert kwargs["operation"] == "taxonomy_axis_induction"
        return json.dumps({"classification_axis": "method", "themes": [
            {"theme_id": "T1", "name": "时序对齐", "description": "时序对齐",
             "concept_aliases": {"动态时间规整": ["DTW", "dynamic time warping"]}},
            {"theme_id": "T2", "name": "视觉语言迁移", "description": "视觉语言迁移",
             "concept_aliases": {"文本提示": ["text prompt"], "视觉语言预训练": ["vision-language pretraining"]}},
            {"theme_id": "T3", "name": "原型度量", "description": "原型度量",
             "concept_aliases": {"原型网络": ["prototypical network"]}},
        ]})


def _card(i, title, method, dataset=""):
    return {"paper_id": f"P{i}", "title": title, "method": method, "research_problem": "",
            "dataset": dataset, "quality_status": "valid", "year": 2024}


def _trace(query_alternatives_used):
    cards = [
        _card(1, "Frame matching", "DTW and dynamic time warping"),
        _card(2, "DTW baseline", "text prompt"),
        _card(3, "Joint adaptation", "DTW and text prompt"),
        _card(4, "Video benchmark", "feature aggregation", "DTW"),
        _card(5, "Class prototypes", "prototypical network"),
        _card(6, "Prompt adaptation", "text prompt and vision-language pretraining"),
    ]
    history = [TOPIC, ENGLISH_TOPIC]
    if query_alternatives_used:
        history.extend([CHINESE_PROTOTYPES, f"{TOPIC} 原型度量"])
    state = {
        "topic": TOPIC, "core_keywords": [TOPIC, ENGLISH_TOPIC], "searched_keywords": history,
        "keywords": [TOPIC, ENGLISH_TOPIC], "research_semantic_frame": SCOPE,
        "intent": "generate_review", "agent_operation_mode": "initial", "delivery_mode": "strict",
        "core_deliverables": ["research_status"], "start_year": 2020, "end_year": 2026,
        "paper_cards": cards, "ranked_papers": copy.deepcopy(cards), "paper_details": copy.deepcopy(cards),
    }
    assert recovery_handoff_action(state) == "cluster_papers"
    taxonomy, _ = compile_dynamic_taxonomy(cards, Themes(), TOPIC, SCOPE)
    state["dynamic_taxonomy"] = taxonomy.model_dump()
    routes = build_candidate_routes(state)
    state["candidate_routes"] = routes
    frozen = copy.deepcopy(routes)
    labels = {r["route_id"]: r["name"] for r in routes}
    trace = {"assignments": [
        (row.paper_id, row.top_k, row.theme_scores) for row in taxonomy.assignments
    ], "route_ids": {name: key for key, name in labels.items()}, "decisions": [], "rounds": []}

    def validate():
        report = validate_route_evidence(routes, state["paper_cards"], semantic_frame=SCOPE,
                                         preserve_definitions=True)
        state.update(validated_routes=report["validated_routes"], route_decisions=report["decisions"],
                     route_validation_report=report)
        return {"matrix_size": sum(len(row) for row in report["feature_matrix"].values()),
                "routes": {labels[r["route_id"]]: {
                    "core": r["core_paper_ids"], "supporting": r["supporting_paper_ids"],
                } for r in report["validated_routes"]}}

    def decide():
        report = diagnose_evidence_gaps(state)
        state["evidence_gap_report"] = report.model_dump(mode="json")
        settings = get_settings()
        decision = decide_recovery(
            state, report, max_rounds=settings.evidence_recovery_max_rounds,
            max_route_attempts=settings.evidence_recovery_max_route_attempts,
            min_query_novelty=settings.evidence_recovery_min_query_novelty,
            max_scope_revisions=settings.evidence_recovery_max_scope_revisions,
            max_queries=settings.max_search_keywords,
        )
        state["recovery_decision"] = decision.model_dump(mode="json")
        trace["decisions"].append({
            "gaps": {g.route_name: g.core_evidence_deficit for g in report.gaps},
            "action": decision.action.value, "status": decision.status.value,
            "queries": decision.queries, "reason": decision.reason,
        })
        return decision

    trace["initial"] = validate()
    first_batch = [
        _card(7, "Alignment of sparse clips", "uses DTW"),
        _card(8, "Sparse classes and prototypes", "uses prototypical network"),
        _card(9, "Evaluation of visual prompts", "We compared with standard prototypical network."),
    ]
    for batch in [first_batch, [_card(10, "Prototype tuning", "uses prototypical network")]]:
        if decide().action.value != "TARGETED_SEARCH":
            break
        assert recovery_handoff_action(state) == "targeted_search"

        def search(work, **kwargs):
            work["last_search_new_results"] = len(batch)
            work["searched_keywords"] += work["pending_evidence_recovery"]["decision"]["queries"]

        def rank(work):
            work["ranked_papers"] = copy.deepcopy(batch)

        search_once(state, search=search, rank=rank)
        assert state["incremental_search_window"] == {"start_year": 2020, "end_year": 2026}
        assert recovery_handoff_action(state) == "fetch_metadata"
        state["paper_details"] += copy.deepcopy(batch)
        state["pending_evidence_recovery"]["metadata_checked"] = True
        assert recovery_handoff_action(state) == "extract_paper_cards"
        state["paper_cards"] += copy.deepcopy(batch)
        state["pending_evidence_recovery"]["cards_extracted"] = True
        assert recovery_handoff_action(state) == "validate_routes"
        trace["rounds"].append(validate())
        settle_after_analysis(state)
        assert state["candidate_routes"] == frozen
    else:
        decide()

    prototype = next(route for route in routes if route["name"] == "原型度量")
    controls = [
        _card(11, "Task-aware prototypes",
              "Compared with standard prototypical network, we propose a task-aware prototypical network for few-shot action recognition."),
        _card(12, "Baseline report", "We compared with standard prototypical network."),
    ]
    trace["contrast_controls"] = {
        card["paper_id"]: extract_route_paper_features(prototype, card).model_dump(
            include={"match_level", "core_evidence_reason", "comparison_mentions"},
        ) for card in controls
    }
    state["evidence_recovery_status"] = trace["decisions"][-1]["status"]
    return trace, state


@pytest.mark.parametrize("query_alternatives_used", [False, True], ids=["resolved", "exhausted"])
def test_scoped_query_recovery_trace(monkeypatch, query_alternatives_used):
    monkeypatch.setattr(get_settings(), "enable_global_evidence_gate", False)
    trace, state = _trace(query_alternatives_used)
    assert trace["assignments"][3][1] == []
    assert trace["initial"]["matrix_size"] == 18
    assert trace["initial"]["routes"]["时序对齐"] == {"core": ["P1", "P3"], "supporting": ["P2"]}
    assert trace["decisions"][0]["queries"] == [PROTOTYPES, ALIGNMENT]
    assert trace["rounds"][0]["matrix_size"] == 27
    assert trace["rounds"][0]["routes"]["原型度量"] == {"core": ["P5", "P8"], "supporting": ["P9"]}
    assert trace["contrast_controls"]["P11"]["match_level"] == "core"
    assert trace["contrast_controls"]["P12"]["match_level"] == "supporting"
    assert all(c["comparison_mentions"] == ["prototypical network"] for c in trace["contrast_controls"].values())

    if query_alternatives_used:
        last = trace["decisions"][-1]
        assert (last["action"], last["status"], last["queries"]) == ("DEGRADE", "EXHAUSTED", [])
        assert last["gaps"] == {"原型度量": 1}
        # Supply a verified writing fixture to isolate the final gate's handling of a route gap.
        state.update(
            review="## 研究现状\n\n原型度量方向的核心证据仍有限[p5]。",
            references=["Synthetic fixture reference."],
            citation_validation={"valid": True, "cited_ids": ["p5"], "metadata_quality_valid": True},
            claim_verification={"valid": True},
            generation_quality={"passed": True, "support_rate": 0.95},
            deliverable_validation=[{"valid": True, "errors": []}],
            steps=[], errors=[],
        )
        final_answer_node(state)
        assert state["quality_gate"]["passed"] is True
        warning = next(w for w in state["quality_gate"]["warnings"] if w["code"] == "route_evidence_target_not_met")
        assert [(r["route_name"], r["core_evidence_deficit"]) for r in warning["routes"]] == [("原型度量", 1)]
    else:
        assert trace["decisions"][1]["queries"] == [CHINESE_PROTOTYPES]
        assert trace["decisions"][-1]["action"] == "CONTINUE"
        assert trace["decisions"][-1]["gaps"] == {}
        assert trace["rounds"][1]["matrix_size"] == 30
        assert trace["rounds"][1]["routes"]["原型度量"]["core"] == ["P5", "P8", "P10"]
