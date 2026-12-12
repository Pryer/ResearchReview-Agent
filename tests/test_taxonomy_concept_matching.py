"""Offline behavioral checks for explainable initial assignments."""
import json

import pytest

from app.agent.candidate_routes import build_candidate_routes
from app.agent.route_validator import validate_route_evidence
from app.core.config import get_settings
from app.tools.cluster_papers import compile_dynamic_taxonomy


class Themes:
    def complete(self, prompt, **kwargs):
        return json.dumps({"classification_axis": "method", "themes": [
            {"theme_id": "T1", "name": "路径对齐",
             "concept_aliases": {"动态时间规整": ["DTW", "dynamic time warping"]}},
            {"theme_id": "T2", "name": "文本迁移", "concept_aliases": {"文本提示": ["text prompt"]}},
        ]})


def classify(cards):
    return compile_dynamic_taxonomy(cards, Themes(), "动作识别", {"research_mode": "technology_oriented"})[0]


def test_field_hits_and_alias_count_survive_route_validation():
    cards = [
        {"paper_id": "a", "method": "Uses DTW and dynamic time warping", "dataset": "text prompt"},
        {"paper_id": "b", "method": "uses dynamic time warping", "title": "DTW"},
        {"paper_id": "c", "method": "enclosedDTWtoken", "dataset": "DTW"},
        {"paper_id": "d", "method": "uses text prompt", "title": "DTW"},
    ]
    taxonomy = classify(cards).model_dump()
    a, b, c, d = taxonomy["assignments"]
    assert a["theme_scores"] == b["theme_scores"]
    assert a["concept_hits"]["T1"] == [{"field": "method", "concept": "动态时间规整", "term": "DTW"}]
    assert a["top_k"][0] == "T1" and a["margin"] > 0
    assert c["match_status"] == "unassigned" and c["primary_theme_id"] == "T_OTHER"
    assert d["top_k"] == ["T2", "T1"]
    routes = build_candidate_routes({"dynamic_taxonomy": taxonomy, "paper_cards": cards,
                                    "research_semantic_frame": {"research_mode": "technology_oriented"}})
    assert len(routes) == 2
    report = validate_route_evidence(routes, cards, preserve_definitions=True)
    matrix = report["feature_matrix"][routes[0]["route_id"]]
    assert set(matrix) == {"a", "b", "c", "d"}
    assert matrix["a"]["method_compatibility"] > 0 and matrix["d"]["method_compatibility"] == 0
    assert matrix["d"]["concept_hits"][0]["field"] == "title"


def test_uniform_technical_theme_does_not_split_on_dataset():
    cards = [{"paper_id": str(i), "method": "DTW", "title": "Study", "dataset": str(i % 2)} for i in range(30)]
    result = classify(cards)
    assert {item.primary_theme_id for item in result.assignments} == {"T1"}
    assert result.induction_stats["selected_cards"] == 30


def test_compact_prompt_samples_only_when_it_exceeds_budget(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "agent_context_window_tokens", settings.llm_max_tokens + 8000)
    cards = [{"paper_id": str(i), "title": "Study", "method": "DTW " * 60} for i in range(100)]
    result = classify(cards)
    stats = result.induction_stats
    assert stats["initial_prompt_token_upper_bound"] > 8000 >= stats["sent_prompt_token_upper_bound"]
    assert 0 < stats["selected_cards"] <= settings.taxonomy_induction_limit
    assert len(result.assignments) == len(cards)

def test_recovery_counts_only_adopted_methods_and_finds_the_hidden_gap():
    from app.agent.recovery.evidence_recovery import diagnose_evidence_gaps

    cards = [
        {"paper_id": "P1", "title": "Frame matching", "method": "DTW and dynamic time warping"},
        {"paper_id": "P2", "title": "DTW baseline", "method": "text prompt"},
        {"paper_id": "P3", "title": "Joint adaptation", "method": "DTW and text prompt"},
        {"paper_id": "P4", "title": "Video benchmark", "method": "feature aggregation", "dataset": "DTW"},
        {"paper_id": "P5", "title": "Independent route", "method": "prototype matching"},
        {"paper_id": "P6", "title": "Prompt adaptation", "method": "text prompt"},
    ]
    taxonomy = classify(cards)
    prototype = taxonomy.themes[0].model_copy(update={
        "theme_id": "T3", "name": "原型度量", "concept_aliases": {"原型匹配": ["prototype matching"]},
    })
    from app.tools.cluster_papers import _complete_sampled_assignments

    taxonomy.themes.append(prototype)
    taxonomy.assignments.clear()
    taxonomy = _complete_sampled_assignments(taxonomy, cards)
    state = {"topic": "动作识别", "paper_cards": cards, "dynamic_taxonomy": taxonomy.model_dump(),
             "research_semantic_frame": {"research_mode": "technology_oriented"},
             "core_deliverables": ["research_status"]}
    routes = build_candidate_routes(state)
    report = validate_route_evidence(routes, cards, preserve_definitions=True)
    by_name = {r["name"]: r for r in report["validated_routes"]}
    alignment = by_name["路径对齐"]
    assert alignment["core_paper_ids"] == ["P1", "P3"]
    assert alignment["supporting_paper_ids"] == ["P2"]
    assert by_name["文本迁移"]["core_paper_ids"] == ["P2", "P3", "P6"]
    assert by_name["原型度量"]["core_paper_ids"] == ["P5"]
    matrix = report["feature_matrix"][alignment["route_id"]]
    assert len(matrix) == 6
    assert matrix["P2"]["core_evidence_reason"] == "method_or_claim_match_missing"
    state.update(candidate_routes=routes, validated_routes=report["validated_routes"],
                 route_decisions=report["decisions"], route_validation_report=report)
    gaps = diagnose_evidence_gaps(state)
    assert {g.route_name: g.core_evidence_deficit for g in gaps.gaps} == {"路径对齐": 1, "原型度量": 2}


def test_zero_score_exclusion_and_stable_ties():
    from app.tools.cluster_papers import _complete_sampled_assignments

    cards = [
        {"paper_id": "tie", "method": "DTW and text prompt"},
        {"paper_id": "zero", "method": "feature aggregation", "dataset": "DTW"},
        {"paper_id": "positive", "method": "DTW"},
    ]
    taxonomy = classify(cards)
    first = {a.paper_id: a for a in taxonomy.assignments}
    taxonomy.themes.reverse()
    taxonomy.assignments.clear()
    second = {a.paper_id: a for a in _complete_sampled_assignments(taxonomy, cards).assignments}
    assert first["tie"].primary_theme_id == second["tie"].primary_theme_id
    assert first["tie"].top_k == second["tie"].top_k
    assert first["tie"].match_status == "ambiguous"
    assert first["zero"].top_k == second["zero"].top_k == []
    assert first["zero"].theme_scores == {"T1": 0, "T2": 0}
    assert first["positive"].top_k == ["T1"]

@pytest.mark.parametrize("method, claims, axis, level, comparison", [
    ("We compared with DTW.", {}, "method", "supporting", True),
    ("We compare our approach with DTW.", {}, "method", "supporting", True),
    ("We use DTW as a baseline.", {}, "method", "supporting", True),
    ("We do not use DTW.", {}, "method", "supporting", True),
    ("使用文本提示，与 DTW 进行对比。", {}, "method", "supporting", True),
    ("以 DTW 为基线。", {}, "method", "supporting", True),
    ("我们使用 DTW 和文本提示。", {}, "method", "core", False),
    ("We used DTW and outperformed the baseline.", {}, "method", "core", False),
    ("We adopt DTW and compare with DTW in an ablation.", {}, "method", "core", True),
    ("We improve on the DTW baseline.", {}, "method", "core", False),
    ("", {"method": [{"claim": "We adopted DTW"}]}, "method", "core", False),
    ("", {"method": [{"claim": "We adopted DTW", "explicitly_reported": False}]}, "method", "supporting", False),
    ("", {"evaluation": [{"claim": "We compared with DTW"}]}, "method", "supporting", True),
    ("", {}, "research_problem", "core", False),
])
def test_method_core_requires_a_match_outside_comparison(method, claims, axis, level, comparison):
    route = {
        "route_id": "r", "name": "时序对齐", "classification_axis": axis,
        "core_concepts": ["动态时间规整"], "method_concepts": ["动态时间规整"],
        "concept_aliases": {"动态时间规整": ["DTW"]},
    }
    from app.agent.route_validator import extract_route_paper_features

    card = {"title": "DTW baseline", "method": method, "field_claims": claims}
    features = extract_route_paper_features(route, card)
    assert features.match_level == level
    assert bool(features.comparison_mentions) is comparison
