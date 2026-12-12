"""Convert evidence-based themes and planning anchors into stable route definitions."""

import hashlib
import re
from typing import Any, Mapping

from app.agent.route_targets import ROUTE_BASED_DELIVERABLES, derive_route_core_targets


def uses_candidate_routes(state: Mapping[str, Any]) -> bool:
    """Enable the workflow for new route-based reviews and their subsequent recovery."""
    return "candidate_routes" in state or (
        (state.get("agent_operation_mode") == "initial" or state.get("force_taxonomy_remediation") is True)
        and any(kind in ROUTE_BASED_DELIVERABLES for kind in state.get("core_deliverables") or [])
    )


def route_definitions(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    if "candidate_routes" in state:
        return state["candidate_routes"]
    return (state.get("provisional_framework") or {}).get("provisional_routes") or []


def _terms(values):
    return list(dict.fromkeys(str(value).strip() for value in values if str(value or "").strip()))


def _label_key(label):
    return re.sub(r"[\W_]+", "", str(label or "").casefold())


def _same_direction(cluster_route, anchor):
    name = _label_key(cluster_route["name"])
    if name == _label_key(anchor.get("name")):
        return True
    left, right = _concepts(cluster_route), _concepts(anchor)
    overlap = left & right
    return len(overlap) >= 2 and 2 * len(overlap) >= len(left | right)


def _concepts(route):
    return {_label_key(term) for term in route.get("core_concepts") or []} - {""}


def build_candidate_routes(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Membership seeds the route definition and remains independent of evidence validation."""
    taxonomy = state.get("dynamic_taxonomy") or {}
    available = {str(card["paper_id"]) for card in state.get("paper_cards") or []
                 if card.get("paper_id") and card.get("quality_status") != "invalid"}
    members: dict[str, list[str]] = {}
    secondary_members: dict[str, list[str]] = {}
    for item in taxonomy.get("assignments") or []:
        paper_id = str(item.get("paper_id") or "")
        if paper_id in available:
            members.setdefault(item.get("primary_theme_id"), []).append(paper_id)
            for secondary_id in item.get("secondary_theme_ids") or []:
                secondary_members.setdefault(secondary_id, []).append(paper_id)

    candidates: dict[str, dict[str, Any]] = {}
    technical = (state.get("research_semantic_frame") or {}).get("research_mode") in {
        "technology_oriented", "technical",
    }
    axis = taxonomy.get("classification_axis") or ("method" if technical else "")
    topic = state.get("canonical_topic") or state.get("topic") or ""
    for theme in taxonomy.get("themes") or []:
        name = str(theme.get("name") or "").strip()
        key = _label_key(name)
        paper_ids = members.get(theme.get("theme_id")) or []
        secondary_ids = secondary_members.get(theme.get("theme_id")) or []
        generic_names = {"其他相关研究", "其他", "其它", "未分类", "other", "misc", "miscellaneous", "unclassified", "当前研究证据"}
        if theme.get("theme_id") == "T_OTHER" or not key or not (paper_ids or secondary_ids) or key in generic_names or name.endswith("待补充证据"):
            continue
        if key in candidates:
            route = candidates[key]
            route["member_paper_ids"] = _terms([*route["member_paper_ids"], *paper_ids])
            route["secondary_member_paper_ids"] = _terms([*route["secondary_member_paper_ids"], *secondary_ids])
            continue
        aliases = theme.get("concept_aliases") or {}
        concepts = list(aliases) or _terms([name, *(theme.get("inclusion_criteria") or [])])
        route_id = "cluster-" + hashlib.sha256(key.encode()).hexdigest()[:16]
        candidates[key] = {
            "route_id": route_id,
            "name": name,
            "research_question": theme.get("description") or name,
            "concept_aliases": aliases,
            "classification_axis": axis,
            "core_concepts": concepts,
            "semantic_anchors": concepts,
            "method_concepts": concepts if technical else [],
            "inclusion_criteria": theme.get("inclusion_criteria") or concepts,
            "exclusion_criteria": _terms(theme.get("exclusion_criteria") or []),
            "search_queries": _terms([f"{topic} {name}"]),
            "member_paper_ids": _terms(paper_ids),
            "secondary_member_paper_ids": _terms(secondary_ids),
            "origins": ["cluster"],
        }

    routes = list(candidates.values())
    prior = (state.get("provisional_framework") or {}).get("provisional_routes") or []
    for anchor in prior:
        if not (anchor.get("route_id") and anchor.get("name")):
            continue
        aligned = next((route for route in candidates.values() if _same_direction(route, anchor)), None)
        if aligned is not None:
            # WHY: 先验查漏只补充溯源与查询线索，不扩张由证据得出的聚类边界。
            aligned["origins"] = ["cluster", "prior_anchor"]
            aligned["search_queries"] = _terms([*aligned["search_queries"], *(anchor.get("search_queries") or [])])
        elif not any(route["route_id"] == anchor["route_id"] for route in routes):
            routes.append({
                "classification_axis": axis,
                **anchor, "member_paper_ids": [], "origins": ["prior_anchor"],
            })
    targets = derive_route_core_targets({**state, "candidate_routes": routes, "route_decisions": []})
    for route in routes:
        route["core_evidence_target"] = targets.get(route["route_id"], 0)
        route["merge_candidates"] = [
            other["route_id"] for other in routes
            if other is not route and len(_concepts(route) & _concepts(other)) >= 2
        ]
    return routes
