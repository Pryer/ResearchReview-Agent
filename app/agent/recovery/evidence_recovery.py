"""路线证据恢复：语义诊断、确定性决策和边际收益计算。

本模块不请求论文数据源，也不控制工作流循环。外部检索仍由现有 search/rank/fetch
节点完成；这里只生成结构化诊断和可审计的控制决策。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Mapping

from app.core.json_utils import parse_json_object
from app.core.logger import get_logger
from app.core.source_capabilities import (
    is_chinese_query,
    is_generic_search_keyword,
    sanitize_search_keyword,
)
from app.runtime_kernel import is_control_exception
from app.schemas.recovery_schema import (
    EvidenceGapReport,
    RecoveryAction,
    RecoveryDecision,
    RecoveryStatus,
    RouteEvidenceGap,
    RouteGapType,
)

logger = get_logger(__name__)

# 由验证阶段执行或提出的路线结构修订；这些路线的缺口属于结构问题而非检索问题。
_STRUCTURAL_ROUTE_ACTIONS = {
    "MERGE", "MERGED_INTO", "SPLIT", "SPLIT_INTO", "REDEFINE_BOUNDARY",
    "OUTLIER_CHECK", "ADD_NEW_ROUTE", "ADD_NEW_ROUTE_CANDIDATE",
}
# 结构修订已落地，父路线证据已转移到子路线，无需再补检索。
_RESOLVED_STRUCTURAL_ACTIONS = {
    "MERGED_INTO", "SPLIT_INTO", "REDEFINE_BOUNDARY", "OUTLIER_CHECK",
    "ADD_NEW_ROUTE",
}


def route_recovery_stop_reason(state: Mapping[str, Any]) -> str:
    """调度与执行共用的恢复边界；耗尽后不再调用模型重复诊断。"""
    from app.agent.recovery.generation_recovery import recovery_action_count
    from app.core.config import get_settings

    settings = get_settings()
    if not settings.enable_evidence_recovery or state.get("allow_evidence_expansion") is False:
        return "当前任务未允许继续补充证据"
    if int(state.get("recovery_round") or 0) >= settings.evidence_recovery_max_rounds:
        return f"已达到证据恢复检索上限 {settings.evidence_recovery_max_rounds} 轮"
    if recovery_action_count(state) >= settings.recovery_total_action_budget:
        return "已达到任务恢复动作上限"
    if state.get("evidence_recovery_status") == RecoveryStatus.EXHAUSTED.value:
        return "路线证据恢复已因边际收益或查询预算不足停止"
    return ""


def should_repair_citation_gap(state: Mapping[str, Any]) -> bool:
    """引用补检索的真实执行条件；阻断说明不视为可修复正文。"""
    from app.core.citation_syntax import extract_citation_ids

    if state.get("citation_gap_repair_attempted"):
        return False
    if not extract_citation_ids(str(state.get("review") or state.get("body") or "")):
        return False
    if not state.get("max_papers_explicit", False):
        return False
    required = int(state.get("required_reference_count") or 0)
    cited = int(state.get("unique_cited_paper_count") or 0)
    return bool(0 < cited < required and (state.get("candidate_papers") or state.get("paper_details")))


def targeted_search_kind(state: Mapping[str, Any]) -> str:
    if state.get("allow_evidence_expansion") is False or state.get("pending_evidence_recovery"):
        return ""
    # WHY: 成文引用修复与路线补搜使用不同边界；路线耗尽不能误禁尚未尝试的引用修复。
    if should_repair_citation_gap(state):
        return "citation"
    from app.agent.recovery.metadata_recovery import metadata_search_needed

    if metadata_search_needed(state):
        return "metadata"
    decision = state.get("recovery_decision") or {}
    if ((state.get("prewriting_recovery") or {}).get("phase") == "search"
            and decision.get("kind") == "prewriting" and decision.get("queries")):
        return "prewriting"
    if route_recovery_stop_reason(state):
        return ""
    if (decision.get("kind") == "quality" and decision.get("action") == "TARGETED_SEARCH"
            and decision.get("queries") and (state.get("evidence_gap_report") or {}).get("quality_claim_gaps")):
        from app.agent.recovery.generation_recovery import input_fingerprint
        # WHY: 查询只适用于被Analysis诊断的正文/证据/授权，资料变化后必须重新诊断。
        if (state.get("evidence_gap_report") or {}).get("quality_input_fingerprint") == input_fingerprint(state):
            return "quality"
        return ""
    if ((state.get("evidence_gap_report") or {}).get("needs_recovery")
            and decision.get("action") in {"TARGETED_SEARCH", "QUERY_FILTER_REVISION"}
            and decision.get("queries")):
        return "route"
    return ""


def _query_tokens(text: str) -> set[str]:
    normalized = str(text or "").strip().casefold()
    latin = set(re.findall(r"[a-z0-9]+", normalized))
    chinese_chunks = re.findall(r"[\u4e00-\u9fff]+", normalized)
    chinese = {
        chunk[index:index + 2]
        for chunk in chinese_chunks
        for index in range(max(1, len(chunk) - 1))
        if chunk[index:index + 2]
    }
    return latin | chinese


def query_novelty(query: str, historical_queries: list[str]) -> float:
    """返回查询相对历史查询的语义词项新颖度（1 为完全新）。"""
    tokens = _query_tokens(query)
    return _token_novelty(tokens, (_query_tokens(previous) for previous in historical_queries))


def _token_novelty(tokens, history):
    if not tokens:
        return 0.0
    similarity = max((len(tokens & old) / len(tokens | old) for old in history), default=0.0)
    return 1.0 - similarity


def _source_health(state: Mapping[str, Any]) -> str:
    diagnostics = state.get("source_diagnostics") or []
    outcomes = [
        str(
            item.get("outcome") or item.get("status")
            if isinstance(item, dict)
            else getattr(item, "outcome", None) or getattr(item, "status", "")
        ).strip().lower()
        for item in diagnostics
    ]
    outcomes = [item for item in outcomes if item]
    if not outcomes:
        return "unknown"
    succeeded = sum(item in {"success_with_results", "success"} for item in outcomes)
    empty = sum(item in {"success_empty", "empty"} for item in outcomes)
    failed = sum(item in {
        "rate_limited", "timeout", "authentication_failed", "api_failed",
        "failed", "human_action_required",
    } for item in outcomes)
    skipped = sum(item in {"query_not_adapted", "skipped"} for item in outcomes)
    if failed and not succeeded and not empty:
        return "unavailable"
    if not succeeded and not empty and skipped:
        return "empty"
    if failed:
        return "partial"
    if empty and not succeeded:
        return "empty"
    if empty:
        # WHY: 请求成功但零结果只证明来源可访问，不证明它为本任务提供了证据。
        # 与有结果的 success 混为 healthy 会隐藏英文源空召回等覆盖缺口。
        return "partial"
    return "healthy"


def _fallback_route_queries(route: dict[str, Any]) -> list[str]:
    queries = [
        str(item).strip()
        for item in route.get("search_queries") or []
        if str(item).strip()
    ]
    if not queries:
        concepts = [
            str(item).strip()
            for item in route.get("core_concepts") or []
            if str(item).strip()
        ]
        if concepts:
            queries.append(" ".join(concepts[:4]))
    return list(dict.fromkeys(queries))


def _regenerated_route_queries(
    route: dict[str, Any],
    historical: list[str],
    min_novelty: float,
) -> list[str]:
    """为该路线重新生成检索词（确定性，不依赖 LLM）。

    WHY: 直接复用路线首轮查询会让 query_novelty 接近 0，控制器随即 DEGRADE，
    补检索空转。这里的再生成只用路线自己的核心概念做窄化组合：单概念与
    概念对相对历史宽查询是词项子集，天然具备新颖度；更窄的检索式恰好是
    补特定方向时需要的口径。全部候选仍受新颖度门槛约束。
    """
    base = _fallback_route_queries(route)
    novel = [
        query for query in base
        if query_novelty(query, historical) >= min_novelty
    ]
    if novel:
        return novel

    concepts = [
        str(item).strip()
        for item in route.get("core_concepts") or []
        if str(item).strip()
    ]
    candidates: list[str] = [*concepts]
    for index, first in enumerate(concepts):
        for second in concepts[index + 1:]:
            candidates.append(f"{first} {second}")
    regenerated = [
        query for query in dict.fromkeys(candidates)
        if query_novelty(query, historical) >= min_novelty
    ]
    return regenerated or base


def _route_query_anchors(state: Mapping[str, Any]) -> dict[bool, str]:
    """Select one known topic anchor per language from the prepared search plan."""
    if "candidate_routes" not in state:
        return {}
    frame = state.get("research_semantic_frame") or {}
    values = [state.get("canonical_topic"), frame.get("canonical_topic"), state.get("topic")]
    values.extend(state.get("core_keywords") or [])
    for query, role in (state.get("scope_query_roles") or {}).items():
        if role == "topic_recall":
            values.append(query)
    anchors: dict[bool, str] = {}
    for value in values:
        if isinstance(value, dict):
            value = value.get("keyword") or value.get("query")
        clean = sanitize_search_keyword(str(value or ""))
        if clean and not is_generic_search_keyword(clean) and _query_tokens(clean):
            anchors.setdefault(is_chinese_query(clean), clean)
    return anchors


def _scoped_query(query: str, anchors: dict[bool, str]) -> tuple[str, set[str], set[str]] | None:
    clean = sanitize_search_keyword(query)
    if not clean or is_generic_search_keyword(clean):
        return None
    anchor = anchors.get(is_chinese_query(clean))
    if not anchor:
        return None
    anchor_tokens = _query_tokens(anchor)
    query_tokens = _query_tokens(clean)
    if query_tokens <= anchor_tokens:
        return None
    if not anchor_tokens <= query_tokens:
        clean = f"{anchor} {clean}"
    return clean, anchor_tokens, query_tokens - anchor_tokens


def _scoped_route_candidates(route, anchors):
    aliases = route.get("concept_aliases") or {}
    concepts = list(dict.fromkeys([*(route.get("core_concepts") or []), *aliases]))
    terms = [alias for concept in concepts for alias in aliases.get(concept, [])]
    terms.extend(concepts)
    terms.extend(route.get("search_queries") or [])
    terms.append(route.get("name") or "")
    queries: dict[frozenset[str], str] = {}
    for term in terms:
        scoped = _scoped_query(term, anchors)
        if scoped:
            query = scoped[0]
            queries.setdefault(frozenset(_query_tokens(query)), query)
    # WHY: 英文方向优先，中文方向可在后续轮次补充。两者都依赖检索计划里已知的主题锚点。
    return sorted(queries.values(), key=is_chinese_query)


def _deterministic_route_gaps(state: Mapping[str, Any], *, min_novelty: float) -> list[RouteEvidenceGap]:
    from app.agent.candidate_routes import route_definitions
    from app.agent.route_targets import derive_route_core_targets, route_diversity_deficits

    # WHY: SPLIT 产出的子路线（{parent}_S{i}）和 scope 修订后的路线不在
    # provisional_routes 里，只用它建 route_map 会让这些路线永远诊断不出缺口。
    route_map = {
        str(route.get("route_id") or ""): route
        for route in [
            *route_definitions(state),
            *(state.get("validated_routes") or []),
        ]
        if route.get("route_id")
    }
    targets = derive_route_core_targets(state)
    core_papers = {
        str(route.get("route_id") or ""): [
            str(paper_id) for paper_id in route.get("core_paper_ids") or []
        ]
        for route in state.get("validated_routes") or []
        if route.get("route_id")
    }
    diversity = route_diversity_deficits(state, core_papers)
    historical = list(state.get("searched_keywords") or [])
    anchors = _route_query_anchors(state)
    gaps: list[RouteEvidenceGap] = []
    for decision in state.get("route_decisions") or []:
        route_id = str(decision.get("route_id") or "")
        if not route_id or route_id not in route_map:
            continue
        route = route_map[route_id]
        action = str(decision.get("action") or "").upper()
        status = str(decision.get("status") or "").upper()
        if "candidate_routes" in state and status == "DROP":
            continue
        diagnosis = str(decision.get("diagnosis") or "").upper()
        scores = dict(decision.get("scores") or {})
        core_count = int(scores.get("core_paper_count") or 0)
        paper_count = int(scores.get("paper_count") or 0)
        target = int(targets.get(route_id) or 0)
        deficit = max(0, target - core_count)
        sufficiency = decision.get("evidence_sufficiency") or {}
        # WHY: mean_route_fit 与 supporting_threshold 不是 scores 的固定字段。
        # 缺失时按 0.0 互比恒成立，每条路线都会被标成精度缺口，使 decide_recovery
        # 误选 QUERY_FILTER_REVISION（收窄过滤），真实的核心证据缺口反而补不上。
        precision_gap = (
            paper_count > core_count
            and "mean_route_fit" in scores
            and "supporting_threshold" in scores
            and float(scores.get("mean_route_fit") or 0.0)
            <= float(scores.get("supporting_threshold") or 0.0)
        )

        # WHY: 结构动作必须先于 deficit 判定。SPLIT_INTO/MERGED_INTO 的父路线证据
        # 已转移到子路线，其 scores 为空，按 0 篇核心证据算出的 deficit 是幻影，
        # 会把已完成的结构修订报成永远无法闭合的检索缺口，钉死 needs_recovery。
        if action in _STRUCTURAL_ROUTE_ACTIONS:
            gap_type = RouteGapType.ROUTE_STRUCTURE_GAP
            reason = f"路线结构已由验证阶段执行或提出 {action}。"
            resolved = action in _RESOLVED_STRUCTURAL_ACTIONS
        elif (
            action in {"DROP", "TARGETED_SEARCH"}
            or diagnosis == "INSUFFICIENT_EVIDENCE"
            or deficit > 0
            # WHY: WEAK 但核心证据已达目标且验证器判定充分的路线不再触发补检索，
            # 否则充分性 1.00、缺口 0 的路线会让恢复循环无法收敛。
            or (status == "WEAK" and sufficiency.get("sufficient") is False)
        ):
            gap_type = (
                RouteGapType.SEARCH_PRECISION_GAP
                if precision_gap
                else RouteGapType.SEARCH_COVERAGE_GAP
            )
            validity = decision.get("route_validity") or {}
            # WHY: evidence_sufficiency.score 的分母是固定低阈值
            # route_min_core_evidence，分子含半权支撑证据，任何正常规模的路线都被
            # min(1.0, ...) 削平到 1.00（global_evidence_gate 已注明并只当兜底）。
            # 把它印在“缺口 N 篇”旁边会得到自相矛盾的诊断，而这段文案会进入主
            # Agent 的 open_questions 和诊断提示词，故改用真正参与判定的信号。
            sufficient = bool(sufficiency.get("sufficient"))
            reason = (
                f"路线有效性 {float(validity.get('score') or 0.0):.2f}，"
                f"证据充分性判定{'通过' if sufficient else '未通过'}"
                f"（证据质量率 {float(sufficiency.get('evidence_quality_rate') or 0.0):.2f}）；"
                f"当前 {core_count} 篇核心证据，目标 {target} 篇，缺口 {deficit} 篇，"
                f"状态为 {status or action or diagnosis}。"
            )
            resolved = False
        else:
            continue

        gaps.append(RouteEvidenceGap(
            route_id=route_id,
            route_name=str(route.get("name") or decision.get("route_name") or ""),
            gap_type=gap_type,
            reason=reason,
            metrics=scores,
            suggested_queries=(
                _scoped_route_candidates(route, anchors) if anchors
                else _regenerated_route_queries(route, historical, min_novelty)
            ),
            structurally_resolved=resolved,
            core_evidence_count=core_count,
            target_core_evidence=target,
            core_evidence_deficit=deficit,
            diversity_deficit=diversity.get(route_id),
        ))
    return gaps


def _merge_llm_diagnosis(
    gaps: list[RouteEvidenceGap],
    data: dict[str, Any],
) -> tuple[list[RouteEvidenceGap], bool, list[str]]:
    by_route = {gap.route_id: gap for gap in gaps}
    allowed = {item.value for item in RouteGapType}
    for item in data.get("route_diagnoses") or []:
        if not isinstance(item, dict):
            continue
        route_id = str(item.get("route_id") or "")
        gap = by_route.get(route_id)
        if gap is None:
            continue
        proposed_type = str(item.get("gap_type") or "")
        # LLM 可以在两个检索型缺口之间细化，但不能把确定性的结构问题改写成检索问题。
        if (
            proposed_type in allowed
            and gap.gap_type in {
                RouteGapType.SEARCH_COVERAGE_GAP,
                RouteGapType.SEARCH_PRECISION_GAP,
            }
            and proposed_type in {
                RouteGapType.SEARCH_COVERAGE_GAP.value,
                RouteGapType.SEARCH_PRECISION_GAP.value,
            }
        ):
            gap.gap_type = RouteGapType(proposed_type)
        reason = str(item.get("reason") or "").strip()
        if reason:
            gap.reason = reason
        for field in ("suggested_queries", "missing_constraints", "exclusion_candidates"):
            values = [
                str(value).strip()
                for value in item.get(field) or []
                if str(value).strip()
            ]
            if values:
                setattr(gap, field, list(dict.fromkeys(values)))
    return (
        gaps,
        bool(data.get("scope_revision_recommended")),
        [str(item).strip() for item in data.get("notes") or [] if str(item).strip()],
    )


def diagnose_evidence_gaps(
    state: Mapping[str, Any],
    llm=None,
) -> EvidenceGapReport:
    """用确定性指标建立事实底座，再让 LLM 补充术语和语义原因。"""
    validation = state.get("route_validation_report") or {}
    coverage = validation.get("coverage") or {}
    coverage_score = float(coverage.get("evidence_understood_rate") or 0.0)
    from app.core.config import get_settings

    settings = get_settings()
    min_novelty = float(settings.evidence_recovery_min_query_novelty)
    if not 0 <= min_novelty <= 1:
        raise ValueError("evidence_recovery_min_query_novelty must be in [0, 1]")
    gaps = _deterministic_route_gaps(state, min_novelty=min_novelty)
    deterministic_queries = {gap.route_id: gap.suggested_queries for gap in gaps}
    source_health = _source_health(state)
    diagnosis_source = "deterministic"
    llm_scope_recommended = False
    notes: list[str] = []

    if llm is not None and gaps:
        try:
            from app.prompt.evidence_recovery import EVIDENCE_GAP_DIAGNOSIS_PROMPT

            request = {
                "user_query": state.get("user_query"),
                "canonical_topic": state.get("canonical_topic") or state.get("topic"),
                "selected_scope": state.get("selected_scope") or {},
                "semantic_frame": state.get("research_semantic_frame") or {},
                "start_year": state.get("start_year"),
                "end_year": state.get("end_year"),
            }
            prompt = EVIDENCE_GAP_DIAGNOSIS_PROMPT.format(
                request_json=json.dumps(request, ensure_ascii=False),
                validation_json=json.dumps({
                    "decisions": state.get("route_decisions") or [],
                    "coverage": coverage,
                    "gaps": [item.model_dump(mode="json") for item in gaps],
                    # 明确告知每条路线要补多少篇，让建议查询有规模指引；
                    # 目标本身由代码派生，LLM 不得改写。
                    "route_evidence_targets": [
                        {
                            "route_id": item.route_id,
                            "route_name": item.route_name,
                            "core_evidence_count": item.core_evidence_count,
                            "target_core_evidence": item.target_core_evidence,
                            "core_evidence_deficit": item.core_evidence_deficit,
                        }
                        for item in gaps
                    ],
                }, ensure_ascii=False),
                searched_queries_json=json.dumps(
                    state.get("searched_keywords") or [], ensure_ascii=False
                ),
            )
            response = llm.complete(
                prompt,
                response_format="json",
                temperature=0.0,
                operation="diagnose_evidence_gaps",
            )
            data = parse_json_object(response if isinstance(response, str) else str(response))
            if data:
                gaps, llm_scope_recommended, notes = _merge_llm_diagnosis(gaps, data)
                if "candidate_routes" in state:
                    for gap in gaps:
                        gap.suggested_queries = list(dict.fromkeys([
                            *deterministic_queries[gap.route_id], *gap.suggested_queries,
                        ]))
                diagnosis_source = "hybrid"
        except Exception as exc:  # 诊断可降级，检索证据不受影响
            if is_control_exception(exc):
                raise
            logger.warning("LLM evidence gap diagnosis failed; using metrics: %s", exc)
            notes.append(f"LLM diagnosis unavailable: {type(exc).__name__}")

    unresolved = [gap for gap in gaps if not gap.structurally_resolved]
    search_gaps = [
        gap for gap in unresolved
        if gap.gap_type in {
            RouteGapType.SEARCH_COVERAGE_GAP,
            RouteGapType.SEARCH_PRECISION_GAP,
        }
    ]
    from app.agent.candidate_routes import route_definitions

    route_count = len(route_definitions(state))
    systemic_gap = bool(
        route_count
        and len(search_gaps) / route_count
        >= settings.evidence_recovery_scope_gap_ratio
    )
    scope_revision_recommended = bool(
        source_health != "unavailable"
        and systemic_gap
        and llm_scope_recommended
    )
    if scope_revision_recommended:
        for gap in search_gaps:
            gap.gap_type = RouteGapType.SCOPE_GAP

    return EvidenceGapReport(
        evidence_snapshot_version=int(state.get("evidence_snapshot_version") or 0),
        evidence_snapshot_fingerprint=str(
            state.get("evidence_snapshot_fingerprint") or ""
        ),
        needs_recovery=bool(search_gaps),
        gaps=gaps,
        affected_route_ids=list(dict.fromkeys(gap.route_id for gap in search_gaps)),
        coverage_score=max(0.0, min(1.0, coverage_score)),
        source_health=source_health,
        diagnosis_source=diagnosis_source,
        scope_revision_recommended=scope_revision_recommended,
        notes=notes,
    )


def decide_recovery(
    state: Mapping[str, Any],
    report: EvidenceGapReport,
    *,
    max_rounds: int,
    max_route_attempts: int,
    min_query_novelty: float,
    max_scope_revisions: int,
    max_queries: int,
) -> RecoveryDecision:
    """根据报告和预算做确定性决策；LLM 无权增加循环预算。"""
    if report.diagnosis_source == "failed":
        return RecoveryDecision(
            action=RecoveryAction.DEGRADE,
            status=RecoveryStatus.DEGRADED,
            reason="证据缺口诊断失败，证据覆盖情况待核实。",
        )
    if not report.needs_recovery:
        return RecoveryDecision(
            action=RecoveryAction.CONTINUE,
            status=RecoveryStatus.NOT_REQUIRED,
            reason="当前路线缺口已由结构修订解决，或证据覆盖满足进入 Claim Planning 的条件。",
        )
    if report.source_health == "unavailable":
        return RecoveryDecision(
            action=RecoveryAction.DEGRADE,
            status=RecoveryStatus.DEGRADED,
            reason="当前数据源不可用，继续改写查询不能证明证据不存在。",
            affected_route_ids=report.affected_route_ids,
        )

    stop_reason = route_recovery_stop_reason(state) if "candidate_routes" in state else ""
    if stop_reason:
        return RecoveryDecision(
            action=RecoveryAction.DEGRADE,
            status=RecoveryStatus.EXHAUSTED,
            reason=stop_reason,
            affected_route_ids=report.affected_route_ids,
        )

    round_count = int(state.get("recovery_round") or 0)
    if round_count >= max_rounds:
        return RecoveryDecision(
            action=RecoveryAction.DEGRADE,
            status=RecoveryStatus.EXHAUSTED,
            reason=f"已达到证据恢复检索上限 {max_rounds} 轮。",
            affected_route_ids=report.affected_route_ids,
        )

    if (
        report.scope_revision_recommended
        and "candidate_routes" not in state
        and int(state.get("scope_revision_count") or 0) < max_scope_revisions
    ):
        return RecoveryDecision(
            action=RecoveryAction.SCOPE_REVISION,
            status=RecoveryStatus.RECOVERABLE,
            reason="多数候选路线同时缺少覆盖，先在用户边界内修订概念框架。",
            affected_route_ids=report.affected_route_ids,
        )

    route_attempts = state.get("route_recovery_attempts") or {}
    progress = state.get("route_recovery_progress") or {}
    eligible_routes = [
        route_id for route_id in report.affected_route_ids
        if int(route_attempts.get(route_id) or 0) < max_route_attempts
        and not (progress.get(route_id) or {}).get("no_progress")
    ]
    if not eligible_routes:
        return RecoveryDecision(
            action=RecoveryAction.DEGRADE,
            status=RecoveryStatus.EXHAUSTED,
            reason="受影响路线已达到补搜次数上限或上一轮未获得足够的新证据。",
            affected_route_ids=report.affected_route_ids,
        )

    historical = list(state.get("searched_keywords") or [])
    # WHY: 按缺口大小轮询分配查询名额，保证每条 eligible 路线在预算内至少拿到
    # 一条查询。此前所有路线的建议查询混在一起取前 N 条，缺口大的路线可能
    # 一条都分不到。
    per_route_candidates: dict[str, list[tuple[str, float]]] = {}
    anchors = _route_query_anchors(state)
    historical_tokens = [_query_tokens(query) for query in historical]
    previous_query_keys = set(map(frozenset, historical_tokens))
    route_targets: dict[str, int] = {}
    missing_constraints: list[str] = []
    exclusion_candidates: list[str] = []
    gap_counts: Counter[RouteGapType] = Counter()
    for gap in report.gaps:
        if gap.route_id not in eligible_routes:
            continue
        gap_counts[gap.gap_type] += 1
        missing_constraints.extend(gap.missing_constraints)
        exclusion_candidates.extend(gap.exclusion_candidates)
        route_targets[gap.route_id] = int(gap.target_core_evidence or 0)
        if anchors:
            # WHY: 共享主题词不掩盖路线增量，已执行的整条查询仍然去重。
            scored = []
            for suggestion in gap.suggested_queries:
                scoped = _scoped_query(suggestion, anchors)
                if not scoped:
                    continue
                query, prefix, route_terms = scoped
                if frozenset(_query_tokens(query)) in previous_query_keys:
                    continue
                novelty = _token_novelty(route_terms, (old - prefix for old in historical_tokens))
                if novelty >= min_query_novelty:
                    scored.append((query, novelty))
            # Reserve unused alternatives for re-evaluation after the next batch.
            per_route_candidates[gap.route_id] = scored[:1]
        else:
            scored = [
                (query, query_novelty(query, historical))
                for query in gap.suggested_queries
            ]
            per_route_candidates[gap.route_id] = sorted(
                [item for item in scored if item[1] >= min_query_novelty],
                key=lambda item: -item[1],
            )

    ordered_routes = sorted(
        per_route_candidates,
        key=lambda route_id: -next(
            (
                gap.core_evidence_deficit
                for gap in report.gaps
                if gap.route_id == route_id
            ),
            0,
        ),
    )
    budget = max(1, max_queries)
    allocation: dict[str, list[str]] = {route_id: [] for route_id in ordered_routes}
    novelty_by_query: dict[str, float] = {}
    selected_queries: list[str] = []
    cursor = 0
    while len(selected_queries) < budget and ordered_routes:
        progressed = False
        for route_id in ordered_routes:
            if len(selected_queries) >= budget:
                break
            candidates = per_route_candidates.get(route_id) or []
            if cursor >= len(candidates):
                continue
            query, novelty = candidates[cursor]
            if query in novelty_by_query:
                progressed = True
                continue
            novelty_by_query[query] = novelty
            allocation[route_id].append(query)
            selected_queries.append(query)
            progressed = True
        if not progressed:
            break
        cursor += 1

    # WHY: 名额用尽后内层循环可能尚未遍历后面的路线；共享查询只派发
    # 一次，但所有提出该查询的缺口路线都应保留审计归属。
    for route_id, candidates in per_route_candidates.items():
        for query, _ in candidates:
            if query in novelty_by_query and query not in allocation[route_id]:
                allocation[route_id].append(query)

    if not selected_queries:
        return RecoveryDecision(
            action=RecoveryAction.DEGRADE,
            status=RecoveryStatus.EXHAUSTED,
            reason="没有生成达到新颖度要求的增量查询，继续搜索预计只会重复召回。",
            affected_route_ids=eligible_routes,
            route_targets=route_targets,
        )

    precision_dominant = (
        gap_counts[RouteGapType.SEARCH_PRECISION_GAP]
        > gap_counts[RouteGapType.SEARCH_COVERAGE_GAP]
    )
    action = (
        RecoveryAction.QUERY_FILTER_REVISION
        if precision_dominant else RecoveryAction.TARGETED_SEARCH
    )
    return RecoveryDecision(
        action=action,
        status=RecoveryStatus.RECOVERABLE,
        reason=(
            "当前召回噪声主导，使用缺失约束收窄受影响分支。"
            if precision_dominant
            else "当前路线方向可保留，使用新术语执行定向补搜。"
        ),
        affected_route_ids=[route_id for route_id, queries in allocation.items() if queries],
        queries=selected_queries,
        missing_constraints=list(dict.fromkeys(missing_constraints)),
        # 仅保留为审计建议；执行层不会把它直接写入全局硬排除词。
        exclusion_candidates=list(dict.fromkeys(exclusion_candidates)),
        query_novelty=sum(novelty_by_query[q] for q in selected_queries) / len(selected_queries),
        route_targets={route_id: route_targets[route_id] for route_id, queries in allocation.items() if queries},
        route_query_allocation={
            route_id: queries
            for route_id, queries in allocation.items()
            if queries
        },
    )


def revise_scope_framework(
    state: Mapping[str, Any],
    report: EvidenceGapReport,
    llm,
) -> dict[str, Any]:
    """在用户显式边界内修订候选框架；失败时返回空字典。"""
    if llm is None:
        return {}
    try:
        from app.agent.provisional_routes import _MIN_ROUTES, _validate_and_normalize_routes
        from app.prompt.evidence_recovery import SCOPE_REVISION_PROMPT

        request = {
            "user_query": state.get("user_query"),
            "canonical_topic": state.get("canonical_topic") or state.get("topic"),
            "selected_scope": state.get("selected_scope") or {},
            "semantic_frame": state.get("research_semantic_frame") or {},
            "start_year": state.get("start_year"),
            "end_year": state.get("end_year"),
        }
        prompt = SCOPE_REVISION_PROMPT.format(
            request_json=json.dumps(request, ensure_ascii=False),
            framework_json=json.dumps(
                state.get("provisional_framework") or {}, ensure_ascii=False
            ),
            gap_report_json=report.model_dump_json(),
        )
        response = llm.complete(
            prompt,
            response_format="json",
            temperature=0.0,
            operation="revise_evidence_scope",
        )
        data = parse_json_object(response if isinstance(response, str) else str(response))
        routes = _validate_and_normalize_routes(data.get("provisional_routes") or [])
        if len(routes) < _MIN_ROUTES:
            return {}
        previous = state.get("provisional_framework") or {}
        return {
            "research_scope": data.get("research_scope") or previous.get("research_scope") or {},
            "background_outline": previous.get("background_outline") or {},
            "provisional_routes": routes,
        }
    except Exception as exc:
        if is_control_exception(exc):
            raise
        logger.warning("Scope framework revision failed: %s", exc)
        return {}


def count_new_relevant_evidence(
    validation_report: dict[str, Any],
    new_paper_ids: list[str],
    route_id: str | None = None,
) -> int:
    """统计新增证据中真正被路线接纳的篇数。

    传入 ``route_id`` 时只统计落到该路线的新证据；否则统计任意路线归属。
    WHY: 全局计数会把"补的都落在已达标路线"误判为有进展，让缺证路线永远
    等不到针对自己的下一轮补搜。
    """
    assignments = validation_report.get("assignment_map") or {}
    routes = {
        str(route.get("route_id") or ""): {
            str(paper_id)
            for paper_id in [
                *(route.get("core_paper_ids") or []),
                *(route.get("supporting_paper_ids") or []),
            ]
        }
        for route in validation_report.get("validated_routes") or []
        if route.get("route_id")
    }
    members = routes.get(str(route_id or ""), set())
    return sum(
        1
        for paper_id in set(new_paper_ids)
        if (assignments.get(paper_id) or {}).get("type") in {"single_route", "cross_route"}
        and (route_id is None or paper_id in members)
    )
