"""主控动作的单一契约：工具 schema、角色与前置条件来自同一注册表。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.schemas.agent_task_schema import AgentRole


@dataclass(frozen=True)
class ActionSpec:
    name: str
    description: str
    role: AgentRole | None
    required_fields: tuple[str, ...] = ()
    output_fields: tuple[str, ...] = ()
    parameters: dict[str, Any] = field(default_factory=lambda: {
        "type": "object", "properties": {}, "additionalProperties": False,
    })
    tool_dependencies: tuple[str, ...] = ()


_ACTION_SPECS = (
    ActionSpec("search_and_rank", "按当前范围检索、筛选和排序论文", AgentRole.SEARCH,
               output_fields=("candidate_papers", "ranked_papers", "source_diagnostics"),
               tool_dependencies=('artifact_read', 'artifact_write', 'paper_search', 'llm_completion', 'embedding_request', 'rerank_request')),
    ActionSpec("targeted_search", "针对已确认的证据缺口执行一次有界补检索", AgentRole.SEARCH,
               required_fields=("evidence_gap_report",), output_fields=("candidate_papers", "ranked_papers"),
               parameters={"type":"object", "properties":{
                   "purpose":{"type":"string","maxLength":600},
                   "gap_ids":{"type":"array","items":{"type":"string"},"maxItems":12},
                   "queries":{"type":"array","items":{"type":"string","minLength":2,"maxLength":300},"maxItems":6}},
                   "additionalProperties":False},
               tool_dependencies=('artifact_read', 'artifact_write', 'paper_search', 'llm_completion', 'embedding_request', 'rerank_request')),
    ActionSpec("fetch_metadata", "补全并核验已排序论文的元数据", AgentRole.SEARCH,
               required_fields=("ranked_papers",), output_fields=("paper_details", "source_diagnostics"),
               # WHY: arXiv详情沿用按ID反查的search_arxiv；精确论文资源Scope另由资源层收窄。
               tool_dependencies=('artifact_read', 'artifact_write', 'metadata_read', 'paper_search', 'pdf_download', 'pdf_parse', 'llm_completion', 'embedding_request', 'rerank_request', 'vector_read', 'vector_write')),
    ActionSpec("extract_paper_cards", "从已核验资料提取带溯源的证据卡", AgentRole.ANALYSIS,
               required_fields=("paper_details",), output_fields=("paper_cards",),
               tool_dependencies=('artifact_read', 'artifact_write', 'llm_completion', 'embedding_request', 'rerank_request', 'vector_read', 'vector_write')),
    ActionSpec("validate_routes", "用证据验证候选研究路线", AgentRole.ANALYSIS,
               required_fields=("paper_cards",), output_fields=("validated_routes", "route_decisions"),
               tool_dependencies=('artifact_read', 'artifact_write', 'llm_completion',)),
    ActionSpec("cluster_papers", "从论文卡片归纳研究方向并形成候选路线", AgentRole.ANALYSIS,
               required_fields=("paper_cards",), output_fields=("clusters", "dynamic_taxonomy", "candidate_routes"),
               tool_dependencies=('artifact_read', 'artifact_write', 'llm_completion',)),
    ActionSpec("plan_claims", "为研究路线建立主张与证据授权", AgentRole.ANALYSIS,
               required_fields=("paper_cards",), output_fields=("claim_plans", "evidence_gap_report"),
               tool_dependencies=('artifact_read', 'artifact_write', 'llm_completion',)),
    ActionSpec("diagnose_evidence_gaps", "分析证据缺口并返回受约束的恢复建议，不执行检索", AgentRole.ANALYSIS,
               required_fields=("paper_cards",), output_fields=("evidence_gap_report", "recovery_decision"),
               tool_dependencies=('artifact_read', 'artifact_write', 'llm_completion',)),
    ActionSpec("revise_scope", "在用户显式边界内修订研究路线框架", AgentRole.ANALYSIS,
               required_fields=("paper_cards", "evidence_gap_report", "provisional_framework"),
               output_fields=("provisional_framework", "scope_revision_count"), tool_dependencies=('artifact_read', 'artifact_write', 'llm_completion',)),
    ActionSpec("generate_deliverables", "按计划和获准证据生成交付物", AgentRole.WRITING,
               required_fields=("paper_cards", "claim_plans"), output_fields=("review", "writing_plans"),
               tool_dependencies=('artifact_read', 'artifact_write', 'candidate_read', 'candidate_write', 'section_cache_read', 'section_cache_write', 'llm_completion')),
    ActionSpec(
        "rewrite_sections", "仅重写指定且已有证据授权的章节", AgentRole.WRITING,
        required_fields=("review", "writing_plans"), output_fields=("review",),
        parameters={
            "type": "object",
            "properties": {"section_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["section_ids"],
            "additionalProperties": False,
        },
        tool_dependencies=('artifact_read', 'artifact_write', 'candidate_read', 'candidate_write', 'section_cache_read', 'section_cache_write', 'llm_completion'),
    ),
    ActionSpec("validate_result", "独立核验主张、引用和交付要求，返回版本绑定报告", AgentRole.CHECK,
               required_fields=("review",), output_fields=("quality_gate", "claim_verification", "check_report"),
               tool_dependencies=('artifact_read', 'artifact_write', 'candidate_read', 'llm_completion')),
    ActionSpec("recall_context", "按证据或来源回查归档观察，或用当前 Check 报告引用分页查看阻断主张；回查不授予证据权限", None,
               parameters={"type": "object", "properties": {
                   "evidence_id": {"type": "string", "minLength": 1, "maxLength": 256},
                   "limit": {"type": "integer", "minimum": 1, "maximum": 8},
                   "offset": {"type": "integer", "minimum": 0, "description": "仅当前 Check 报告可分页，使用上一页的 next_offset"},
               }, "required": ["evidence_id"], "additionalProperties": False}),
    ActionSpec("search_research_memory", "按当前任务查询本会话研究摘要和失败经验；结果不是当前证据授权", None,
               parameters={"type": "object", "properties": {
                   "query": {"type": "string", "minLength": 1, "maxLength": 600},
                   "kind": {"type": "string", "enum": ["all", "finding", "decision", "question", "failure"]},
                   "limit": {"type": "integer", "minimum": 1, "maximum": 3},
               }, "required": ["query"], "additionalProperties": False}),
    ActionSpec(
        "request_clarification", "信息不足时向用户请求一个必要澄清", None,
        parameters={
            "type": "object",
            "properties": {"question": {"type": "string", "minLength": 1}},
            "required": ["question"], "additionalProperties": False,
        },
    ),
    ActionSpec("publish_draft", "发布当前可用草稿并继续优化；Controller执行来源预检和版本校验", None),
    ActionSpec("request_finish", "申请交付当前结果；最终门禁由代码裁决", None),
    ActionSpec(
        "report_blocked", "在无法安全继续时报告明确阻断原因", None,
        parameters={
            "type": "object",
            "properties": {"reason": {"type": "string", "minLength": 1}},
            "required": ["reason"], "additionalProperties": False,
        },
    ),
)

ACTION_REGISTRY = {item.name: item for item in _ACTION_SPECS}


def action_spec(name: str) -> ActionSpec:
    try:
        return ACTION_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown agent action: {name}") from exc


def allowed_actions(
    state: dict[str, Any], registered_handlers: set[str] | None = None
) -> list[str]:
    handlers = registered_handlers or set(ACTION_REGISTRY)
    mode = str(state.get("agent_operation_mode") or "initial")
    mandatory = state.get("agent_mandatory_actions") or []
    refreshing_existing = (mode == "regeneration" and bool(mandatory)
                           and mandatory[0].get("action") == "fetch_metadata")
    # WHY: 新候选须由独立Check判定；诊断/重规划不能带着旧报告绕过当前版本复验。
    if state.get("intent") != "search_papers" and state.get("pending_result_validation"):
        from app.agent.delivery import published_delivery
        return [name for name in ("validate_result", "publish_draft", "request_finish", "report_blocked")
                if name == "report_blocked" or (name == "publish_draft" and _draft_publishable(state))
                or (name == "request_finish" and bool(published_delivery(state)))
                or (name == "validate_result" and name in handlers)]
    if mode == "verification_only":
        return [
            name for name in ("validate_result", "recall_context", "search_research_memory", "request_finish", "report_blocked")
            if name in ACTION_REGISTRY and (ACTION_REGISTRY[name].role is None or name in handlers)
        ]
    allowed: list[str] = []
    metadata_checked = mode == "initial" and state.get("metadata_recovery") and not (
        state.get("paper_cards") or state.get("review")
    )
    for spec in _ACTION_SPECS:
        # WHY: 备料阶段已核验过首批详情，继续检索需走有预算的增量补搜。
        if spec.name == "search_and_rank" and metadata_checked:
            continue
        if spec.name == "cluster_papers" and "candidate_routes" in state:
            continue
        if spec.name == "publish_draft" and not _draft_publishable(state):
            continue
        if state.get("finalization_phase") == "finalizing" and spec.name in {"search_and_rank", "targeted_search", "fetch_metadata", "extract_paper_cards", "validate_routes", "cluster_papers", "revise_scope"}:
            continue
        if state.get("intent") == "search_papers" and spec.role is not None and spec.name != "search_and_rank":
            continue
        if spec.role is not None and spec.name not in handlers:
            continue
        if spec.name in {"rewrite_sections", "generate_deliverables"}:
            from app.agent.recovery.generation_recovery import rewrite_attempt_exhausted

            if state.get("pending_result_validation") or state.get("pending_evidence_recovery") or rewrite_attempt_exhausted(state):
                continue
        if spec.name == "search_and_rank" and state.get("active_quality_recovery"):
            if (state.get("retrieval_profile") or {}).get("mode") == "hybrid":
                pending = any(p.get("_pending_semantic_check") for p in state.get("ranked_papers") or [])
                if not pending and not has_unsearched_queries(state):
                    continue
        if spec.name == "targeted_search":
            from app.agent.recovery.evidence_recovery import targeted_search_kind
            if not targeted_search_kind(state):
                continue
        elif spec.name == "revise_scope":
            from app.agent.recovery.evidence_recovery import route_recovery_stop_reason
            if (route_recovery_stop_reason(state) or state.get("scope_revision_failed")
                    or (state.get("recovery_decision") or {}).get("action") != "SCOPE_REVISION"):
                continue
            from app.core.config import get_settings
            if int(state.get("scope_revision_count") or 0) >= get_settings().evidence_recovery_max_scope_revisions:
                continue
            if any(not state.get(field) for field in spec.required_fields):
                continue
        elif spec.name == "fetch_metadata" and (state.get("retrieval_profile") or {}).get("mode") == "hybrid":
            if not admitted_ranked_papers(state) and not refreshing_existing:
                continue
        elif any(not state.get(field) for field in spec.required_fields):
            continue
        if mode == "regeneration" and spec.name in {"search_and_rank", "fetch_metadata", "targeted_search"} and not (refreshing_existing and spec.name == "fetch_metadata"):
            continue
        allowed.append(spec.name)
    # 控制动作始终可用；研究动作仍须由真实 handler 注册。
    return allowed


def has_unsearched_queries(state: dict[str, Any]) -> bool:
    """当前检索窗口是否还有尚未请求的查询。"""
    if state.get("incremental_search_window"):
        return True
    queried = {str(item).strip().casefold() for item in state.get("searched_keywords") or []}
    keywords = [str(item.get("keyword") or item.get("query") or "")
                if isinstance(item, dict) else str(item)
                for item in state.get("keywords") or [state.get("topic") or ""]]
    return any(item.strip() and item.strip().casefold() not in queried for item in keywords)


def admitted_ranked_papers(state: dict[str, Any]) -> list[dict[str, Any]]:
    """当前用户语义范围内，详情动作真正可以消费的混合检索结果。"""
    if (state.get("retrieval_profile") or {}).get("mode") != "hybrid":
        return list(state.get("ranked_papers") or [])
    from app.services.retrieval_ranking_service import (
        admission_scope_fingerprint, is_semantically_admitted,
    )

    scope = admission_scope_fingerprint(state)
    return [paper for paper in state.get("ranked_papers") or []
            if is_semantically_admitted(paper, scope_fingerprint=scope)]


def recovery_handoff_action(state: dict[str, Any]) -> str:
    """质量恢复后优先把已确认的候选推进到当前证据与授权。"""
    from app.agent.delivery import draft_first, draft_preflight, published_delivery
    # WHY: 发布属于Main；活动v2委派内不能让publish_draft抢占Check等已授权的专业动作。
    if (not state.get("active_subagent") and not state.get('active_delegation_id')
            and draft_first(state) and not published_delivery(state)
            and draft_preflight(state)["ready"]):
        return "publish_draft"
    if state.get("intent") != "search_papers" and state.get("pending_result_validation"):
        return ""
    if state.get("finalization_phase") != "finalizing":
        from app.agent.recovery.metadata_recovery import metadata_search_needed

        if (state.get("agent_operation_mode") == "initial"
                and (state.get("metadata_recovery") or {}).get("status") == "awaiting_metadata"):
            return "fetch_metadata"
        if metadata_search_needed(state):
            return "targeted_search"
    if ((state.get("pending_evidence_recovery") or {}).get("kind") == "prewriting"
            and state.get("finalization_phase") == "finalizing"):
        return ""
    # WHY: 普通 rules 任务也会在详情刷新时失效旧卡；先交回分析角色重建，
    # 不要求已经进入写作失败恢复，也不让检索角色越权提取。
    if (state.get("intent") != "search_papers" and state.get("paper_details") and state.get("pending_card_rebuild_ids")
            and not (state.get("pending_evidence_recovery") or {}).get("cards_extracted")):
        return "extract_paper_cards"
    if state.get("pending_evidence_recovery") and state.get("intent") != "search_papers":
        from app.agent.nodes.base import _paper_identity_key
        ranked = admitted_ranked_papers(state)
        details = {_paper_identity_key(p) for p in state.get("paper_details") or []}
        pending = state["pending_evidence_recovery"]
        if not pending.get("metadata_checked") and (
            pending.get("refresh_paper_ids") or any(_paper_identity_key(p) not in details for p in ranked)
        ):
            return "fetch_metadata"
        card_ids = {card["paper_id"] for card in state.get("paper_cards") or [] if card.get("paper_id")}
        cards = {_paper_identity_key(p) for p in state.get("paper_cards") or []}
        if not pending.get("cards_extracted") and (
            pending.get("refresh_paper_ids") or any(
                paper.get("paper_id") not in card_ids and _paper_identity_key(paper) not in cards
                for paper in state.get("paper_details") or []
            )
        ):
            return "extract_paper_cards"
        if pending.get("kind") in {"quality", "prewriting"}:
            if state.get("candidate_routes") and state.get("route_validation_report") is None:
                return "validate_routes"
            return "plan_claims" if state.get("paper_cards") else ""
        return "validate_routes" if state.get("paper_cards") else ""
    if (state.get("finalization_phase") != "finalizing" and state.get("paper_cards")
            and state.get("intent") != "search_papers"):
        from app.agent.candidate_routes import uses_candidate_routes

        if uses_candidate_routes(state):
            if "candidate_routes" not in state:
                return "cluster_papers"
            if state["candidate_routes"]:
                report = state.get("route_validation_report")
                if report is None:
                    return "validate_routes"
                if state.get("agent_operation_mode") == "initial" and not state.get("active_quality_recovery"):
                    if report.get("decisions") and not state.get("recovery_decision"):
                        return "diagnose_evidence_gaps"
                    from app.agent.recovery.evidence_recovery import targeted_search_kind

                    if targeted_search_kind(state) == "route":
                        return "targeted_search"
    # 背景综述不强制构造路线；新证据和授权齐备后交回Main选择写作。
    if (state.get("active_quality_recovery") or {}).get("origin") == "main":
        if not state.get("claim_plans") and state.get("paper_cards"):
            return "plan_claims"
        return ""
    if not state.get("active_quality_recovery") or state.get("intent") == "search_papers":
        return ""
    if (state.get("retrieval_profile") or {}).get("mode") != "hybrid":
        return ""
    from app.agent.nodes.base import _paper_identity_key

    ranked = admitted_ranked_papers(state)
    detail_ids = {_paper_identity_key(p) for p in state.get("paper_details") or []}
    if any(_paper_identity_key(p) not in detail_ids for p in ranked):
        return "fetch_metadata"
    if not state.get("paper_details"):
        return ""
    cards = {_paper_identity_key(p): p for p in state.get("paper_cards") or []}
    if any(_paper_identity_key(p) not in cards or
           cards[_paper_identity_key(p)].get("relation_type") != p.get("_topic_relation") or
           set(cards[_paper_identity_key(p)].get("eligible_deliverables") or []) !=
           set(p.get("_eligible_deliverables") or [])
           for p in state.get("paper_details") or []):
        return "extract_paper_cards"
    if state.get("paper_cards") and not state.get("validated_routes"):
        from app.agent.delivery import draft_first
        return "plan_claims" if draft_first(state) and state.get("core_deliverables")==["research_background"] else "validate_routes"
    if state.get("paper_cards") and not state.get("claim_plans"):
        return "plan_claims"
    return ""


def tool_schemas(names: list[str]) -> list[dict[str, Any]]:
    return [{
        "type": "function",
        "function": {
            "name": ACTION_REGISTRY[name].name,
            "description": ACTION_REGISTRY[name].description,
            "parameters": ACTION_REGISTRY[name].parameters,
        },
    } for name in names if name in ACTION_REGISTRY]


def validate_arguments(name: str, arguments: dict[str, Any]) -> None:
    from app.core.config import get_settings
    schema = action_spec(name).parameters
    allowed = set((schema.get("properties") or {}).keys())
    unknown = set(arguments) - allowed
    if unknown or (not schema.get("additionalProperties", True) and unknown):
        raise ValueError(f"unexpected arguments for {name}: {sorted(unknown)}")
    missing = set(schema.get("required") or []) - set(arguments)
    if missing:
        raise ValueError(f"missing arguments for {name}: {sorted(missing)}")
    if name == "recall_context":
        if not isinstance(arguments["evidence_id"], str) or not arguments["evidence_id"].strip() or len(arguments["evidence_id"]) > 256:
            raise ValueError("evidence_id must contain 1 to 256 characters")
        if "limit" in arguments and (type(arguments["limit"]) is not int or not 1 <= arguments["limit"] <= get_settings().agent_context_recall_limit):
            raise ValueError("history limit exceeds configured recall allowance")
        if "offset" in arguments:
            from app.agent.recovery.quality_feedback import CHECK_REPORT_REF_PREFIX

            if (not arguments["evidence_id"].startswith(CHECK_REPORT_REF_PREFIX)
                    or type(arguments["offset"]) is not int or arguments["offset"] < 0):
                raise ValueError("offset must be a nonnegative integer for a Check report reference")
    if name == "search_research_memory":
        if not isinstance(arguments["query"], str) or not arguments["query"].strip() or len(arguments["query"]) > 600:
            raise ValueError("memory query must contain 1 to 600 characters")
        if arguments.get("kind", "all") not in {"all", "finding", "decision", "question", "failure"}:
            raise ValueError("unknown research memory kind")
        if "limit" in arguments and (type(arguments["limit"]) is not int or not 1 <= arguments["limit"] <= 3):
            raise ValueError("memory result limit must be between 1 and 3")
    if name == "targeted_search":
        for field,limit in (("gap_ids",12),("queries",6)):
            value=arguments.get(field,[])
            if not isinstance(value,list) or len(value)>limit or any(not isinstance(x,str) or not x.strip() or len(x)>300 for x in value):
                raise ValueError("invalid targeted_search."+field)
        if "purpose" in arguments and (not isinstance(arguments["purpose"],str) or len(arguments["purpose"])>600):
            raise ValueError("invalid targeted_search.purpose")
    if name == "rewrite_sections" and (not isinstance(arguments.get("section_ids"), list) or not arguments["section_ids"] or not all(
        isinstance(item, str) and item.strip() for item in arguments["section_ids"]
    )):
        raise ValueError("rewrite_sections.section_ids must contain strings")
    for name in ("question", "reason"):
        if name in schema.get("required", []) and (not isinstance(arguments.get(name), str) or not arguments[name].strip()):
            raise ValueError(f"{name} must be a nonempty string")


def _draft_publishable(state):
    from app.agent.delivery import has_unpublished_draft
    return has_unpublished_draft(state)
