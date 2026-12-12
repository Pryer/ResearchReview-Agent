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
