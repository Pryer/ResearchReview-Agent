"""Agent 全局状态定义。

``ResearchAgentState`` 是贯穿整个 Agent 工作流的状态字典，
由各节点读取和更新。使用 TypedDict 保持类型安全。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from app.schemas.paper_schema import SourceDiagnostic


class ResearchAgentState(TypedDict, total=False):
    """Agent 工作流状态。

    所有字段均为可选，按需填充。节点只读写关心的字段，
    避免不必要的耦合。
    """

    # ---------- 用户输入 ----------
    user_query: str
    current_time: Dict[str, Any]
    conversation_history: List[Dict[str, Any]]
    verification_only_recovery: bool
    _runtime_version: int
    session_id: str
    user_operation_sequence: int
    agent_orchestration_mode: str
    agent_operation_mode: str
    agent_mandatory_actions: List[Dict[str, Any]]
    # WHY: 委派与策略游标由运行时持有，不投影给专业Handler，也不计作研究产物。
    architecture_version: int
    active_delegation_id: str
    delegation_control: Dict[str, Any]
    task_main_control: Dict[str, Any]
    user_clarifications: List[str]
    clarification: Dict[str, Any]
    artifact_manifest: Dict[str, Any]
    autonomous_verified_fingerprint: str

    # ---------- 意图与槽位 ----------
    intent: str
    confidence: float
    # 会话预检的一次性结果；仅在来源查询与本轮规划查询一致时复用。
    preflight_intent_result: Dict[str, Any]
    # 意图识别的轮次角色：request / clarification_answer / working_query。
    intent_context_role: str
    topic: str
    canonical_topic: str
    keywords: List[str]
    core_keywords: List[str]
    expanded_keywords: List[str]
    # 检索批次（exact→broader→variant）来自关键词生成工具的 type 元数据
    keyword_batches: List[Dict[str, Any]]
    required_concepts: List[List[str]]
    topic_anchors: List[List[str]]
    excluded_title_terms: List[str]
    start_year: int
    end_year: int
    max_papers: int
    required_reference_count: int  # 用户要求最终综述至少使用的唯一参考文献数量
    retrieval_target: int
    retrieval_profile: Dict[str, Any]
    retrieval_screening_cache: Dict[str, Any]
    generation_limit: int
    # 证据池绝对目标（详情补全阶段的候选规模上限）。
    # WHY: 预留余量此前只加在"本轮增量"上，增量轮 required_to_fetch 变小
    # 就把池目标一起缩掉（实测 60 → 15）。绝对目标跨轮持久化，增量轮取
    # max(持久化目标, 按增量算的目标)，不因增量小而丢失预留。
    evidence_pool_target: int
    # 上一轮观测到的证据成品率：evidence_availability_rate（可用/卡片）、
    # citation_realization_rate（引用/可用）、end_to_end_rate（引用/卡片）。
    # WHY: 池目标必须按端到端成品率倒推；首轮无观测时退回配置默认余量。
    evidence_yield: Dict[str, Any]
    year_range_explicit: bool
    strict_year_range: bool
    max_papers_explicit: bool
    requested_sections: List[str]
    core_deliverables: List[str]
    user_paper_profile: Dict[str, Any]
    research_request: Dict[str, Any]
    research_plan: Dict[str, Any]
    research_semantic_frame: Dict[str, Any]
    research_query_rewrite: Dict[str, Any]
    # 语义帧解析时所用的工作查询；查询变化（如澄清后追加范围确认）即失效重解析。
    semantic_frame_source_query: str
    screening_protocol: Dict[str, Any]
    search_branches: List[Dict[str, Any]]
    topic_interpretations: List[Dict[str, Any]]
    selected_scope: Dict[str, Any]
    # 本轮范围编译快照；rank 与详情复核共享同一规范化语义。
    compiled_scope: Dict[str, Any]
    scope_search_queries: List[str]
    scope_query_roles: Dict[str, str]
    search_expanded: bool
    search_failed: bool
    retrieval_requirement_met: bool
    metadata_recovery: Dict[str, Any]
    prewriting_recovery: Dict[str, Any]
    search_result_quality: Dict[str, Any]
    language: str
    citation_style: str
    # 由主题语言倾向判断映射的中文分支配额；缺省时 rank 回落到全局配置。
    language_branch_zh_ratio: float
    language_branch_zh_ratio_reason: str
    # 双语覆盖最低要求在检索阶段建立，最终按实际有效引用重新验收。
    language_coverage_target: Dict[str, Any]
    language_coverage: Dict[str, Any]
    workflow: str
    planning_failed: bool
    searched_keywords: List[str]
    searched_query_windows: List[str]
    search_refinement_count: int
    search_drift_diagnostics: Dict[str, Any]
    retrieval_stop_reason: str
    focus_coverage: Dict[str, Any]
    incremental_retrieval: bool
    incremental_search_window: Dict[str, int]
    incremental_search_new_candidates: int
    incremental_new_paper_ids: List[str]
    incremental_required_new_evidence: int
    quality_recovery_attempts: int
    recovery_action_count: int
    quality_recovery_history: List[Dict[str, Any]]
    active_quality_recovery: Dict[str, Any]
    quality_recovery_decision: Dict[str, Any]
    recovery_candidate_rejections: List[Dict[str, Any]]
    allow_evidence_expansion: bool
    refresh_existing_evidence: bool
    best_effort_generation: bool
    best_effort_on_failure: bool
    quality_original_query: str
    quality_constraint_changes: list[dict[str, Any]]
    best_effort_policy_source: str
    automatic_best_effort_attempted: bool
    automatic_best_effort_generation: bool
    allow_unvalidated_taxonomy: bool
    forced_generation_issues: List[Dict[str, Any]]
    state_schema_version: str
    # 主 Agent 的五字段可重建视图及其外层版本元数据。它们不是权威状态，
    # 任一来源指纹变化都必须由 context_builder 重建。
    main_agent_context: Dict[str, Any]
    main_context_snapshot: Dict[str, Any]
    main_context_artifact_ref: str
    context_snapshot_version: int
    agent_task_results: List[Dict[str, Any]]
    main_agent_trajectory: Dict[str, Any]
    main_agent_decisions: List[Dict[str, Any]]
    subagent_sessions: Dict[str, Any]
    active_subagent: str
    agent_context_usage: Dict[str, Any]
    agent_context_last_usage: Dict[str, int]
    state_revision: int
    agent_execution_budget: Dict[str, Any]
    agent_execution_status: str
    allowed_agent_actions: List[str]
    research_memory_artifact_ref: str
    research_memory_context: Dict[str, Any]
    research_memory_status: Dict[str, Any]
    research_memory_pending_feedback: Dict[str, Any]
    research_memory_migrated: bool
    research_memory_legacy_loss_unknown: bool

    # ---------- 检索结果 ----------
    candidate_papers: List[Dict[str, Any]]
    ranked_papers: List[Dict[str, Any]]
    paper_details: List[Dict[str, Any]]
    source_diagnostics: List[SourceDiagnostic]  # 各数据源的检索诊断（区分空结果/失败）
    screening_report: Dict[str, Any]  # 硬过滤与 LLM 语义筛选的可解释统计
    last_search_new_results: int
    retrieval_eligible_count: int

    # ---------- PDF ----------
    pdf_paths: Dict[str, Optional[str]]
    parsed_papers: Dict[str, Dict[str, Any]]

    # ---------- PaperCard ----------
    pending_card_rebuild_ids: List[str]  # 元数据变更后待重建的当前论文，不授予引用权限
    paper_cards: List[Dict[str, Any]]
    clusters: List[Dict[str, Any]]
    dynamic_taxonomy: Dict[str, Any]
    taxonomy_validation: Dict[str, Any]
    taxonomy_remediation: Dict[str, Any]
    theme_synthesis: List[Dict[str, Any]]
    search_report: Dict[str, Any]
    deliverable_readiness: List[Dict[str, Any]]
    deliverable_downgrades: List[Dict[str, Any]]
    writing_plans: List[Dict[str, Any]]
    # 写作计划阶段的路线并入事件（被并路线 / 目标路线 / 迁移论文数 / 原因）。
    # WHY: 小节名额溢出与单篇路线此前被静默丢弃，证据消失且无处可查；
    # 生命周期与 writing_plans 相同，由 _merge_and_select_themes 写入。
    route_merge_diagnostics: List[Dict[str, Any]]
    # 当前正在写作的交付物分配快照；跨交付物列表用于最终汇总，单数版本供
    # renderer 读取章节级授权，恢复时必须与本轮写作一起失效/持久化。
    citation_allocation_plan: Dict[str, Any]
    citation_allocation_plans: List[Dict[str, Any]]
    deliverable_validation: List[Dict[str, Any]]
    writer_diagnostics: List[Dict[str, Any]]
    writer_section_diagnostics: List[Dict[str, Any]]
    final_review_integrity: Dict[str, Any]
    generation_readiness: Dict[str, Any]
    quality_gate: Dict[str, Any]
    quarantined_draft: str
    quarantined_generation_snapshot: Dict[str, Any]
    generation_blocked: bool
    citation_eligible_paper_ids: List[str]
    reference_coverage_stats: Dict[str, int]
    writing_version: int
    target_section_ids: List[str]
    target_claim_ids: List[str]
    section_checkpoints: Dict[str, Dict[str, Any]]
    section_candidate_checkpoints: Dict[str, Dict[str, Any]]
    unsupported_task_guard: Dict[str, Any]
    provisional_framework: Dict[str, Any]
    candidate_taxonomy: Dict[str, Any]
    candidate_routes: List[Dict[str, Any]]
    validated_routes: List[Dict[str, Any]]
    route_decisions: List[Dict[str, Any]]
    route_validation_report: Dict[str, Any]
    evidence_gap_report: Dict[str, Any]
    evidence_snapshot_version: int
    evidence_snapshot_fingerprint: str
    recovery_decision: Dict[str, Any]
    recovery_round: int
    route_recovery_attempts: Dict[str, int]
    # 每条路线的补检索进度：target / core_before / core_after / new_relevant / attempts
    route_recovery_progress: Dict[str, Dict[str, int]]
    # 恢复耗尽后仍未达目标篇数的路线；用于门禁 warning，不阻断交付
    route_evidence_deficits: List[Dict[str, Any]]
    scope_revision_count: int
    scope_revision_failed: bool
    recovery_history: List[Dict[str, Any]]
    evidence_recovery_status: str
    claim_plans: List[Dict[str, Any]]
    claim_evidence_gate: Dict[str, Any]
    claim_alignment: Dict[str, Any]
    claim_citation_consistency: Dict[str, Any]
    global_evidence_gate: Dict[str, Any]  # 综述级证据充分性门禁结果（只评估与推荐）

    # ---------- 综述 ----------
    body: str  # 纯学术正文，不包含质量门禁、证据范围或运行提示
    review: str
    related_work: str  # 相关工作章节
    related_work_data: Dict[str, Any]  # 相关工作结构化数据
    introduction: str  # 引言章节
    introduction_data: Dict[str, Any]  # 引言结构化数据
    references: List[str]
    reference_papers: List[Dict[str, Any]]
    citation_map: Dict[str, int]
    citation_registry: Dict[str, Any]
    citation_validation: Dict[str, Any]
    claim_verification: Dict[str, Any]
    claim_verification_cache: Dict[str, Dict[str, Any]]
    citation_source_text: str
    citation_rendered_text: str
    generation_quality: Dict[str, Any]
    evidence_quality_report: Dict[str, Any]
    unique_cited_paper_count: int
    unique_valid_cited_paper_count: int
    final_requirement_met: bool
    answer: str

    # ---------- 用户提供的本文工作信息（用于 Related Work 和 Introduction） ----------
    our_work: Dict[str, Any]  # research_problem, method_name, method_summary, innovations
    background: Dict[str, Any]  # task_definition, importance, application_scenarios
    existing_limitations: List[Dict[str, Any]]  # limitation, supporting_paper_ids
    verified_results: List[Dict[str, Any]]  # statement, source
    writer_candidates: List[Dict[str, Any]]
    selected_candidate_id: str
    writer_attempt_issues: List[Dict[str, Any]]
    writer_authorization_coverage: Dict[str, Any]
    target_length: int  # 目标字数

    # ---------- 执行记录 ----------
    errors: List[str | Dict[str, Any]]
    steps: List[Dict[str, Any]]
    # @requires 契约违例记录（节点执行前缺必需输入时由装饰器写入，随结果导出供审计）
    contract_violations: List[Dict[str, Any]]
    state_invariant_check: Dict[str, Any]
    recovery_statistics: Dict[str, Any]
    # WHY: 动作投影校验使用这些既有节点字段的真实类型，禁止新增字段静默退化为 Any。
    step_metrics: Dict[str, Any]
    query_roles: Dict[str, str]
    global_recall_queries: List[str]
    incremental_new_paper_keys: List[str]
    screening_report_low_pass_protection: Dict[str, Any]
    english_screening_recovery: Dict[str, Any]
    english_screening_recovery_attempted: bool
    cnki_anchor_query_used: str
    conservative_regeneration: bool
    force_section_rewrite: bool
    force_taxonomy_remediation: bool
    user_accepted_best_effort_generation: bool
    citation_gap_repair_attempted: bool
    citation_gap_repair_history: List[Dict[str, Any]]
    citation_gap_repair_count: int
    citation_shortfall_count: int
    _citation_gap_repair_snapshot: Dict[str, Any]
    _citation_gap_repair_previous_cited: int
    claim_repairs: Dict[str, Any]
    coverage: Dict[str, Any]
    result_status: str
    draft_available: bool
    draft_released: bool
    draft_disposition: str
    pending_evidence_recovery: Dict[str, Any]
    pending_generation_previous: Dict[str, Any]
    pending_result_validation: bool
    check_report: Dict[str, Any]
    check_protocol_version: int

    # Task configuration and public immutable delivery are Controller-owned.
    delivery_mode: str
    effective_config: dict[str, Any]
    delivery_status: str
    execution_status: str
    verification_status: str
    requirements_satisfied: bool | None
    stop_reason: str
    published_versions: list[dict[str, Any]]
    published_artifact_ref: str
    published_draft_version: int
    finalization_phase: str
    finalization_reason: str
    search_query_ledger: dict[str, Any]
    extraction_cache: dict[str, Any]

    delivery_metrics: dict[str, Any]

    publication_reviews: dict[str, Any]
