"""应用配置模块。

使用 pydantic-settings 从环境变量或 .env 文件读取配置，
提供全局单例 ``get_settings`` 供各模块引用。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Any, List, Literal

from pydantic import Field, field_validator

from app.core.chunk_tokenizer import DEFAULT_CHUNK_TOKENS, MAX_CHUNK_TOKENS, MIN_CHUNK_TOKENS


@dataclass(frozen=True)
class ReviewThresholdPolicy:
    """集中管理路线、主张和综合门禁阈值。"""

    version: str = "review-thresholds-v1"
    route_min_core_evidence: int = 3
    route_drop_ratio_guard: float = 0.60
    route_min_keep_rate: float = 0.40
    route_min_splittable_core: int = 6
    route_oversized_share_factor: float = 1.2
    route_max_sub_routes: int = 3
    # 路线级补检索目标口径。route_min_core_evidence 仍只作判定阈值；
    # 下面这组值决定"要补到几篇"，按交付物类型派生。
    route_recovery_target_min: int = 3
    route_recovery_target_max: int = 12
    route_recovery_status_share: float = 0.85
    route_recovery_competing_work_bonus: int = 2
    route_recovery_diversity_min_years: int = 2
    claim_established_min_evidence: int = 7
    claim_established_min_independent_teams: int = 3
    claim_support_similarity: float = 0.35
    claim_min_text_length: int = 15
    verify_supported_overlap: float = 0.18
    verify_partial_overlap: float = 0.07
    verify_synthesis_partial_overlap: float = 0.04
    verify_entailment_confidence: float = 0.60
    synthesis_abstract_dominance: float = 0.70
    synthesis_abstract_support_rate: float = 0.70
    synthesis_fulltext_support_rate: float = 0.80
    route_section_min_plain_chars: int = 80
    # 正文引用必须由匹配主张授权；低于该一致率视为阻断，达到但仍有错配则降级为警告。
    claim_citation_consistency_rate: float = 0.80

    def snapshot(self) -> dict[str, Any]:
        return asdict(self)


def get_review_threshold_policy() -> ReviewThresholdPolicy:
    settings = get_settings()
    return ReviewThresholdPolicy(
        route_min_core_evidence=settings.route_validator_min_core_evidence,
        route_drop_ratio_guard=settings.route_validator_drop_ratio_guard,
        route_min_keep_rate=settings.route_validator_min_keep_rate,
        route_min_splittable_core=settings.route_validator_min_splittable_core,
        route_oversized_share_factor=settings.route_validator_oversized_share_factor,
        route_max_sub_routes=settings.route_validator_max_sub_routes,
        route_recovery_target_min=settings.route_recovery_target_min,
        route_recovery_target_max=settings.route_recovery_target_max,
        route_recovery_status_share=settings.route_recovery_status_share,
        route_recovery_competing_work_bonus=settings.route_recovery_competing_work_bonus,
        route_recovery_diversity_min_years=settings.route_recovery_diversity_min_years,
        claim_established_min_evidence=settings.claim_established_min_evidence,
        claim_established_min_independent_teams=settings.claim_established_min_independent_teams,
        claim_support_similarity=settings.claim_support_similarity,
        claim_min_text_length=settings.claim_min_text_length,
        verify_supported_overlap=settings.verify_supported_overlap,
        verify_partial_overlap=settings.verify_partial_overlap,
        verify_synthesis_partial_overlap=settings.verify_synthesis_partial_overlap,
        verify_entailment_confidence=settings.verify_entailment_confidence,
        synthesis_abstract_dominance=settings.synthesis_abstract_dominance,
        synthesis_abstract_support_rate=settings.synthesis_abstract_support_rate,
        synthesis_fulltext_support_rate=settings.synthesis_fulltext_support_rate,
        route_section_min_plain_chars=settings.route_section_min_plain_chars,
        claim_citation_consistency_rate=settings.claim_citation_consistency_rate,
    )


# ============================================================
# 只读分组配置视图（阶段1：配置拆分的零风险预演，见 docs/ISSUES.md 第 4 条）
# ============================================================
# WHY: 这些 frozen dataclass + Settings 上的 @property 不是真正的嵌套配置对象——
# 底层仍然是同一批扁平字段（如 settings.cnki_enabled），环境变量名、.env 格式、
# 现有调用点（settings.cnki_enabled）完全不受影响。每个 @property 在被访问时
# 才读取当前字段值并重新构造视图，不做任何缓存，因此测试里常见的
# `monkeypatch.setattr(settings, "cnki_enabled", False)` 这类写法在视图里也会
# 立即生效。新代码可以选择用 `settings.cnki_view.enabled` 这种分组方式读取配置，
# 旧代码无需改动。"路线验证与主张/证据阈值"域已经有等价的现成实现
# （见上方 ReviewThresholdPolicy / get_review_threshold_policy），此处不重复。

@dataclass(frozen=True)
class AppConfigView:
    name: str
    debug: bool
    host: str
    port: int
    api_key: str
    cors_allowed_origins: List[str]
    frontend_api_base_url: str


@dataclass(frozen=True)
class SemanticScholarConfigView:
    api_key: str
    min_interval_seconds: float
    max_retries: int
    max_retry_wait_seconds: float
    cooldown_seconds: float
    max_cooldown_seconds: float


@dataclass(frozen=True)
class ArxivConfigView:
    cooldown_seconds: float
    max_cooldown_seconds: float


@dataclass(frozen=True)
class CrossrefConfigView:
    max_retries: int
    max_retry_wait_seconds: float
    cooldown_seconds: float
    max_cooldown_seconds: float
    mailto: str


@dataclass(frozen=True)
class OpenAlexConfigView:
    max_retries: int
    max_retry_wait_seconds: float
    cooldown_seconds: float
    max_cooldown_seconds: float


@dataclass(frozen=True)
class ExternalRetrievalApiConfigView:
    """arXiv / Semantic Scholar / Crossref / OpenAlex 四个检索源客户端的配置。"""
    semantic_scholar: SemanticScholarConfigView
    arxiv: ArxivConfigView
    crossref: CrossrefConfigView
    openalex: OpenAlexConfigView


# WHY: CNKI 域是配置拆分阶段2的真实迁移试点（见 docs/ISSUES.md 第 4 条）。
# CNKIConfigView 这个只读视图 dataclass 已被下方真正的嵌套 CNKISettings
# （定义在 pydantic_settings 导入之后）取代；两者字段名完全相同，不再需要
# 重复维护一份影子定义。


@dataclass(frozen=True)
class DatabaseConfigView:
    database_url: str
    execution_report_enabled: bool
    execution_report_dir: str
    pdf_save_dir: str
    parsed_save_dir: str
    review_save_dir: str
    pdf_layout_enabled: bool
    library_import_dir: str


@dataclass(frozen=True)
class TaskSchedulingConfigView:
    """检索数量/年份窗口、任务并发与论文重排相关配置。"""
    default_max_papers: int
    default_year_lookback: int
    search_year_extension: int
    max_year_lookback: int
    search_sources: List[str]
    agent_request_timeout: int
    frontend_request_timeout: int
    enable_pdf_pipeline: bool
    enable_llm_clustering: bool
    enable_claim_verification: bool
    claim_verification_max_context_chars: int
    enable_llm_citation_planning: bool
    max_search_keywords: int
    max_results_per_keyword: int
    rerank_cnki_quota: int
    rerank_candidate_min: int
    rerank_candidate_max: int
    rerank_batch_size: int
    paper_screening_abstract_chars: int
    paper_screening_batch_abstract_chars: int
    search_source_max_workers: int
    search_keyword_max_workers: int
    research_job_max_workers: int
    research_job_max_pending: int


@dataclass(frozen=True)
class RetrievalRankingConfigView:
    """混合检索（embedding + rerank）配置。"""
    ranking_mode: str
    provider: str
    dashscope_api_key: str
    embedding_model: str
    embedding_url: str
    embedding_dimension: int
    embedding_batch_size: int
    rerank_model: str
    rerank_url: str
    rerank_batch_size: int
    request_timeout: float
    max_retries: int
    model_request_limit: int
    query_max: int
    bm25_top_k: int
    dense_top_k: int
    rrf_k: int
    cross_encoder_initial_k: int
    cross_encoder_max_k: int
    cache_dir: str
    cache_version: str


@dataclass(frozen=True)
class LanguageBranchConfigView:
    enabled: bool
    zh_ratio: float
    min_zh: int
    min_en: int
    affinity_enabled: bool
    zh_ratio_zh_dominant: float
    zh_ratio_en_dominant: float
    zh_ratio_min: float
    zh_ratio_max: float


@dataclass(frozen=True)
class PdfDownloadConfigView:
    max_workers: int
    retries: int
    backoff_seconds: float
    connect_timeout: int
    max_mb: int


@dataclass(frozen=True)
class CardExtractionConfigView:
    max_workers: int
    chunk_tokens: int
    max_chunks: int


@dataclass(frozen=True)
class CardChunkConfigView:
    retrieval_mode: str
    top_k: int
    index_limit: int
    rerank_window: int
    enable_rerank: bool


@dataclass(frozen=True)
class CardVectorConfigView:
    backend: str
    database_url: str
    tenant: str
    index_max_chunks: int
    db_failure_policy: str
    connect_timeout: int
    statement_timeout_ms: int
    pool_size: int
    prepared_statements: bool
    build_lease_seconds: int


@dataclass(frozen=True)
class MetadataPdfVectorConfigView:
    """详情抓取、PDF 下载、Paper Card 抽取与向量索引配置。"""
    detail_fetch_max_workers: int
    pdf_download: PdfDownloadConfigView
    card_extraction: CardExtractionConfigView
    card_chunk: CardChunkConfigView
    card_vector: CardVectorConfigView


@dataclass(frozen=True)
class TaxonomyRefinementConfigView:
    evidence_pool_reserve_ratio: float
    taxonomy_induction_limit: int
    taxonomy_induction_timeout: int
    search_refinement_max_rounds: int


@dataclass(frozen=True)
class EvidenceRecoveryConfigView:
    """路线验证后的证据恢复闭环与有界兜底发布策略。"""
    enabled: bool
    max_rounds: int
    max_route_attempts: int
    max_scope_revisions: int
    min_new_evidence: int
    min_coverage_gain: float
    min_query_novelty: float
    scope_gap_ratio: float
    total_action_budget: int
    reference_coverage_best_effort_enabled: bool
    reference_coverage_best_effort_ratio: float
    recovery_exhausted_best_effort_generation_enabled: bool


@dataclass(frozen=True)
class GlobalEvidenceGateConfigView:
    enabled: bool
    min_recency_ratio: float
    route_balance_min_ratio: float
    peer_review_ratio: float
    min_results_per_keyword: int


from pydantic_settings import BaseSettings, SettingsConfigDict


class CNKISettings(BaseSettings):
    """知网（CNKI）Selenium 客户端配置（对应 app/clients/cnki_client.py）。

    WHY: 这是配置拆分阶段2（真实迁移，见 docs/ISSUES.md 第 4 条）的试点域——
    用 ``env_prefix="CNKI_"`` 让这个独立的 BaseSettings 子类在被 ``Settings``
    实例化时（见下方 ``Settings.cnki`` 字段）自行从环境变量/.env 读取配置，
    字段名与原有扁平环境变量名完全一致（如 ``enabled`` 字段读取
    ``CNKI_ENABLED``，``max_pages`` 字段读取 ``CNKI_MAX_PAGES``），因此
    `.env`/`.env.example`/部署脚本不需要任何改动。选择 CNKI 域作为试点是
    因为其调用点高度集中（几乎全部在 app/clients/cnki_client.py 一个文件
    内），迁移风险最可控。
    """

    model_config = SettingsConfigDict(
        env_prefix="CNKI_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    enabled: bool = False
    chromedriver_path: str = ""  # 留空则交给 Selenium Manager 自动下载
    headless: bool = False
    home_wait_seconds: float = 3.0
    detail_enrichment_limit: int = 60
    max_consecutive_detail_failures: int = 2
    page_load_timeout_seconds: int = 30
    detail_rank_before_enrichment: bool = True
    detail_enrichment_demand_factor: float = 1.6
    detail_enrichment_max: int = 120
    detail_time_budget_seconds: float = 420.0
    adaptive_year_paging: bool = True
    year_boundary_pages: int = 2
    max_pages: int = 15
    max_results_ceiling: int = 300
    paging_time_budget_seconds: float = 600.0


class Settings(BaseSettings):
    """应用全局配置。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- 应用基础 ----------
    app_name: str = "ResearchReview-Agent"
    app_debug: bool = False
    # 安全默认值：开发环境仅监听回环地址。若显式监听外部网卡，启动时会
    # 要求同时配置 APP_API_KEY（见 core.security）。
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    app_api_key: str = ""
    cors_allowed_origins: str = "http://127.0.0.1:8501,http://localhost:8501"
    frontend_api_base_url: str = "http://127.0.0.1:8000/api"

    # ---------- LLM ----------
    llm_provider: str = "deepseek"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-v4-flash"
    agent_role_model_profiles: str = Field(default='{}', max_length=12000)
    agent_section_revision_timeout_seconds: float = Field(default=300, gt=0)

    @field_validator('agent_role_model_profiles')
    @classmethod
    def validate_role_model_profiles(cls, value):
        from app.core.role_model_profiles import parse_profiles
        parse_profiles(value)
        return value
    # DeepSeek V4 是混合推理模型且默认开启思考。综述写作需要稳定产出正文，
    # 因此默认显式关闭 thinking，避免输出预算被 reasoning_content 消耗。
    llm_thinking_enabled: bool = False
    # auto 根据操作复杂度决定思考模式；static 保持调用方和全局开关现有语义。
    llm_reasoning_mode: Literal["static", "auto"] = "static"
    # 最终正文单次覆盖为 thinking=True 时使用低强度推理，并直接提供足够
    # 的 completion 预算，避免先以 8K 把 token 全耗在 reasoning 后再重试。
    llm_thinking_effort: Literal["low", "high", "max"] = "low"
    llm_thinking_max_tokens: int = 32768
    llm_temperature: float = 0.3
    # 最终成文预算；控制面结构化任务使用独立的较小预算。
    llm_max_tokens: int = 8192
    llm_control_plane_max_tokens: int = 4096
    llm_native_tools_enabled: bool = True
    llm_request_timeout: int = 120
    # 意图、语义、消歧和检索规划属于可降级控制面。复杂的结构化检索规划
    # 实测可能超过 30 秒，因此给足一次完整生成时间（默认 120s）。主用调用
    # 失败（超时/连接错误/429/5xx）时由 LLMService 自动切换到备用提供商再试
    # 一次（同样 120s）；主备都失败后仍由各模块使用确定性策略降级。
    llm_control_plane_timeout: int = 120
    # 单个逻辑请求跨主/备用提供商的总 deadline，避免两边各等待完整 120 秒。
    llm_failover_total_timeout: int = 180
    # Agent Status Bar 使用 goal/state/key_evidence/decisions/open_questions 载荷。
    # 这些限制约束可重建视图，不会裁剪权威研究状态或原始证据。
    main_context_max_chars: int = 24000
    main_context_max_evidence: int = 24
    main_context_max_decisions: int = 16
    main_context_max_open_questions: int = 16
    # Provider 未统一暴露 tokenizer，运行时以字符数做保守硬限制，并为稳定
    # system/tool 前缀与结构化决策输出分别预留预算。
    main_context_system_reserve_chars: int = 6000
    main_context_output_reserve_chars: int = 4000
    # 主备模型中较小的可用窗口；包含 system/tools/messages 和决策输出预留。
    agent_context_window_tokens: int = Field(default=65536, ge=1)
    agent_context_compact_ratio: float = Field(default=0.8, gt=0, lt=1)
    agent_context_recall_limit: int = Field(default=3, ge=1, le=8)
    agent_context_recent_turns: int = Field(default=2, ge=0)
    agent_context_tool_result_chars: int = Field(default=4000, ge=1024)
    agent_context_memory_items: int = Field(default=8, ge=1, le=64)
    agent_context_memory_chars: int = Field(default=8000, ge=512)
    agent_context_failure_items: int = Field(default=2, ge=0, le=8)
    research_memory_context_chars: int = Field(default=1600, ge=512, le=8000)
    agent_execution_action_budget: int = 64
    # Chapter 4 Sidecar: opt-in independent tool-call safety review.
    # By default no actions are reviewed; enabling requires selecting actions.
    agent_sidecar_enabled: bool = False
    agent_sidecar_review_actions: str = "generate_deliverables,rewrite_sections"
    review_delivery_mode: str = "draft_first"
    agent_finalization_reserve_requests: int = Field(default=64, ge=0)
    agent_finalization_reserve_tokens: int = Field(default=250000, ge=0)
    agent_finalization_reserve_seconds: int = Field(default=120, ge=0)
    agent_finalization_reserve_main_rounds: int = Field(default=12, ge=0)
    agent_deterministic_subagent_execute: bool = True
    agent_deterministic_subagent_report: bool = True
    writer_section_attempts: int = Field(default=3, ge=1, le=8)
    writer_section_max_workers: int = Field(default=3, ge=1, le=8)
    agent_decision_repair_attempts: int = Field(default=2, ge=1, le=5)
    search_query_max_attempts: int = Field(default=2, ge=1, le=5)
    search_query_retry_seconds: int = Field(default=60, ge=0)
    agent_main_max_rounds: int = Field(default=96, ge=1)
    agent_architecture_version: Literal['v2'] = 'v2'
    # WHY: 这两个策略开关尚无系统性的质量/成本/延迟对比评测，只有默认组合
    # （deterministic / inherit）有完整端到端测试覆盖；已知局限见
    # docs/ISSUES.md 第 2 条，切换前请先阅读。
    agent_v2_local_strategy: Literal['deterministic', 'react'] = 'deterministic'
    agent_v2_analysis_strategy: Literal['inherit', 'deterministic', 'react', 'plan_and_act'] = 'inherit'
    agent_subagent_max_rounds: int = Field(default=12, ge=1, le=64)
    agent_subagent_no_progress_limit: int = Field(default=3, ge=1)
    agent_main_no_progress_limit: int = 3
    agent_main_token_budget: int = 10000000
    agent_model_request_limit: int = Field(default=1024, ge=0)
    agent_retrieval_budget: int = 64
    agent_execution_deadline_seconds: int = Field(default=3600, gt=0)
    # 备用 LLM 提供商：主用失败后自动切换，各 120s。
    # 留空则不启用备用，行为退化为「只用主用」。
    llm_backup_provider: str = ""
    llm_backup_api_key: str = ""
    llm_backup_base_url: str = ""
    llm_backup_model: str = ""

    # ---------- 外部 API ----------
    semantic_scholar_api_key: str = ""
    semantic_scholar_min_interval_seconds: float = 1.1
    semantic_scholar_max_retries: int = 3
    semantic_scholar_max_retry_wait_seconds: float = 15.0
    semantic_scholar_cooldown_seconds: float = 60.0
    semantic_scholar_max_cooldown_seconds: float = 900.0
    arxiv_cooldown_seconds: float = 60.0
    arxiv_max_cooldown_seconds: float = 900.0
    # Crossref 429 uses a cooldown instead of counting toward outage breaker.
    crossref_max_retries: int = 2
    crossref_max_retry_wait_seconds: float = 15.0
    crossref_cooldown_seconds: float = 60.0
    crossref_max_cooldown_seconds: float = 900.0
    crossref_mailto: str = ""
    # OpenAlex 429 处理：未配置 crossref_mailto 时只能用 common pool，
    # 客户端会自动降速；重试用尽后进入进程级冷却而不计入熔断失败。
    openalex_max_retries: int = 3
    openalex_max_retry_wait_seconds: float = 15.0
    openalex_cooldown_seconds: float = 90.0
    # 本地兜底冷却上限；更长的服务端 Retry-After 仍须遵守。
    # 冷却门直接跳过来源，不让研究线程等待整个冷却期。
    openalex_max_cooldown_seconds: float = 900.0
    # ---------- CNKI（知网）Selenium 客户端：配置拆分阶段2真实迁移试点 ----------
    # WHY: 原先这里是 16 个 cnki_* 扁平字段；现在真正嵌套为 CNKISettings 子
    # 配置对象（定义见上方，env_prefix="CNKI_" 保证环境变量名不变）。字段
    # 访问方式从 settings.cnki_enabled 变为 settings.cnki.enabled。详见
    # docs/ISSUES.md 第 4 条。请求来源列表和旧会话配置不代表访问授权；
    # 必须由部署方单独显式启用（CNKI_ENABLED=true）。
    cnki: CNKISettings = Field(default_factory=CNKISettings)

    # ---------- 数据库 ----------
    database_url: str = "sqlite:///./data/research_review.db"

    # ---------- 存储路径 ----------
    # 运行报告独立于正文；默认自动生成，不能影响研究终态。
    execution_report_enabled: bool = True
    execution_report_dir: str = "./data/execution_reports"

    pdf_save_dir: str = "./data/pdfs"
    parsed_save_dir: str = "./data/parsed"
    review_save_dir: str = "./data/reviews"
    pdf_layout_enabled: bool = False

    # 本地 PDF 导入采用 inbox 模式，API 不允许读取该目录之外的服务器文件。
    library_import_dir: str = "./data/imports"

    # ---------- Agent 参数 ----------
    # 本大节字段数量多，用下列子分节注释标记逻辑分组，便于审阅与交叉影响
    # 排查；这是纯注释边界，不改变任何字段名或环境变量名，也不是真正的
    # 嵌套配置对象。已知局限见 docs/ISSUES.md。
    # 子分节：检索与任务调度
    default_max_papers: int = 30
    default_year_lookback: int = 3
    search_year_extension: int = 1
    max_year_lookback: int = 5
    default_search_sources: str = "arxiv,semantic_scholar,openalex,crossref"
    agent_request_timeout: int = 60
    frontend_request_timeout: int = 1800  # 30 分钟，适应 CNKI 爬取时间
    # 综述写作默认尝试获取开放全文；下载失败会逐篇降级到摘要证据，
    # 但不能再用“快速模式”静默跳过整条全文链路。
    enable_pdf_pipeline: bool = True
    enable_llm_clustering: bool = True
    enable_claim_verification: bool = True
    claim_verification_max_context_chars: int = Field(default=12000, ge=1000, le=64000)
    # 引用分配已有主题均衡的确定性算法；默认不再为这一控制面等待
    # 主备 LLM 超时，避免生成正文前额外阻塞数分钟。
    enable_llm_citation_planning: bool = False
    max_search_keywords: int = 4
    max_results_per_keyword: int = 60
    # 论文重排参数：可按部署预算和来源覆盖率调整。
    rerank_cnki_quota: int = 8
    rerank_candidate_min: int = 60
    rerank_candidate_max: int = 120
    rerank_batch_size: int = 12
    paper_screening_abstract_chars: int = Field(default=4000, ge=500, le=12000)
    paper_screening_batch_abstract_chars: int = Field(default=16000, ge=500, le=64000)
    # 子分节：检索排序与重排（Retrieval & Ranking）
    # WHY: 业务任务统一使用混合检索；规则排序仅保留为离线评测基线。
    retrieval_ranking_mode: Literal["hybrid"] = "hybrid"
    retrieval_provider: str = "dashscope"
    dashscope_api_key: str = ""
    retrieval_embedding_model: str = "qwen3.7-text-embedding"
    retrieval_embedding_url: str = ""
    retrieval_embedding_dimension: int = Field(default=1024, ge=1)
    retrieval_embedding_batch_size: int = Field(default=20, ge=1, le=20)
    retrieval_rerank_model: str = "qwen3.7-text-rerank"
    retrieval_rerank_url: str = ""
    retrieval_rerank_batch_size: int = Field(default=32, ge=1)
    retrieval_request_timeout: float = Field(default=60, gt=0)
    retrieval_max_retries: int = Field(default=2, ge=0, le=5)
    retrieval_model_request_limit: int = Field(default=512, ge=1)
    retrieval_query_max: int = Field(default=6, ge=1)
    retrieval_bm25_top_k: int = Field(default=80, ge=1)
    retrieval_dense_top_k: int = Field(default=80, ge=1)
    retrieval_rrf_k: int = Field(default=60, ge=1)
    retrieval_cross_encoder_initial_k: int = Field(default=120, ge=1)
    retrieval_cross_encoder_max_k: int = Field(default=240, ge=1)
    retrieval_cache_dir: str = "./data/retrieval_cache"
    retrieval_cache_version: str = "v1"
    search_source_max_workers: int = 4
    # 关键词级并发派发限额（与源级并发叠加时注意 API 限速）。
    search_keyword_max_workers: int = 4
    research_job_max_workers: int = 2
    research_job_max_pending: int = 20
    # 子分节：中英文双分支排名（Language Branch）
    # 中英文双分支排名：启用后中文/英文论文各自独立过滤、评分、重排后按配额合并。
    # 英文配额 = 1 - zh_ratio，由 branch_merge 内部推导，无需单独配置。
    language_branch_enabled: bool = True
    language_branch_zh_ratio: float = 0.40
    language_branch_min_zh: int = 8
    language_branch_min_en: int = 12
    # 主题语言倾向自适应配额：语义解析给出 zh_dominant/balanced/en_dominant
    # 判断，代码映射为下列比例，并始终钳制在 [min, max] 区间内，保证任一
    # 语种分支都不会被压到失效。
    language_branch_affinity_enabled: bool = True
    language_branch_zh_ratio_zh_dominant: float = 0.55
    language_branch_zh_ratio_en_dominant: float = 0.28
    language_branch_zh_ratio_min: float = 0.25
    language_branch_zh_ratio_max: float = 0.65
    # 子分节：详情抓取、PDF 下载、卡片抽取与向量索引（Metadata/PDF/Vector）
    detail_fetch_max_workers: int = 8
    pdf_download_max_workers: int = 4
    card_extraction_max_workers: int = 5
    card_extraction_chunk_tokens: int = Field(
        default=DEFAULT_CHUNK_TOKENS, ge=MIN_CHUNK_TOKENS, le=MAX_CHUNK_TOKENS,
    )
    card_extraction_max_chunks: int = Field(default=8, ge=1, le=32)
    card_chunk_retrieval_mode: Literal["hybrid"] = "hybrid"
    card_chunk_top_k: int = Field(default=5, ge=1, le=8)
    card_chunk_index_limit: int = Field(default=128, ge=8, le=512)
    card_chunk_rerank_window: int = Field(default=12, ge=8, le=32)
    card_chunk_enable_rerank: bool = True
    card_vector_backend: Literal["numpy", "pgvector"] = "pgvector"
    card_vector_database_url: str = ""
    card_vector_tenant: str = Field(default="local", min_length=1)
    card_vector_index_max_chunks: int = Field(default=128, ge=8, le=512)
    card_vector_db_failure_policy: Literal["fail"] = "fail"
    card_vector_connect_timeout: int = Field(default=5, ge=1, le=30)
    card_vector_statement_timeout_ms: int = Field(default=10000, ge=100, le=60000)
    card_vector_pool_size: int = Field(default=2, ge=1, le=8)
    card_vector_prepared_statements: bool = True
    card_vector_build_lease_seconds: int = Field(default=180, ge=1, le=1800)
    pdf_download_retries: int = 3
    pdf_download_backoff_seconds: float = 0.8
    pdf_download_connect_timeout: int = 15
    pdf_download_max_mb: int = 80
    # 子分节：分类归纳与检索精化（Taxonomy & Refinement）
    # 证据池在最低引用数之上保留一定余量，用于抵消后续主题/证据筛除；
    # 不再默认把 generation_limit 全部制作成 Paper Card。
    evidence_pool_reserve_ratio: float = 0.5
    taxonomy_induction_limit: int = 24
    taxonomy_induction_timeout: int = 120
    # 检索精化循环（search -> rank -> refine_search -> search）的最大重试轮数
    search_refinement_max_rounds: int = 2
    # 子分节：证据恢复与兜底发布（Evidence Recovery & Best-effort Delivery）
    # 路线验证后的证据恢复闭环。LLM 只诊断和生成查询，以下预算由代码强制执行。
    enable_evidence_recovery: bool = True
    evidence_recovery_max_rounds: int = 3
    evidence_recovery_max_route_attempts: int = 2
    evidence_recovery_max_scope_revisions: int = 1
    evidence_recovery_min_new_evidence: int = 2
    evidence_recovery_min_coverage_gain: float = 0.05
    evidence_recovery_min_query_novelty: float = 0.35
    evidence_recovery_scope_gap_ratio: float = 0.75
    # 路线补证与写作恢复共同消耗此预算，避免两层循环分别重置次数。
    recovery_total_action_budget: int = 10
    # 已授权证据及最终有效引用达到此比例且仅剩篇数缺口时，可生成/发布
    # 明确标注的 partial 草稿；原始篇数约束仍保留。
    enable_reference_coverage_best_effort_release: bool = True
    reference_coverage_best_effort_ratio: float = 0.85
    # 所有有界恢复动作耗尽后，允许基于当前可用证据执行一次最终草稿生成。
    # 门禁结论和原始约束仍保留，结果只能作为明确标注的 partial 草稿发布。
    enable_recovery_exhausted_best_effort_generation: bool = True
    # 子分节：路线验证与主张/证据阈值（Route Validation & Claim Thresholds）
    # Route Validator v2 使用离散特征规则而不是预先压成加权相似度。
    route_validator_min_core_evidence: int = 3
    route_validator_drop_ratio_guard: float = 0.60
    route_validator_min_keep_rate: float = 0.40
    route_validator_min_splittable_core: int = 6
    route_validator_oversized_share_factor: float = 1.2
    route_validator_max_sub_routes: int = 3
    # 路线级补检索目标：决定"某个方向要补到几篇"，与判定阈值
    # route_validator_min_core_evidence 分离，按交付物类型派生。
    route_recovery_target_min: int = 3
    route_recovery_target_max: int = 12
    route_recovery_status_share: float = 0.85
    route_recovery_competing_work_bonus: int = 2
    route_recovery_diversity_min_years: int = 2
    claim_established_min_evidence: int = 7
    claim_established_min_independent_teams: int = 3
    claim_support_similarity: float = 0.35
    claim_min_text_length: int = 15
    verify_supported_overlap: float = 0.18
    verify_partial_overlap: float = 0.07
    verify_synthesis_partial_overlap: float = 0.04
    verify_entailment_confidence: float = 0.60
    synthesis_abstract_dominance: float = 0.70
    synthesis_abstract_support_rate: float = 0.70
    synthesis_fulltext_support_rate: float = 0.80
    # 正式研究路线小节承载综合论述所需的最低正文字符数。
    route_section_min_plain_chars: int = 80
    # 主张—引用一致率下限：正文每句的引用应由其匹配主张的证据授权。
    claim_citation_consistency_rate: float = 0.80
    # ---------- 全局证据门（Global Evidence Gate）----------
    # 综述级证据充分性评估：只测量与推荐，不执行恢复动作（v1 冻结范围）。
    enable_global_evidence_gate: bool = True
    # 年份窗口内论文占比下限；仅显式年份范围时阻断。
    global_gate_min_recency_ratio: float = 0.9
    # 路线均衡下限：最少论文路线 / 平均论文数，低于则判定 KEEP 路线失衡。
    global_gate_route_balance_min_ratio: float = 0.25
    # 同行评审论文占比下限；仅用户显式要求同行评审/期刊/SCI/EI 时阻断。
    global_gate_peer_review_ratio: float = 0.8
    # 单个关键词检索的最少结果数下限（即使 retrieval_target 更小也会请求这么多）
    min_results_per_keyword: int = 30

    @field_validator("review_delivery_mode")
    @classmethod
    def _delivery_mode(cls, value):
        if value not in {"draft_first", "strict"}:
            raise ValueError("REVIEW_DELIVERY_MODE must be draft_first or strict")
        return value

    @field_validator("default_search_sources")
    @classmethod
    def _split_sources(cls, v: str) -> str:
        """允许逗号分隔的 sources 字符串。"""
        return v

    @field_validator(
        "search_refinement_max_rounds",
        "evidence_recovery_max_rounds",
        "evidence_recovery_max_route_attempts",
        "evidence_recovery_max_scope_revisions",
        "evidence_recovery_min_new_evidence",
        "recovery_total_action_budget",
        "route_validator_min_core_evidence",
        "route_recovery_target_min",
        "route_recovery_target_max",
        "route_recovery_competing_work_bonus",
        "route_recovery_diversity_min_years",
        "route_section_min_plain_chars",
    )
    @classmethod
    def _non_negative_agent_limits(cls, v: int) -> int:
        return max(0, int(v))

    @field_validator(
        "evidence_recovery_min_coverage_gain",
        "evidence_recovery_min_query_novelty",
        "evidence_recovery_scope_gap_ratio",
        "route_validator_drop_ratio_guard",
        "route_validator_min_keep_rate",
        "route_recovery_status_share",
        "reference_coverage_best_effort_ratio",
        "global_gate_min_recency_ratio",
        "global_gate_route_balance_min_ratio",
        "global_gate_peer_review_ratio",
    )
    @classmethod
    def _unit_interval_thresholds(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    # ---------- 派生属性 ----------
    @property
    def search_sources_list(self) -> List[str]:
        """将逗号分隔的 sources 解析为列表。"""
        return [s.strip() for s in self.default_search_sources.split(",") if s.strip()]

    @property
    def cors_allowed_origins_list(self) -> List[str]:
        """返回显式允许的前端来源，禁止凭证模式下使用通配符。"""
        return [
            origin.strip()
            for origin in self.cors_allowed_origins.split(",")
            if origin.strip() and origin.strip() != "*"
        ]

    @property
    def llm_backup_enabled(self) -> bool:
        """是否配置了可用的备用 LLM 提供商。"""
        return bool(
            self.llm_backup_api_key
            and self.llm_backup_base_url
            and self.llm_backup_model
        )

    # ---------- 阶段1：只读分组配置视图 ----------
    # 每次访问都重新读取当前字段值构造视图，不缓存；monkeypatch 单个扁平字段
    # 后，视图会立即反映新值。详见上方 AppConfigView 等 dataclass 定义处的说明。
    @property
    def app_view(self) -> AppConfigView:
        return AppConfigView(name=self.app_name, debug=self.app_debug, host=self.app_host,
            port=self.app_port, api_key=self.app_api_key, cors_allowed_origins=self.cors_allowed_origins_list,
            frontend_api_base_url=self.frontend_api_base_url)

    @property
    def external_retrieval_api_view(self) -> ExternalRetrievalApiConfigView:
        return ExternalRetrievalApiConfigView(
            semantic_scholar=SemanticScholarConfigView(
                api_key=self.semantic_scholar_api_key,
                min_interval_seconds=self.semantic_scholar_min_interval_seconds,
                max_retries=self.semantic_scholar_max_retries,
                max_retry_wait_seconds=self.semantic_scholar_max_retry_wait_seconds,
                cooldown_seconds=self.semantic_scholar_cooldown_seconds,
                max_cooldown_seconds=self.semantic_scholar_max_cooldown_seconds),
            arxiv=ArxivConfigView(cooldown_seconds=self.arxiv_cooldown_seconds,
                max_cooldown_seconds=self.arxiv_max_cooldown_seconds),
            crossref=CrossrefConfigView(max_retries=self.crossref_max_retries,
                max_retry_wait_seconds=self.crossref_max_retry_wait_seconds,
                cooldown_seconds=self.crossref_cooldown_seconds,
                max_cooldown_seconds=self.crossref_max_cooldown_seconds,
                mailto=self.crossref_mailto),
            openalex=OpenAlexConfigView(max_retries=self.openalex_max_retries,
                max_retry_wait_seconds=self.openalex_max_retry_wait_seconds,
                cooldown_seconds=self.openalex_cooldown_seconds,
                max_cooldown_seconds=self.openalex_max_cooldown_seconds),
        )

    @property
    def cnki_view(self) -> CNKISettings:
        """阶段1遗留的向后兼容别名；CNKI 域已完成阶段2真实迁移，
        settings.cnki_view 与 settings.cnki 现在是同一个对象。"""
        return self.cnki

    @property
    def database_view(self) -> DatabaseConfigView:
        return DatabaseConfigView(database_url=self.database_url,
            execution_report_enabled=self.execution_report_enabled,
            execution_report_dir=self.execution_report_dir, pdf_save_dir=self.pdf_save_dir,
            parsed_save_dir=self.parsed_save_dir, review_save_dir=self.review_save_dir,
            pdf_layout_enabled=self.pdf_layout_enabled, library_import_dir=self.library_import_dir)

    @property
    def task_scheduling_view(self) -> TaskSchedulingConfigView:
        return TaskSchedulingConfigView(default_max_papers=self.default_max_papers,
            default_year_lookback=self.default_year_lookback,
            search_year_extension=self.search_year_extension, max_year_lookback=self.max_year_lookback,
            search_sources=self.search_sources_list, agent_request_timeout=self.agent_request_timeout,
            frontend_request_timeout=self.frontend_request_timeout,
            enable_pdf_pipeline=self.enable_pdf_pipeline, enable_llm_clustering=self.enable_llm_clustering,
            enable_claim_verification=self.enable_claim_verification,
            claim_verification_max_context_chars=self.claim_verification_max_context_chars,
            enable_llm_citation_planning=self.enable_llm_citation_planning,
            max_search_keywords=self.max_search_keywords, max_results_per_keyword=self.max_results_per_keyword,
            rerank_cnki_quota=self.rerank_cnki_quota, rerank_candidate_min=self.rerank_candidate_min,
            rerank_candidate_max=self.rerank_candidate_max, rerank_batch_size=self.rerank_batch_size,
            paper_screening_abstract_chars=self.paper_screening_abstract_chars,
            paper_screening_batch_abstract_chars=self.paper_screening_batch_abstract_chars,
            search_source_max_workers=self.search_source_max_workers,
            search_keyword_max_workers=self.search_keyword_max_workers,
            research_job_max_workers=self.research_job_max_workers,
            research_job_max_pending=self.research_job_max_pending)

    @property
    def retrieval_ranking_view(self) -> RetrievalRankingConfigView:
        return RetrievalRankingConfigView(ranking_mode=self.retrieval_ranking_mode,
            provider=self.retrieval_provider, dashscope_api_key=self.dashscope_api_key,
            embedding_model=self.retrieval_embedding_model, embedding_url=self.retrieval_embedding_url,
            embedding_dimension=self.retrieval_embedding_dimension,
            embedding_batch_size=self.retrieval_embedding_batch_size,
            rerank_model=self.retrieval_rerank_model, rerank_url=self.retrieval_rerank_url,
            rerank_batch_size=self.retrieval_rerank_batch_size,
            request_timeout=self.retrieval_request_timeout, max_retries=self.retrieval_max_retries,
            model_request_limit=self.retrieval_model_request_limit, query_max=self.retrieval_query_max,
            bm25_top_k=self.retrieval_bm25_top_k, dense_top_k=self.retrieval_dense_top_k,
            rrf_k=self.retrieval_rrf_k, cross_encoder_initial_k=self.retrieval_cross_encoder_initial_k,
            cross_encoder_max_k=self.retrieval_cross_encoder_max_k, cache_dir=self.retrieval_cache_dir,
            cache_version=self.retrieval_cache_version)

    @property
    def language_branch_view(self) -> LanguageBranchConfigView:
        return LanguageBranchConfigView(enabled=self.language_branch_enabled,
            zh_ratio=self.language_branch_zh_ratio, min_zh=self.language_branch_min_zh,
            min_en=self.language_branch_min_en, affinity_enabled=self.language_branch_affinity_enabled,
            zh_ratio_zh_dominant=self.language_branch_zh_ratio_zh_dominant,
            zh_ratio_en_dominant=self.language_branch_zh_ratio_en_dominant,
            zh_ratio_min=self.language_branch_zh_ratio_min, zh_ratio_max=self.language_branch_zh_ratio_max)

    @property
    def metadata_pdf_vector_view(self) -> MetadataPdfVectorConfigView:
        return MetadataPdfVectorConfigView(
            detail_fetch_max_workers=self.detail_fetch_max_workers,
            pdf_download=PdfDownloadConfigView(max_workers=self.pdf_download_max_workers,
                retries=self.pdf_download_retries, backoff_seconds=self.pdf_download_backoff_seconds,
                connect_timeout=self.pdf_download_connect_timeout, max_mb=self.pdf_download_max_mb),
            card_extraction=CardExtractionConfigView(max_workers=self.card_extraction_max_workers,
                chunk_tokens=self.card_extraction_chunk_tokens, max_chunks=self.card_extraction_max_chunks),
            card_chunk=CardChunkConfigView(retrieval_mode=self.card_chunk_retrieval_mode,
                top_k=self.card_chunk_top_k, index_limit=self.card_chunk_index_limit,
                rerank_window=self.card_chunk_rerank_window, enable_rerank=self.card_chunk_enable_rerank),
            card_vector=CardVectorConfigView(backend=self.card_vector_backend,
                database_url=self.card_vector_database_url, tenant=self.card_vector_tenant,
                index_max_chunks=self.card_vector_index_max_chunks,
                db_failure_policy=self.card_vector_db_failure_policy,
                connect_timeout=self.card_vector_connect_timeout,
                statement_timeout_ms=self.card_vector_statement_timeout_ms,
                pool_size=self.card_vector_pool_size,
                prepared_statements=self.card_vector_prepared_statements,
                build_lease_seconds=self.card_vector_build_lease_seconds),
        )

    @property
    def taxonomy_refinement_view(self) -> TaxonomyRefinementConfigView:
        return TaxonomyRefinementConfigView(evidence_pool_reserve_ratio=self.evidence_pool_reserve_ratio,
            taxonomy_induction_limit=self.taxonomy_induction_limit,
            taxonomy_induction_timeout=self.taxonomy_induction_timeout,
            search_refinement_max_rounds=self.search_refinement_max_rounds)

    @property
    def evidence_recovery_view(self) -> EvidenceRecoveryConfigView:
        return EvidenceRecoveryConfigView(enabled=self.enable_evidence_recovery,
            max_rounds=self.evidence_recovery_max_rounds,
            max_route_attempts=self.evidence_recovery_max_route_attempts,
            max_scope_revisions=self.evidence_recovery_max_scope_revisions,
            min_new_evidence=self.evidence_recovery_min_new_evidence,
            min_coverage_gain=self.evidence_recovery_min_coverage_gain,
            min_query_novelty=self.evidence_recovery_min_query_novelty,
            scope_gap_ratio=self.evidence_recovery_scope_gap_ratio,
            total_action_budget=self.recovery_total_action_budget,
            reference_coverage_best_effort_enabled=self.enable_reference_coverage_best_effort_release,
            reference_coverage_best_effort_ratio=self.reference_coverage_best_effort_ratio,
            recovery_exhausted_best_effort_generation_enabled=self.enable_recovery_exhausted_best_effort_generation)

    @property
    def global_evidence_gate_view(self) -> GlobalEvidenceGateConfigView:
        return GlobalEvidenceGateConfigView(enabled=self.enable_global_evidence_gate,
            min_recency_ratio=self.global_gate_min_recency_ratio,
            route_balance_min_ratio=self.global_gate_route_balance_min_ratio,
            peer_review_ratio=self.global_gate_peer_review_ratio,
            min_results_per_keyword=self.min_results_per_keyword)

    def ensure_dirs(self) -> None:
        """确保所有存储目录存在。"""
        for path in (
            self.pdf_save_dir,
            self.parsed_save_dir,
            self.review_save_dir,
            self.library_import_dir,
        ):
            Path(path).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def _process_settings() -> Settings:
    """获取全局配置单例。"""
    settings = Settings()
    settings.ensure_dirs()
    return settings


from contextvars import ContextVar
_TASK_SETTINGS = ContextVar("review_task_settings", default=None)

def get_settings() -> Settings:
    return _TASK_SETTINGS.get() or _process_settings()

get_settings.cache_clear = _process_settings.cache_clear
get_settings.cache_info = _process_settings.cache_info
