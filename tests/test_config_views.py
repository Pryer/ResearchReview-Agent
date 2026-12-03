"""阶段1只读分组配置视图的回归测试（见 docs/ISSUES.md 第 4 条）。

这些视图不是真正的嵌套配置对象，只是在访问属性时重新读取底层扁平字段并
组装一个不可变 dataclass；断言重点是：(1) 视图字段值与扁平字段一致，
(2) monkeypatch 单个扁平字段后视图立即反映新值（不缓存），(3) 原有扁平
访问方式完全不受影响。

CNKI 域已完成阶段2真实迁移（settings.cnki 现在是真正的嵌套 CNKISettings
对象，不再是扁平字段；settings.cnki_view 是指向同一对象的向后兼容别名），
见下方第一个测试；其余域仍停留在阶段1的只读视图。
"""
from app.core.config import Settings


def test_cnki_domain_is_truly_nested_and_cnki_view_is_a_compatible_alias(monkeypatch):
    settings = Settings(_env_file=None)
    assert settings.cnki_view is settings.cnki
    assert settings.cnki.enabled is False

    monkeypatch.setattr(settings.cnki, "enabled", True)
    monkeypatch.setattr(settings.cnki, "max_pages", 99)

    assert settings.cnki.enabled is True
    assert settings.cnki.max_pages == 99
    # cnki_view 是别名而非拷贝，monkeypatch 嵌套对象的字段后两者同步反映新值。
    assert settings.cnki_view.enabled is True and settings.cnki_view.max_pages == 99


def test_cnki_settings_env_prefix_preserves_original_env_var_names(monkeypatch):
    """env_prefix="CNKI_" 必须保证原有的扁平环境变量名（.env/部署脚本里的
    CNKI_ENABLED、CNKI_MAX_PAGES 等）在真正嵌套后依然被正确读取，不需要
    任何环境变量改名。"""
    monkeypatch.setenv("CNKI_ENABLED", "true")
    monkeypatch.setenv("CNKI_MAX_PAGES", "7")
    monkeypatch.setenv("CNKI_CHROMEDRIVER_PATH", "/tmp/custom-driver")
    settings = Settings(_env_file=None)
    assert settings.cnki.enabled is True
    assert settings.cnki.max_pages == 7
    assert settings.cnki.chromedriver_path == "/tmp/custom-driver"


def test_external_retrieval_api_view_groups_four_source_clients():
    settings = Settings(_env_file=None)
    view = settings.external_retrieval_api_view
    assert view.arxiv.cooldown_seconds == settings.arxiv_cooldown_seconds
    assert view.crossref.mailto == settings.crossref_mailto
    assert view.openalex.max_retries == settings.openalex_max_retries
    assert view.semantic_scholar.api_key == settings.semantic_scholar_api_key


def test_retrieval_ranking_view_matches_flat_fields():
    settings = Settings(_env_file=None)
    view = settings.retrieval_ranking_view
    assert view.ranking_mode == settings.retrieval_ranking_mode
    assert view.embedding_model == settings.retrieval_embedding_model
    assert view.rrf_k == settings.retrieval_rrf_k


def test_metadata_pdf_vector_view_nests_three_sub_groups():
    settings = Settings(_env_file=None)
    view = settings.metadata_pdf_vector_view
    assert view.detail_fetch_max_workers == settings.detail_fetch_max_workers
    assert view.pdf_download.max_mb == settings.pdf_download_max_mb
    assert view.card_extraction.max_chunks == settings.card_extraction_max_chunks
    assert view.card_chunk.top_k == settings.card_chunk_top_k
    assert view.card_vector.backend == settings.card_vector_backend


def test_evidence_recovery_and_global_gate_views_match_flat_fields():
    settings = Settings(_env_file=None)
    recovery = settings.evidence_recovery_view
    assert recovery.enabled == settings.enable_evidence_recovery
    assert recovery.total_action_budget == settings.recovery_total_action_budget
    gate = settings.global_evidence_gate_view
    assert gate.enabled == settings.enable_global_evidence_gate
    assert gate.min_results_per_keyword == settings.min_results_per_keyword


def test_task_scheduling_language_branch_database_app_views_match_flat_fields():
    settings = Settings(_env_file=None)
    task = settings.task_scheduling_view
    assert task.default_max_papers == settings.default_max_papers
    assert task.search_sources == settings.search_sources_list

    lang = settings.language_branch_view
    assert lang.enabled == settings.language_branch_enabled
    assert lang.zh_ratio == settings.language_branch_zh_ratio

    db = settings.database_view
    assert db.database_url == settings.database_url

    app = settings.app_view
    assert app.name == settings.app_name
    assert app.cors_allowed_origins == settings.cors_allowed_origins_list


def test_taxonomy_refinement_view_matches_flat_fields():
    settings = Settings(_env_file=None)
    view = settings.taxonomy_refinement_view
    assert view.evidence_pool_reserve_ratio == settings.evidence_pool_reserve_ratio
    assert view.search_refinement_max_rounds == settings.search_refinement_max_rounds
