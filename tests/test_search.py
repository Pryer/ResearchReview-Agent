"""论文检索测试。

使用 mock 外部 API 进行测试，避免真实网络请求。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.agent.nodes import _select_batch_first_keywords, _select_branch_diverse_keywords
from app.schemas.paper_schema import PaperMetadata
from app.tools.search_papers import (
    filter_by_year,
    merge_search_results,
    search_papers,
    select_sources_by_language,
)


def test_english_screening_recovery_uses_only_english_sources(monkeypatch):
    from app.agent.retrieval_loop import recover_english_screening_shortfall

    calls = []

    def fake_search_papers(**kwargs):
        calls.append(kwargs)
        return [{
            "paper_id": "en-new",
            "title": "Classroom Teaching Behavior Analysis",
            "abstract": "classroom teaching behavior analysis",
            "source": "openalex",
        }]

    monkeypatch.setattr("app.tools.search_papers.search_papers", fake_search_papers)
    state = {
        "screening_report_low_pass_protection": {
            "quota_transfer_blocked": True,
        },
        "selected_scope": {"include_terms": ["classroom teaching behavior"]},
        "research_semantic_frame": {},
        "screening_protocol": {},
        "required_concepts": [["classroom teaching behavior"]],
        "topic_anchors": [["classroom teaching behavior"]],
        "search_branches": [],
        "excluded_title_terms": [],
        "topic": "classroom teaching behavior",
        "start_year": 2024,
        "end_year": 2026,
        "candidate_papers": [],
        "searched_keywords": [],
    }

    assert recover_english_screening_shortfall(state) is True
    assert calls
    assert all("cnki" not in call["sources"] for call in calls)
    assert "en-new" in {item["paper_id"] for item in state["candidate_papers"]}
    assert state["english_screening_recovery"]["attempted"] is True
    assert recover_english_screening_shortfall(state) is False


def test_branch_diverse_keyword_selection_reserves_each_branch():
    branches = [
        {"branch_type": "domain", "queries": ["domain query", "domain backup"]},
        {"branch_type": "method", "queries": ["method query"]},
        {"branch_type": "bridge", "queries": ["bridge query"]},
    ]
    selected = _select_branch_diverse_keywords(
        ["domain query", "domain backup", "method query", "bridge query", "其他主题"],
        branches,
        limit=3,
    )
    assert selected == ["domain query", "method query", "bridge query"]


def test_batch_first_selection_fires_exact_group_before_expansion():
    # 批次内容完全由关键词生成工具的 type 元数据决定，此处用课堂行为
    # 分析领域验证机制与任何具体领域词表无关。
    batches = [
        {"type": "exact", "keywords": ["课堂行为分析", "classroom behavior analysis"]},
        {"type": "broader", "keywords": ["行为分析"]},
        {"type": "variant", "keywords": ["教室行为分析"]},
    ]
    pool = [
        "课堂行为分析 研究现状",  # 未分批词（全局召回式）应排在批次之后
        "classroom behavior analysis",
        "教室行为分析",
        "课堂行为分析",
        "行为分析",
    ]

    picked = _select_batch_first_keywords(pool, batches, [], limit=4)

    # 首轮：exact 批先发，名额未满时按 broader→variant 顺序补足；
    # 未分批的全局召回式在批次耗尽前不占名额。
    assert set(picked) == {
        "课堂行为分析", "classroom behavior analysis", "行为分析", "教室行为分析",
    }
    assert "课堂行为分析 研究现状" not in picked


def test_batch_first_selection_advances_to_expansion_after_exact_exhausted():
    batches = [
        {"type": "exact", "keywords": ["课堂行为分析"]},
        {"type": "broader", "keywords": ["行为分析"]},
        {"type": "variant", "keywords": ["教室行为分析"]},
    ]
    # exact 已检索过（unseen 池中消失）→ 自动进入外扩批
    picked = _select_batch_first_keywords(
        ["行为分析", "教室行为分析"], batches, [], limit=2,
    )
    assert set(picked) == {"行为分析", "教室行为分析"}


def test_batch_first_selection_with_batches_keeps_unbatched_as_fallback():
    batches = [{"type": "exact", "keywords": ["课堂行为分析"]}]
    picked = _select_batch_first_keywords(
        ["课堂行为分析 研究现状", "课堂行为分析"],
        batches,
        [],
        2,
    )
    # exact 优先，未分批词在批次之后补足名额
    assert picked[0] == "课堂行为分析"
    assert "课堂行为分析 研究现状" in picked


def test_targeted_recovery_queries_are_reserved_before_batches():
    """定向补检索查询若排在全部批次之后，批次未跑完时会被整轮挤出。"""
    batches = [
        {"type": "exact", "keywords": ["课堂行为分析", "classroom behavior analysis"]},
        {"type": "broader", "keywords": ["行为分析"]},
    ]
    branches = [{
        "branch_type": "evidence_recovery_1",
        "constraint_level": "targeted_recovery",
        "queries": ["教师反馈 课堂互动 定向补检索"],
    }]
    pool = [
        "课堂行为分析",
        "classroom behavior analysis",
        "行为分析",
        "教师反馈 课堂互动 定向补检索",
    ]

    picked = _select_batch_first_keywords(pool, batches, branches, limit=2)

    assert "教师反馈 课堂互动 定向补检索" in picked
    assert len(picked) == 2


def test_targeted_recovery_reservation_never_takes_all_slots():
    """预留名额不超过一半，批次查询仍能进入本轮。"""
    batches = [{"type": "exact", "keywords": ["课堂行为分析"]}]
    branches = [{
        "branch_type": "evidence_recovery_1",
        "constraint_level": "targeted_recovery",
        "queries": ["定向查询一", "定向查询二", "定向查询三", "定向查询四"],
    }]
    pool = ["课堂行为分析", "定向查询一", "定向查询二", "定向查询三", "定向查询四"]

    picked = _select_batch_first_keywords(pool, batches, branches, limit=4)

    # 预留名额上限为 limit//2；其余名额仍按批次优先。
    assert picked[:2] == ["定向查询一", "定向查询二"]
    assert "课堂行为分析" in picked


def test_search_can_cancel_before_external_source_call():
    with pytest.raises(InterruptedError):
        search_papers(
            query="test",
            start_year=2024,
            end_year=2026,
            max_results=5,
            sources=["arxiv"],
            should_cancel=lambda: True,
        )


@pytest.fixture
def keyword_search_calls(monkeypatch):
    from app.core.config import get_settings
    from app.schemas.paper_schema import SourceDiagnostic

    settings = get_settings()
    monkeypatch.setattr(settings, "default_search_sources", "arxiv,openalex,crossref")
    monkeypatch.setattr(settings, "max_search_keywords", 4)
    monkeypatch.setattr(settings, "search_keyword_max_workers", 1)
    monkeypatch.setattr(settings, "min_results_per_keyword", 3)
    monkeypatch.setattr(settings, "max_results_per_keyword", 9)
    monkeypatch.setattr("app.utils.date_utils.current_year", lambda: 2026)
    calls = []

    def fake_search(*, query, start_year, end_year, max_results, sources, diagnostics, **_kwargs):
        calls.append((query, start_year, end_year, max_results, tuple(sources)))
        diagnostics.append(SourceDiagnostic(source=sources[0], status="success", returned_count=1))
        return [{
            "paper_id": f"fixture:{query}",
            "title": f"Fixture study on {query}",
            "source": sources[0],
            "year": end_year,
        }]

    monkeypatch.setattr("app.tools.search_papers.search_papers", fake_search)
    return calls


def test_search_node_keyword_selection_snapshot(keyword_search_calls):
    from app.agent.nodes import search_node

    state = {
        "topic": "课堂行为分析",
        "keywords": [
            "historical phrase", "teacher feedback", "behavior classroom", "survey",
            {"keyword": " classroom behavior ", "role": "scope_precision"},
            {"query": "survey 近三年课堂行为分析", "query_role": "topic_recall"},
        ],
        "core_keywords": ["CLASSROOM BEHAVIOR"],
        "query_roles": {" Teacher Feedback ": "scope_precision", "OLD PHRASE": "scope_precision"},
        "scope_search_queries": ["classroom behavior", "teacher feedback"],
        "scope_query_roles": {"teacher feedback": "topic_recall", "survey": "scope_precision"},
        "keyword_batches": [
            {"type": "exact", "keywords": [
                "historical phrase", "classroom behavior", "behavior classroom", "survey", "teacher feedback",
            ]},
            {"type": "variant", "keywords": ["课堂行为分析"]},
        ],
        "searched_keywords": ["HISTORICAL PHRASE"],
        "start_year": 2020,
        "end_year": 2026,
        "max_papers": 6,
        "retrieval_target": 20,
    }

    search_node(state)

    assert keyword_search_calls == [
        ("classroom behavior", 2020, 2026, 9, ("arxiv", "openalex", "crossref")),
        ("课堂行为分析", 2020, 2026, 9, ("openalex", "crossref")),
    ]
    assert state["query_roles"] == {
        "teacher feedback": "scope_precision",
        "old phrase": "scope_precision",
        "classroom behavior": "scope_precision",
        "survey 近三年课堂行为分析": "topic_recall",
        "课堂行为分析": "topic_recall",
    }
    assert state["scope_query_roles"] == {
        **state["query_roles"],
        "classroom behavior": "topic_recall",
        "teacher feedback": "topic_recall",
        "survey": "scope_precision",
    }
    assert state["searched_keywords"] == ["HISTORICAL PHRASE", "classroom behavior", "课堂行为分析"]
    assert state["searched_query_windows"] == [
        "classroom behavior|2020|2026", "~behavior classroom|2020|2026",
        "课堂行为分析|2020|2026", "~课堂行为分析|2020|2026",
    ]
    assert [paper["paper_id"] for paper in state["candidate_papers"]] == [
        "fixture:classroom behavior", "fixture:课堂行为分析",
    ]
    assert [diag.source for diag in state["source_diagnostics"]] == ["arxiv", "openalex"]
    step = state["steps"][-1]
    assert step["status"] == "success"
    assert step["input_data"]["keywords"] == ["classroom behavior", "课堂行为分析"]
    assert step["output_data"]["dropped_malformed_keywords"] == ["survey (通用词，无区分力)"]
    assert step["output_data"]["dropped_redundant_keywords"] == ["behavior classroom"]
    assert step["output_data"]["anchor_promotion"] == "teacher feedback -> 课堂行为分析"


@pytest.mark.parametrize(
    ("kind", "has_candidate_routes", "expected_queries", "expected_limit"),
    [
        ("prewriting", False, ["Bayesian motor adaptation", "brain plasticity"], 2),
        ("route", True, ["Bayesian motor adaptation", "brain plasticity"], 2),
        ("route", False, ["ordinary motor adaptation"], 3),
    ],
)
def test_search_node_recovery_window_snapshot(
    monkeypatch, keyword_search_calls, kind, has_candidate_routes, expected_queries, expected_limit,
):
    from app.agent.nodes import search_node
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "default_search_sources", "openalex")
    previous_windows = [
        "TEACHER FEEDBACK|2022|2026", "~human memory visual|2022|2026",
        "brain plasticity|2017|2021",
    ]
    state = {
        "topic": "motor learning",
        "keywords": ["ordinary motor adaptation"],
        "start_year": 2017,
        "end_year": 0,
        "incremental_search_window": {"start_year": "2022", "end_year": 0},
        "searched_keywords": ["brain plasticity"],
        "searched_query_windows": list(previous_windows),
        "pending_evidence_recovery": {
            "kind": kind,
            "decision": {"queries": [
                "Bayesian motor adaptation", "teacher feedback", "memory human visual", "brain plasticity",
            ]},
        },
        "metadata_recovery": {"status": "searching", "candidate_limit": 5},
        "incremental_search_new_candidates": 2,
        "max_papers": 8,
        "retrieval_target": 0,
    }
    if has_candidate_routes:
        state["candidate_routes"] = []

    search_node(state)

    assert keyword_search_calls == [
        (query, 2022, 2026, expected_limit, ("openalex",)) for query in expected_queries
    ]
    assert state["searched_query_windows"] == previous_windows + (
        [
            "bayesian motor adaptation|2022|2026", "~adaptation bayesian motor|2022|2026",
            "brain plasticity|2022|2026", "~brain plasticity|2022|2026",
        ] if len(expected_queries) == 2 else [
            "ordinary motor adaptation|2022|2026", "~adaptation motor ordinary|2022|2026",
        ]
    )
    assert state["last_search_new_results"] == len(expected_queries)
    assert state["incremental_search_new_candidates"] == 2 + len(expected_queries)
    assert state["steps"][-1]["input_data"]["keywords"] == expected_queries


def test_search_node_promoted_anchor_does_not_reopen_completed_window(monkeypatch, keyword_search_calls):
    from app.agent.nodes import search_node
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_search_keywords", 1)
    state = {
        "topic": "课堂行为分析",
        # 两层时间前缀会在关键词进入候选池和锚点提升时依次剥掉。
        "keywords": ["teacher feedback", "最近最新课堂行为分析"],
        "keyword_batches": [{"type": "exact", "keywords": ["teacher feedback"]}],
        "start_year": 2022,
        "end_year": 2026,
        "max_papers": 6,
        "retrieval_target": 20,
        "searched_query_windows": ["~课堂行为分析|2022|2026"],
        "candidate_papers": [{"paper_id": "prior", "title": "Prior result", "source": "openalex"}],
    }

    search_node(state)

    assert keyword_search_calls == []
    assert state["searched_query_windows"] == ["~课堂行为分析|2022|2026"]
    assert state["last_search_new_results"] == 0
    step = state["steps"][-1]
    assert step["status"] == "success"
    assert step["input_data"]["keywords"] == []
    assert step["output_data"]["anchor_promotion"] == "teacher feedback -> 课堂行为分析"


def _make_paper(**kwargs) -> PaperMetadata:
    """构造测试用 PaperMetadata。"""
    defaults = dict(
        paper_id="test:1",
        title="Test Paper",
        authors=["Author A"],
        year=2023,
        venue="CVPR",
        abstract="Test abstract",
        doi="10.1000/test",
        arxiv_id=None,
        url="https://example.com",
        pdf_url=None,
        citation_count=None,
        source="test",
    )
    defaults.update(kwargs)
    return PaperMetadata(**defaults)


class TestMergeSearchResults:
    """搜索结果合并测试。"""

    def test_deduplicate_by_doi(self):
        """相同 DOI 应去重。"""
        papers = [
            _make_paper(paper_id="a:1", doi="10.1000/same"),
            _make_paper(paper_id="a:2", doi="10.1000/same"),
        ]
        result = merge_search_results(papers)
        assert len(result) == 1

    def test_merge_complementary_info(self):
        """合并应补全缺失信息。"""
        papers = [
            _make_paper(paper_id="a:1", doi="10.1000/same", abstract=""),
            _make_paper(paper_id="a:2", doi="10.1000/same", abstract="Real abstract"),
        ]
        result = merge_search_results(papers)
        assert len(result) == 1

    def test_empty_input(self):
        assert merge_search_results([]) == []


def test_year_filter_is_strict_unless_unknown_years_are_explicitly_retained():
    papers = [
        _make_paper(paper_id="known", year=2020),
        _make_paper(paper_id="unknown", year=None),
        _make_paper(paper_id="old", year=2010),
    ]

    assert [paper.paper_id for paper in filter_by_year(papers, 2018, 2024)] == ["known"]
    assert [
        paper.paper_id
        for paper in filter_by_year(papers, 2018, 2024, retain_unknown=True)
    ] == ["known", "unknown"]


def test_source_filter_routes_by_query_language():
    configured = ["crossref", "arxiv", "semantic_scholar", "openalex", "cnki"]
    # 英文查询：CNKI 不参与
    assert select_sources_by_language("evidence synthesis", configured) == configured[:-1]
    # 中文查询：arXiv/Semantic Scholar 不参与，CNKI 参与
    assert select_sources_by_language("证据综合", configured) == [
        "crossref", "openalex", "cnki",
    ]


def test_diagnostic_outcomes_distinguish_empty_and_failures():
    from app.tools.search_papers import _classify_search_exception, _diagnostic_for_outcome
    import requests

    assert _diagnostic_for_outcome("openalex", "success_empty").status == "empty"
    assert _diagnostic_for_outcome("openalex", "success_empty").outcome == "success_empty"
    assert _diagnostic_for_outcome("openalex", "query_not_adapted").status == "skipped"
    assert _classify_search_exception(requests.Timeout("timed out")) == ("timeout", "TIMEOUT")
    assert _classify_search_exception(RuntimeError("HTTP 429 Retry-After: 2"))[0] == "rate_limited"
    assert _classify_search_exception(RuntimeError("HTTP 401 unauthorized"))[0] == "authentication_failed"


def test_merge_search_results_does_not_mutate_source_models():
    incomplete = _make_paper(paper_id="a", doi="10.1/same", abstract="")
    complete = _make_paper(paper_id="b", doi="10.1/same", abstract="complete")
    merge_search_results([incomplete, complete])
    assert incomplete.abstract == ""


@patch("app.tools.search_papers._search_arxiv")
@patch("app.tools.search_papers._search_semantic_scholar")
@patch("app.tools.search_papers._search_cnki")
def test_language_guards_skip_incompatible_sources_with_diagnostics(
    mock_cnki, mock_s2, mock_arxiv, monkeypatch
):
    """arXiv/Semantic Scholar 不接收中文检索式，CNKI 不接收英文检索式。"""
    from app.core.config import get_settings
    monkeypatch.setattr(get_settings().cnki, "enabled", True)
    mock_arxiv.return_value = []
    mock_s2.return_value = []
    mock_cnki.return_value = []

    diags: list = []
    search_papers(
        query="少样本动作识别", start_year=2022, end_year=2026,
        max_results=10, sources=["arxiv", "semantic_scholar", "cnki"],
        diagnostics=diags, enable_dual_channel=False,
    )
    assert mock_arxiv.call_count == 0
    assert mock_s2.call_count == 0
    assert mock_cnki.call_count == 1
    skipped = [d for d in diags if d.status == "skipped"]
    assert [d.source for d in skipped] == ["arxiv", "semantic_scholar"]
    assert all(d.error_code == "INCOMPATIBLE_QUERY_LANGUAGE" for d in skipped)

    diags = []
    search_papers(
        query="few-shot action recognition", start_year=2022, end_year=2026,
        max_results=10, sources=["arxiv", "cnki"],
        diagnostics=diags, enable_dual_channel=False,
    )
    assert mock_cnki.call_count == 1  # 英文查询未再次触发 CNKI
    assert mock_arxiv.call_count == 1
    skipped = [d for d in diags if d.status == "skipped"]
    assert [d.source for d in skipped] == ["cnki"]


class TestSearchPapers:
    """搜索论文测试（mock）。"""

    @patch("app.tools.search_papers._search_arxiv")
    @patch("app.tools.search_papers._search_semantic_scholar")
    @patch("app.tools.search_papers._search_openalex")
    def test_search_all_sources(
        self, mock_ss, mock_s2, mock_arxiv
    ):
        """测试多源检索入口（不同 paper_id 的论文应全部保留）。"""
        mock_arxiv.return_value = [_make_paper(paper_id="arxiv:1", doi=None)]
        mock_s2.return_value = [_make_paper(paper_id="s2:1", doi=None)]
        mock_ss.return_value = [_make_paper(paper_id="openalex:1", doi=None)]

        result = search_papers(
            query="test", start_year=2020, end_year=2025,
            max_results=10, sources=["arxiv", "semantic_scholar", "openalex"],
            enable_dual_channel=False,
        )
        assert len(result) == 3

    @patch("app.tools.search_papers._search_arxiv")
    def test_search_handles_client_failure(self, mock_fn):
        """单个数据源失败不应中断整体检索。"""
        mock_fn.side_effect = RuntimeError("API down")

        result = search_papers(
            query="test", start_year=2020, end_year=2025,
            max_results=10, sources=["arxiv"],
            enable_dual_channel=False,
        )
        assert result == []
