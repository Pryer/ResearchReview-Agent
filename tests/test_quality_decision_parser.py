"""质量决策选项词表优先级、解析同源性与处理器窄接口回归测试。"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services.quality_decision_handlers import (
    QualityDecisionContext,
    handle_quality_decision_stop,
    handle_unparseable_quality_decision,
)
from app.services.quality_decision_parser import (
    QUALITY_DECISION_OPTIONS,
    QUALITY_DECISION_ORDER,
    build_quality_clarification,
    extract_paper_count,
    extract_years,
    parse_quality_decision,
    quality_option_label,
)


def test_quality_decision_order_is_bijection_and_locks_priority():
    """遍历顺序即匹配优先级：保守重写必须严格排在最佳可用草稿之前。"""
    assert set(QUALITY_DECISION_ORDER) == set(QUALITY_DECISION_OPTIONS)
    assert len(QUALITY_DECISION_ORDER) == len(QUALITY_DECISION_OPTIONS)
    assert QUALITY_DECISION_ORDER[0] == "stop"
    assert QUALITY_DECISION_ORDER.index(
        "conservative_rewrite"
    ) < QUALITY_DECISION_ORDER.index("best_effort_draft")
    assert QUALITY_DECISION_ORDER == (
        "stop",
        "conservative_rewrite",
        "accept_available",
        "expand_time_range",
        "include_more_types",
        "repair_taxonomy",
        "broaden_scope",
        "retry_search",
        "keep_searching",
        "best_effort_draft",
    )


@pytest.mark.parametrize("option_id", QUALITY_DECISION_ORDER)
def test_every_option_label_round_trips_to_declared_action(option_id):
    """词表里每个展示给用户的选项原文都能被解析回对应的预期动作。"""
    expected_action, label, _pattern = QUALITY_DECISION_OPTIONS[option_id]
    assert quality_option_label(option_id) == label
    clarification = {
        "phase": "post_generation",
        "available": 7,
        "blocking_issues": [{"code": "minimum_cited_references_not_met"}],
    }
    parsed = parse_quality_decision(label, clarification)
    assert parsed is not None
    assert parsed["action"] == expected_action


def test_conservative_rewrite_is_not_swallowed_by_force_generate():
    """回归锁：'基于现有证据保守重写' 在 post_generation 下必须映射为 regenerate_existing。"""
    clarification = {"phase": "post_generation", "available": 6, "blocking_issues": []}
    parsed = parse_quality_decision("基于现有证据保守重写", clarification)
    assert parsed == {"action": "regenerate_existing", "available": 6}


def test_negated_stop_does_not_trigger_stop_while_explicit_stop_does():
    clarification = {"phase": "pre_generation", "available": 3, "blocking_issues": []}
    assert parse_quality_decision("不要取消，请继续补充检索", clarification) == {
        "action": "retry_search"
    }
    assert parse_quality_decision("别停止，放宽主题范围", clarification) == {
        "action": "broaden_scope"
    }
    assert parse_quality_decision("不想做了", clarification) == {"action": "stop"}


def test_extract_years_and_paper_count():
    assert extract_years("扩大到近 8 年") == 8
    assert extract_years("放宽到近七年") == 7
    assert extract_years("扩大时间范围") == 5
    assert extract_paper_count("接受当前 12 篇") == 12
    assert extract_paper_count("接受当前篇数") is None


def test_build_quality_clarification_emits_parseable_options():
    result = {
        "quality_gate": {
            "passed": False,
            "phase": "post_generation",
            "blocking_issues": [
                {
                    "code": "minimum_cited_references_not_met",
                    "requested": 10,
                    "actual": 6,
                }
            ],
        },
        "paper_cards": [{"paper_id": f"p{i}"} for i in range(12)],
    }
    clarification = build_quality_clarification(result, original_query="RAG 综述")
    assert clarification is not None
    assert quality_option_label("conservative_rewrite") in clarification["question"]
    assert parse_quality_decision(
        quality_option_label("conservative_rewrite"), clarification
    ) == {"action": "regenerate_existing", "available": 6}


def test_quality_decision_handlers_accept_narrow_service_port_without_full_service():
    """处理器只依赖最小端口对象，无需实例化完整 ResearchConversationService。"""
    repo = MagicMock()
    db = MagicMock()
    stub_service = SimpleNamespace(
        db=db,
        repo=repo,
        llm=None,
        _retain_history=lambda history: list(history),
        _clarification_result=lambda sid, state, clar, q: {
            "session_id": sid,
            "status": "needs_clarification",
            "clarification": clar,
            "answer": q,
        },
    )

    stop_ctx = QualityDecisionContext(
        service=stub_service,
        session_id="s-stop",
        session={"original_query": "test"},
        state={},
        clarification={"kind": "quality_decision"},
        answer="结束本次任务",
        decision={"action": "stop"},
        history=[],
    )
    stop_res = handle_quality_decision_stop(stop_ctx)
    assert stop_res["status"] == "blocked"
    assert stop_res["termination_reason"] == "user_ended_unsatisfied_research"
    repo.save.assert_called_once()
    db.commit.assert_called_once()

    unparseable_ctx = QualityDecisionContext(
        service=stub_service,
        session_id="s-retry",
        session={"original_query": "test"},
        state={},
        clarification={"kind": "quality_decision", "turn_count": 1},
        answer="随便吧",
        decision={},
        history=[],
    )
    retry_res = handle_unparseable_quality_decision(unparseable_ctx)
    assert retry_res["status"] == "needs_clarification"
    assert retry_res["clarification"]["turn_count"] == 2
