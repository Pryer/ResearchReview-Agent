"""主题消歧与多轮研究会话测试。"""

from __future__ import annotations

import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agent.topic_disambiguation import (
    analyze_topic_ambiguity,
    build_scoped_query,
    reconcile_selected_scope_from_history,
    resolve_scope,
    resolve_scope_conversational,
)
from app.database.models import Base
from app.database.repositories import ResearchSessionRepository
from app.schemas.agent_schema import AgentRequest
from app.services.research_conversation_service import ResearchConversationService
from app.agent.query_rewrite import rewrite_research_query


class AmbiguousLLM:
    def complete(self, prompt: str, **kwargs) -> str:
        assert "结构化约束" in prompt
        return """
        {
          "ambiguous": true,
          "confidence": 0.93,
          "reason": "该主题在两个研究共同体中具有不同分析单位",
          "recommended_strategy": "ask_user",
          "default_scope_id": "scope_a",
          "question": "请选择研究范围",
          "scopes": [
            {
              "scope_id": "scope_a",
              "label": "范围甲",
              "description": "关注研究对象甲",
              "include_terms": ["概念甲"],
              "exclude_terms": ["概念乙"],
              "seed_queries": ["topic perspective a"]
            },
            {
              "scope_id": "scope_b",
              "label": "范围乙",
              "description": "关注研究对象乙",
              "include_terms": ["概念乙"],
              "exclude_terms": ["概念甲"],
              "seed_queries": ["topic perspective b"]
            }
          ]
        }
        """


def test_clarification_rewrite_uses_user_scope_without_candidate_exclusions(monkeypatch):
    class RewriteLLM(AmbiguousLLM):
        def complete(self, prompt: str, **kwargs) -> str:
            if kwargs.get("operation") == "research_query_rewrite":
                return json.dumps({"rewritten_query": (
                    "调研近三年教育技术视角下的课堂行为编码与分析论文，"
                    "生成研究背景和研究现状，最终引用不同论文不少于40篇"
                )}, ensure_ascii=False)
            if kwargs.get("operation") == "scope_answer_resolution":
                return json.dumps({"matched_scope_ids": ["scope_a"], "needs_clarification": False})
            return super().complete(prompt, **kwargs)

    db = _db_session()
    calls = []
    import app.agent.planner as planner
    from app.agent.nodes.planning import plan_node

    planned_queries = []
    original_build = planner.build_search_plan

    def capture_plan(query, *args, **kwargs):
        planned_queries.append(query)
        return original_build(query, *args, **kwargs)

    monkeypatch.setattr(planner, "build_search_plan", capture_plan)

    def runner(query, db=None, initial_state=None):
        calls.append((query, initial_state))
        planned_state = {**initial_state, "user_query": query, "steps": [], "errors": []}
        plan_node(planned_state, llm=None, current_year=2026)
        assert planned_state["required_reference_count"] == 40
        assert (planned_state["start_year"], planned_state["end_year"]) == (2024, 2026)
        assert planned_state["semantic_frame_source_query"] == query
        return {"answer": "完成", "steps": [], "references": [], "paper_cards": [],
                "clusters": [], "errors": []}

    service = ResearchConversationService(db, llm=RewriteLLM(), agent_runner=runner)
    original = "调研近三年课堂行为分析论文，并生成研究背景和研究现状，引用论文不少于40篇"
    service.handle(AgentRequest(user_query=original, session_id="rewrite-free-answer"))
    service.handle(AgentRequest(
        user_query="教育技术视角下的课堂行为编码与分析",
        clarification_answer="教育技术视角下的课堂行为编码与分析",
        session_id="rewrite-free-answer",
    ))
    query, state = calls[0]
    assert "教育技术视角下的课堂行为编码与分析" in query
    assert "不少于40篇" in query
    assert state["semantic_frame_source_query"] == query
    assert state["research_query_rewrite"]["source"] == "llm_validated"
    constraints = state["research_query_rewrite"]["preserved_constraints"]
    assert any(item["field"] == "required_reference_count" and item["value"] == 40
               and item["source_turn"] == "original" for item in constraints)
    assert state["selected_scope"]["exclude_terms"] == []
    assert "自动识别" not in query
    assert planned_queries == [query]


def test_rewrite_rejects_dropped_reference_requirement():
    class InvalidRewrite:
        def complete(self, prompt, **kwargs):
            return '{"rewritten_query":"调研教育技术课堂行为编码论文"}'

    result = rewrite_research_query(
        "调研近三年课堂行为论文，引用不少于40篇，生成研究背景和研究现状",
        "你侧重什么？", "课堂行为编码", llm=InvalidRewrite(),
    )
    assert result["source"] == "conservative_merge"
    assert "40篇" in result["rewritten_query"]


def test_rewrite_rejects_candidate_exclusion_inserted_by_model():
    class ExtraExclusion:
        def complete(self, prompt, **kwargs):
            return json.dumps({"rewritten_query": (
                "调研近三年课堂行为编码论文，引用不少于40篇，"
                "生成研究背景和研究现状；排除课堂观察研究"
            )}, ensure_ascii=False)

    result = rewrite_research_query(
        "调研近三年课堂行为论文，引用不少于40篇，生成研究背景和研究现状",
        "研究视角？", "课堂行为编码", llm=ExtraExclusion(),
    )
    assert result["source"] == "conservative_merge"
    assert "排除课堂观察" not in result["rewritten_query"]


def test_latest_explicit_reference_revision_replaces_previous_count():
    class RevisedCount:
        def complete(self, prompt, **kwargs):
            return json.dumps({"rewritten_query": (
                "调研近三年课堂行为编码论文，生成研究背景和研究现状，"
                "最终引用不同论文不少于50篇"
            )}, ensure_ascii=False)

    result = rewrite_research_query(
        "调研近三年课堂行为论文，生成研究背景和研究现状，引用不少于40篇",
        "还需要修改什么？", "改为引用不少于50篇，聚焦课堂行为编码", llm=RevisedCount(),
    )
    assert result["source"] == "llm_validated"
    assert "50篇" in result["rewritten_query"]
    assert "40篇" not in result["rewritten_query"]
    assert any(item["field"] == "required_reference_count" and item["value"] == 50
               and item["source_turn"] == "clarification"
               for item in result["preserved_constraints"])


def test_rewrite_preserves_hard_constraint_from_intermediate_clarification():
    class IntermediateRevision:
        def complete(self, prompt, **kwargs):
            return json.dumps({"rewritten_query": (
                "调研近三年教育技术课堂行为编码论文，生成研究背景和研究现状，"
                "最终引用不同论文不少于50篇"
            )}, ensure_ascii=False)

    result = rewrite_research_query(
        "调研近三年课堂行为论文，生成研究背景和研究现状，引用不少于40篇",
        "请确认研究视角？", "教育技术视角下的课堂行为编码与分析",
        prior_answers=["引用要求改为不少于50篇"], llm=IntermediateRevision(),
    )
    assert result["source"] == "llm_validated"
    assert "50篇" in result["rewritten_query"]
    assert any(item["field"] == "required_reference_count" and item["value"] == 50
               and item["source_turn"] == "clarification_1"
               for item in result["preserved_constraints"])


def test_invalid_rewrite_cannot_fall_back_to_conflicting_old_count():
    class DroppedRevision:
        def complete(self, prompt, **kwargs):
            return '{"rewritten_query":"调研课堂行为编码论文，引用不少于40篇"}'

    import pytest
    with pytest.raises(ValueError, match="最新用户硬约束"):
        rewrite_research_query(
            "调研课堂行为论文，引用不少于40篇",
            "是否修改篇数？", "改为引用不少于50篇",
            llm=DroppedRevision(),
        )


def test_scope_answer_can_introduce_a_new_user_scope():
    class NewScopeLLM:
        def complete(self, prompt, **kwargs):
            return json.dumps({
                "matched_scope_ids": [], "custom_scope": "供应链韧性视角下的组织决策",
                "needs_clarification": False, "question": None,
            }, ensure_ascii=False)

    clarification = {"question": "选择研究范围", "scopes": [
        {"scope_id": "technical", "label": "算法检测", "exclude_terms": ["组织决策"]},
    ]}
    resolved = resolve_scope_conversational(
        clarification, "供应链韧性视角下的组织决策", llm=NewScopeLLM(),
    )
    assert resolved["selected_scope"]["scope_id"] == "user_clarification"
    assert resolved["selected_scope"]["exclude_terms"] == []


class ConversationalScopeLLM:
    def complete(self, prompt: str, **kwargs) -> str:
        if "结构化约束" in prompt:
            return """
            {
              "ambiguous": true,
              "confidence": 0.96,
              "reason": "技术识别与教育解释使用不同语料",
              "recommended_strategy": "ask_user",
              "default_scope_id": "technical",
              "question": "你希望课堂行为分析偏向技术识别、教育研究，还是二者结合的交叉分析？",
              "scopes": [
                {
                  "scope_id": "technical",
                  "label": "技术识别",
                  "description": "使用视觉或多模态算法识别课堂行为",
                  "include_terms": ["行为识别", "计算机视觉"],
                  "exclude_terms": ["纯课堂话语分析"],
                  "seed_queries": ["classroom behavior recognition"]
                },
                {
                  "scope_id": "education",
                  "label": "教育研究",
                  "description": "研究课堂观察、互动与教学行为",
                  "include_terms": ["课堂观察", "师生互动"],
                  "exclude_terms": ["纯算法检测"],
                  "seed_queries": ["classroom interaction analysis"]
                },
                {
                  "scope_id": "interdisciplinary",
                  "label": "技术与教育交叉",
                  "description": "以教育构念定义任务并用技术自动分析",
                  "include_terms": ["多模态学习分析", "自动行为编码"],
                  "exclude_terms": [],
                  "seed_queries": ["technology assisted classroom behavior analysis"]
                }
              ]
            }
            """
        if "用户回答：我还没想好" in prompt:
            return """
            {"matched_scope_ids": [], "needs_clarification": true,
             "question": "你更希望论文重点回答如何自动识别行为，还是这些行为如何影响教学？",
             "reason": "回答未提供范围信息"}
            """
        if any(term in prompt for term in ("自动编码", "教育学分析", "S-T", "滞后")):
            return """
            {"matched_scope_ids": ["interdisciplinary"], "needs_clarification": false,
             "question": null, "reason": "回答同时包含技术处理和下游解释"}
            """
        return """
        {"matched_scope_ids": ["technical"], "needs_clarification": false,
         "question": null, "reason": "用户提到摄像头和动作识别"}
        """


class ScopeSelectionLLM:
    def __init__(self, scope_id: str):
        self.scope_id = scope_id

    def complete(self, prompt: str, **kwargs) -> str:
        return json.dumps({
            "matched_scope_ids": [self.scope_id],
            "needs_clarification": False,
            "question": None,
            "reason": "测试中的回答与该候选范围最匹配",
        }, ensure_ascii=False)


class PipelineConversationLLM:
    """为会话编排提供动态语义与范围响应，避免单元测试访问真实 API。"""

    def complete(self, prompt: str, **kwargs) -> str:
        operation = str(kwargs.get("operation") or "")
        if operation == "research_semantic_parsing":
            if "S-T分析法" not in prompt:
                return json.dumps({
                    "canonical_topic": "课堂行为分析",
                    "application_domains": [], "research_objects": [], "methods": [],
                    "research_actions": [], "analysis_targets": [],
                    "terminal_goal": {"type": "unspecified"},
                    "clarification_needed": True,
                    "scope_ambiguities": ["技术识别与教育解释范围未确定"],
                    "confidence": {"overall": 0.6},
                }, ensure_ascii=False)
            return json.dumps({
                "canonical_topic": "课堂行为分析",
                "application_domains": [{
                    "id": "education", "label": "education", "surface_text": "课堂",
                    "explicit": True, "confidence": 0.95,
                }],
                "research_objects": [{
                    "id": "teacher_student_behavior", "label": "teacher-student behavior",
                    "surface_text": "教师和学生行为", "explicit": True, "confidence": 0.95,
                }],
                "methods": [
                    {"id": "action_recognition", "label": "action recognition", "surface_text": "自动识别", "category": "technical", "role": "intermediate_step", "explicit": True, "confidence": 0.95},
                    {"id": "st_analysis", "label": "S-T analysis", "surface_text": "S-T分析法", "category": "analytical", "explicit": True, "confidence": 0.95},
                    {"id": "lag_sequential_analysis", "label": "lag sequential analysis", "surface_text": "滞后序列分析法", "category": "analytical", "explicit": True, "confidence": 0.95},
                ],
                "research_actions": [{
                    "id": "automatic_behavior_coding", "label": "automatic behavior coding",
                    "surface_text": "自动行为编码", "explicit": True, "confidence": 0.95,
                }],
                "analysis_targets": [{
                    "id": "teaching_structure_and_interaction", "label": "teaching structure and interaction",
                    "surface_text": "教学结构与师生互动", "explicit": True, "confidence": 0.95,
                }],
                "terminal_goal": {"type": "domain_analysis", "target": "teaching_structure_and_interaction"},
                "task_chain": ["behavior_recognition", "automatic_behavior_coding", "st_or_lag_sequential_analysis", "teaching_structure_and_interaction_interpretation"],
                "required_focuses": ["教师与学生行为自动识别", "自动行为编码", "S-T分析法或滞后序列分析法", "教学结构与师生互动解释"],
                "confidence": {"overall": 0.95},
            }, ensure_ascii=False)
        if operation == "topic_disambiguation":
            return ConversationalScopeLLM().complete(prompt, **kwargs)
        if operation == "scope_answer_resolution":
            return ScopeSelectionLLM("interdisciplinary").complete(prompt, **kwargs)
        return '{"intent":"generate_review","confidence":0.95,"reason":"研究请求"}'


class ClearTopicLLM:
    def __init__(self):
        self.called = False

    def complete(self, prompt: str, **kwargs) -> str:
        self.called = True
        return """
        {
          "ambiguous": false,
          "confidence": 0.96,
          "reason": "这是边界明确的标准动作识别任务",
          "recommended_strategy": "single_scope",
          "default_scope_id": null,
          "question": null,
          "scopes": []
        }
        """


def _db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_ambiguity_analysis_preserves_hard_research_constraints():
    result = analyze_topic_ambiguity(
        "调研近三年课堂行为分析论文，引用不少于40篇，并生成研究背景和研究现状",
        llm=AmbiguousLLM(),
        current_year=2026,
    )

    request = result["research_request"]
    assert result["needs_clarification"] is True
    assert (request["start_year"], request["end_year"]) == (2024, 2026)
    assert request["required_reference_count"] == 40
    assert request["requested_sections"] == ["background", "research_status"]


def test_clear_bare_research_topic_is_analyzed_without_clarification():
    llm = ClearTopicLLM()
    result = analyze_topic_ambiguity(
        "few-shot action recognition",
        llm=llm,
        current_year=2026,
    )
    assert llm.called is True
    assert result["research_request"]["task_type"] == "generate_review"
    assert result["needs_clarification"] is False


def test_no_llm_does_not_fabricate_scope_options():
    result = analyze_topic_ambiguity(
        "调研近三年课堂行为分析论文，并生成研究背景和研究现状",
        llm=None,
        current_year=2026,
    )

    assert result["needs_clarification"] is False
    assert result["ambiguity"]["recommended_strategy"] == "single_scope"
    assert result["ambiguity"]["scopes"] == []


def test_llm_resolves_technology_assisted_domain_answer():
    clarification = analyze_topic_ambiguity(
        "调研近三年课堂行为分析论文",
        llm=ConversationalScopeLLM(),
        current_year=2026,
    )["ambiguity"]
    result = resolve_scope_conversational(
        clarification,
        "基于人工智能技术自动识别行为并自动编码，然后基于教育学分析编码结果",
        llm=ConversationalScopeLLM(),
    )

    assert result["needs_clarification"] is False
    assert result["selected_scope"]["scope_id"] == "interdisciplinary"


def test_llm_treats_st_and_lag_analysis_as_cross_domain_goal():
    clarification = analyze_topic_ambiguity(
        "调研近三年课堂行为分析论文",
        llm=ConversationalScopeLLM(),
        current_year=2026,
    )["ambiguity"]
    result = resolve_scope_conversational(
        clarification,
        "先用人工智能自动识别和行为编码，然后用S-T分析法或滞后分析法进行分析",
        llm=ConversationalScopeLLM(),
    )

    assert result["needs_clarification"] is False
    assert result["selected_scope"]["scope_id"] == "interdisciplinary"
    assert "自动行为编码" in result["selected_scope"]["include_terms"]


def test_saved_technical_scope_is_reconciled_from_original_clarification_answer():
    clarification = analyze_topic_ambiguity(
        "调研近三年课堂行为分析论文",
        llm=ConversationalScopeLLM(),
        current_year=2026,
    )["ambiguity"]
    repaired = reconcile_selected_scope_from_history(
        {"scope_id": "automatic_recognition", "label": "人工智能自动识别"},
        clarification["scopes"],
        [{
            "role": "user",
            "type": "clarification_answer",
            "content": "先自动识别和编码，再使用S-T分析法或滞后分析法",
        }],
    )

    assert repaired["scope_id"] == "interdisciplinary"


def test_mixed_answer_does_not_choose_first_scope_when_all_modes_are_mislabeled():
    clarification = {
        "question": "请选择技术路线",
        "scopes": [
            {
                "scope_id": "vision_based",
                "label": "基于计算机视觉的课堂行为分析",
                "description": "利用视频识别课堂动作",
                "include_terms": ["动作识别"],
                "exclude_terms": ["课堂观察"],
                "seed_queries": ["classroom action recognition"],
                "research_mode": "mixed",
            },
            {
                "scope_id": "educational_data_mining",
                "label": "基于教育数据挖掘的课堂行为分析",
                "description": "利用日志分析学习效果",
                "include_terms": ["学习分析"],
                "exclude_terms": ["视频"],
                "seed_queries": ["learning analytics"],
                "research_mode": "mixed",
            },
            {
                "scope_id": "comprehensive",
                "label": "涵盖所有技术路线",
                "description": "综合计算机视觉、多模态和日志挖掘",
                "include_terms": ["课堂行为分析"],
                "exclude_terms": [],
                "seed_queries": ["classroom behavior analysis"],
                "research_mode": "mixed",
            },
        ],
    }

    result = resolve_scope_conversational(
        clarification,
        "先基于人工智能技术进行动作识别和编码，然后基于教育学进行分析，偏教育",
        llm=ScopeSelectionLLM("comprehensive"),
    )

    selected = result["selected_scope"]
    assert selected["scope_id"] == "comprehensive"
    assert "课堂行为分析" in selected["include_terms"]
    assert selected["exclude_terms"] == []


def test_mixed_pipeline_selects_cross_scope_instead_of_pure_education_scope():
    clarification = {
        "scopes": [
            {
                "scope_id": "education_focused",
                "label": "教育视角",
                "description": "基于教育学和课堂观察研究师生互动",
                "include_terms": ["课堂互动", "学生参与"],
                "exclude_terms": ["计算机视觉", "动作识别"],
                "seed_queries": ["classroom interaction"],
                "research_mode": "mixed",
            },
            {
                "scope_id": "technology_focused",
                "label": "技术视角",
                "description": "利用计算机视觉自动识别课堂行为并评价算法性能",
                "include_terms": ["动作识别", "计算机视觉"],
                "exclude_terms": ["师生互动"],
                "seed_queries": ["classroom action recognition"],
                "research_mode": "mixed",
            },
            {
                "scope_id": "cross_disciplinary",
                "label": "跨学科综合",
                "description": "以自动化行为识别衔接教育理论、教学结构和师生互动分析",
                "include_terms": ["行为识别", "师生互动", "教学结构"],
                "exclude_terms": [],
                "seed_queries": ["automatic behavior recognition educational analysis"],
                "research_mode": "mixed",
            },
        ]
    }
    result = resolve_scope_conversational(
        clarification,
        "先用人工智能自动识别和编码，再采用S-T或滞后序列分析法进行分析",
        llm=ScopeSelectionLLM("cross_disciplinary"),
    )

    assert result["selected_scope"]["scope_id"] == "cross_disciplinary"
    assert result["selected_scope"]["exclude_terms"] == []


def test_scope_resolution_accepts_id_number_and_label():
    clarification = analyze_topic_ambiguity(
        "调研近三年课堂行为分析论文",
        llm=AmbiguousLLM(),
        current_year=2026,
    )["ambiguity"]

    assert resolve_scope(clarification, "scope_b")["label"] == "范围乙"
    assert resolve_scope(clarification, "2")["scope_id"] == "scope_b"
    assert resolve_scope(clarification, "范围甲")["scope_id"] == "scope_a"
    scoped = build_scoped_query("原始请求", resolve_scope(clarification, "scope_a"))
    assert "原始请求" in scoped
    assert "优先纳入：概念甲" in scoped
    assert "排除相邻含义：概念乙" in scoped


def test_conversational_scope_resolution_understands_semantic_answer():
    clarification = analyze_topic_ambiguity(
        "调研课堂行为分析论文",
        llm=ConversationalScopeLLM(),
        current_year=2026,
    )["ambiguity"]
    result = resolve_scope_conversational(
        clarification,
        "我主要想研究怎么通过摄像头自动识别学生动作",
        llm=ConversationalScopeLLM(),
    )
    assert result["needs_clarification"] is False
    assert result["selected_scope"]["scope_id"] == "technical"


def test_research_session_repository_round_trip():
    db = _db_session()
    repo = ResearchSessionRepository(db)
    repo.save(
        session_id="session-1",
        status="needs_clarification",
        original_query="原始请求",
        state={"required_reference_count": 40},
        clarification={"question": "请选择"},
    )
    db.commit()

    saved = repo.get("session-1")
    assert saved["status"] == "needs_clarification"
    assert saved["state"]["required_reference_count"] == 40
    assert saved["clarification"]["question"] == "请选择"


def test_conversation_service_resumes_original_request_after_scope_selection():
    db = _db_session()
    calls = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append({"query": query, "state": initial_state})
        return {
            "answer": "完成",
            "intent": "generate_review",
            "topic": "课堂行为分析",
            "steps": [],
            "references": [],
            "paper_cards": [],
            "clusters": [],
            "errors": [],
        }

    service = ResearchConversationService(
        db,
        llm=AmbiguousLLM(),
        agent_runner=fake_runner,
    )
    first = service.handle(
        AgentRequest(
            user_query="调研近三年课堂行为分析论文，引用不少于40篇，并生成研究背景和研究现状",
            session_id="session-2",
        )
    )

    assert first["status"] == "needs_clarification"
    assert calls == []

    resumed = service.handle(
        AgentRequest(
            user_query="范围甲",
            session_id="session-2",
            clarification_answer="scope_a",
        )
    )

    assert resumed["status"] == "completed"
    assert len(calls) == 1
    assert "调研近三年课堂行为分析" in calls[0]["query"]
    assert "范围甲" in calls[0]["query"]
    assert "概念乙" not in calls[0]["query"]
    assert calls[0]["state"]["research_request"]["required_reference_count"] == 40
    assert calls[0]["state"]["selected_scope"]["scope_id"] == "scope_a"
    assert ResearchSessionRepository(db).get("session-2")["status"] == "completed"


def test_waiting_session_treats_next_message_as_clarification_without_flag():
    db = _db_session()
    calls = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append(initial_state)
        return {
            "answer": "完成",
            "intent": "generate_review",
            "topic": "课堂行为分析",
            "steps": [],
            "references": [],
            "paper_cards": [],
            "clusters": [],
            "errors": [],
        }

    service = ResearchConversationService(db, llm=AmbiguousLLM(), agent_runner=fake_runner)
    first = service.handle(AgentRequest(
        user_query="调研近三年课堂行为分析论文，引用不少于40篇",
        session_id="implicit-clarification",
    ))
    assert first["status"] == "needs_clarification"

    resumed = service.handle(AgentRequest(
        user_query="scope_a",
        session_id="implicit-clarification",
    ))

    assert resumed["status"] == "completed"
    assert len(calls) == 1
    assert calls[0]["selected_scope"]["scope_id"] == "scope_a"


def test_new_turn_reuses_one_session_and_preserves_conversation_history():
    db = _db_session()
    calls = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append(initial_state)
        return {
            "answer": "完成",
            "intent": "generate_review",
            "topic": "课堂行为分析",
            "steps": [],
            "references": [],
            "paper_cards": [],
            "clusters": [],
            "errors": [],
        }

    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=fake_runner)
    first = service.handle(AgentRequest(
        user_query="基于YOLO的课堂行为识别论文",
        session_id="one-conversation",
    ))
    assert first["status"] == "completed"

    second = service.handle(AgentRequest(
        user_query="继续调研师生互动序列分析",
        session_id="one-conversation",
    ))
    assert second["status"] == "completed"
    assert len(calls) == 2
    history = calls[1]["conversation_history"]
    assert [item["content"] for item in history if item["role"] == "user"] == [
        "基于YOLO的课堂行为识别论文",
        "继续调研师生互动序列分析",
    ]
    assert ResearchSessionRepository(db).get("one-conversation")["original_query"] == (
        "继续调研师生互动序列分析"
    )


def test_new_completed_session_research_gets_fresh_rounds_but_keeps_paid_usage():
    from app.agent.execution_budget import budget_scope
    db = _db_session()
    seen = []
    def runner(query, db=None, initial_state=None):
        with budget_scope(initial_state):
            ledger = initial_state['agent_execution_budget']
            seen.append(dict(ledger))
            ledger.update(decision_rounds=96, retrieval_used=64, recovery_used=10,
                          actions_reserved=64, llm_tokens=123, llm_requests=9, elapsed_seconds=99999)
            return {'answer': 'done', 'intent': 'generate_review', 'topic': query,
                    'steps': [], 'references': [], 'paper_cards': [], 'clusters': [], 'errors': [],
                    'research_state': initial_state}
    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=runner)
    service.handle(AgentRequest(user_query='基于YOLO的课堂行为识别论文', session_id='fresh-budget'))
    service.handle(AgentRequest(user_query='继续调研师生互动序列分析', session_id='fresh-budget'))
    assert len(seen) == 2
    assert seen[1]['decision_rounds'] == seen[1]['retrieval_used'] == seen[1]['recovery_used'] == 0
    assert seen[1]['actions_reserved'] == 0
    assert seen[1]['llm_tokens'] == 123 and seen[1]['llm_requests'] == 9
    assert seen[1]['research_generation'] == 1
    assert seen[1]['prior_task_usage']['decision_rounds'] == 96


def test_fresh_same_topic_increments_operation_sequence_exactly_once():
    from app.agent.execution_budget import research_budget
    db = _db_session()
    seen = []
    @research_budget
    def runner(query, initial_state=None):
        seen.append(initial_state['user_operation_sequence'])
        return {'answer': 'done', 'intent': 'generate_review', 'topic': query,
                'steps': [], 'references': [], 'paper_cards': [], 'clusters': [], 'errors': [],
                'research_state': initial_state}
    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=runner)
    for _ in range(2):
        service.handle(AgentRequest(user_query='基于YOLO的课堂行为识别论文', session_id='same-topic'))
    assert seen == [1, 2]


def test_clarification_methods_are_preserved_in_resumed_semantic_frame():
    db = _db_session()
    calls = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append({"query": query, "state": initial_state})
        return {
            "answer": "完成", "intent": "generate_review", "topic": "课堂行为分析",
            "steps": [], "references": [], "paper_cards": [], "clusters": [], "errors": [],
        }

    service = ResearchConversationService(
        db, llm=PipelineConversationLLM(), agent_runner=fake_runner
    )
    first = service.handle(AgentRequest(
        user_query="调研近三年课堂行为分析论文，并生成研究背景和研究现状",
        session_id="preserve-methods",
    ))
    assert first["status"] == "needs_clarification"

    answer = "先自动识别教师和学生行为并自动行为编码，再用S-T分析法或滞后序列分析法解释教学结构与师生互动"
    service.handle(AgentRequest(
        user_query=answer,
        session_id="preserve-methods",
        clarification_answer=answer,
    ))

    assert answer in calls[0]["query"]
    frame = calls[0]["state"]["research_semantic_frame"]
    assert {item["id"] for item in frame["methods"]} >= {
        "st_analysis", "lag_sequential_analysis",
    }
    assert frame["task_chain"][-2:] == [
        "st_or_lag_sequential_analysis",
        "teaching_structure_and_interaction_interpretation",
    ]


def test_conversation_service_keeps_asking_one_question_until_scope_is_clear():
    db = _db_session()
    calls = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append(query)
        return {
            "answer": "完成", "intent": "generate_review", "topic": "课堂行为分析",
            "steps": [], "references": [], "paper_cards": [], "clusters": [], "errors": [],
        }

    service = ResearchConversationService(
        db,
        llm=ConversationalScopeLLM(),
        agent_runner=fake_runner,
    )
    first = service.handle(
        AgentRequest(user_query="调研课堂行为分析论文", session_id="free-chat")
    )
    assert first["status"] == "needs_clarification"

    second = service.handle(
        AgentRequest(
            user_query="我还没想好",
            session_id="free-chat",
            clarification_answer="我还没想好",
        )
    )
    assert second["status"] == "needs_clarification"
    assert second["answer"].count("？") == 1
    assert calls == []

    final = service.handle(
        AgentRequest(
            user_query="我想用摄像头识别学生动作",
            session_id="free-chat",
            clarification_answer="我想用摄像头识别学生动作",
        )
    )
    assert final["status"] == "completed"
    assert len(calls) == 1
    saved = ResearchSessionRepository(db).get("free-chat")
    assert saved["state"]["selected_scope"]["scope_id"] == "user_clarification"
    assert saved["state"]["selected_scope"]["exclude_terms"] == []


def test_related_work_clarifies_user_paper_profile_before_search():
    db = _db_session()
    calls = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append(initial_state)
        return {
            "answer": "完成", "intent": "generate_related_work", "topic": "金融欺诈检测",
            "steps": [], "references": [], "paper_cards": [], "clusters": [], "errors": [],
        }

    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=fake_runner)
    first = service.handle(AgentRequest(
        user_query="帮我生成图神经网络论文的相关工作",
        session_id="related-profile",
    ))
    assert first["status"] == "needs_clarification"
    assert first["clarification"]["kind"] == "user_paper_profile"
    assert calls == []

    second = service.handle(AgentRequest(
        user_query="补充论文信息",
        session_id="related-profile",
        clarification_answer="我的论文采用图神经网络检测金融交易欺诈，重点解决类别不平衡问题",
    ))
    assert second["status"] == "completed"
    assert len(calls) == 1
    assert calls[0]["user_paper_profile"]["research_problem"]
    assert calls[0]["user_paper_profile"]["proposed_method"] == "图神经网络"


def _quality_blocked_result(required: int = 3, available: int = 2) -> dict:
    cards = [
        {"paper_id": f"p{index}", "title": f"Paper {index}"}
        for index in range(1, available + 1)
    ]
    research_state = {
        "intent": "generate_introduction",
        "topic": "课堂行为分析",
        "canonical_topic": "课堂行为分析",
        "core_deliverables": ["research_background"],
        "requested_sections": ["background"],
        "required_reference_count": required,
        "max_papers": required,
        "max_papers_explicit": True,
        "allow_evidence_expansion": False,
        "generation_limit": required * 2,
        "paper_details": cards,
        "paper_cards": cards,
        "research_request": {
            "task_type": "generate_introduction",
            "topic": "课堂行为分析",
            "start_year": 2023,
            "end_year": 2026,
            "required_reference_count": required,
            "requested_sections": ["background"],
        },
    }
    return {
        "answer": "## 正文生成已阻止",
        "intent": "generate_introduction",
        "topic": "课堂行为分析",
        "quality_gate": {
            "passed": False,
            "phase": "pre_generation",
            "blocking_issues": [{
                "code": "minimum_references_not_met",
                "message": f"要求至少引用 {required} 篇，但只有 {available} 篇可用证据",
                "requested": required,
                "available": available,
            }],
            "recovery_options": ["扩大检索年份范围", "确认接受当前篇数"],
        },
        "generation_readiness": {
            "ready": False,
            "requested_minimum_references": required,
            "usable_reference_count": available,
        },
        "generation_blocked": True,
        "steps": [],
        "references": [],
        "paper_cards": cards,
        "clusters": [],
        "errors": [],
        "research_state": research_state,
    }


def test_quality_gate_failure_enters_multi_turn_decision():
    db = _db_session()
    calls = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append(query)
        return _quality_blocked_result()

    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=fake_runner)
    result = service.handle(AgentRequest(
        user_query="生成课堂行为分析研究背景，引用不少于3篇",
        session_id="quality-decision",
    ))

    assert result["status"] == "needs_clarification"
    assert result["clarification"]["kind"] == "quality_decision"
    assert "接受当前篇数" in result["answer"]
    assert len(calls) == 1
    saved = ResearchSessionRepository(db).get("quality-decision")
    assert saved["status"] == "needs_clarification"
    assert len(saved["state"]["editable_research_state"]["paper_cards"]) == 2


def test_new_count_gap_prompt_omits_dead_publication_type_option_and_old_answer_recovers(monkeypatch):
    blocked = _quality_blocked_result()
    clarification = ResearchConversationService._quality_clarification(blocked)
    assert clarification is not None
    assert "纳入更多文献类型" not in clarification["question"]

    db = _db_session()
    continued = []

    def fake_continue(editable, **kwargs):
        continued.append(editable)
        return {
            "answer": "检索已继续", "intent": "generate_introduction", "topic": "课堂行为分析",
            "quality_gate": {"passed": True}, "steps": [], "references": [],
            "paper_cards": editable["paper_cards"], "clusters": [], "errors": [],
            "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.continue_research_agent", fake_continue)
    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=lambda *a, **kw: {})
    result = service._resume_after_quality_decision(
        "old-type-option", {"original_query": "原研究请求"},
        {"editable_research_state": blocked["research_state"]},
        {**clarification, "question": "纳入更多文献类型"},
        "纳入更多文献类型",
    )

    assert result["status"] == "completed"
    assert len(continued) == 1
    assert continued[0]["incremental_retrieval"] is True
    assert continued[0]["allow_evidence_expansion"] is True
    assert "include_preprints" not in continued[0]["research_request"]


def test_focus_gap_clarification_and_authorized_retry_keep_targeted_search(monkeypatch):
    db = _db_session()
    blocked = _quality_blocked_result(required=3, available=3)
    blocked["intent"] = "generate_review"
    blocked["research_state"]["intent"] = "generate_review"
    blocked["research_state"]["core_deliverables"] = ["research_status"]
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "pre_generation",
        "blocking_issues": [{
            "code": "required_focus_evidence_not_met",
            "message": "用户明确研究重点缺少直接证据：重点甲",
            "missing_focuses": ["重点甲"],
        }],
    }
    captured = []
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: blocked
    )

    def continue_retrieval(session_id, original_query, state, editable):
        captured.append(editable)
        return {"status": "running", "session_id": session_id}

    monkeypatch.setattr(service, "_continue_retrieval_and_persist", continue_retrieval)
    first = service.handle(AgentRequest(
        user_query="生成研究现状并覆盖重点甲", session_id="focus-quality-retry",
    ))

    assert first["status"] == "needs_clarification"
    assert "重点甲" in first["clarification"]["question"]
    assert first["clarification"]["recovery_kind"] == "focus_coverage"
    for option in first["clarification"]["recovery_options"]:
        assert service._parse_quality_decision(option, first["clarification"]) is not None

    second = service.handle(AgentRequest(
        user_query="补充检索", session_id="focus-quality-retry",
        clarification_answer="补充检索",
    ))

    assert second["status"] == "running"
    assert len(captured) == 1
    assert captured[0]["allow_evidence_expansion"] is True
    assert captured[0]["required_reference_count"] == 3
    assert captured[0]["active_quality_recovery"]["action"] == "TARGETED_SEARCH"
    assert captured[0]["active_quality_recovery"]["issues"][0]["details"]["missing_focuses"] == ["重点甲"]


def test_quality_decision_accepts_available_and_regenerates_without_search(monkeypatch):
    db = _db_session()
    runner_calls = []
    regenerated = []

    def fake_runner(query, db=None, initial_state=None):
        runner_calls.append(query)
        return _quality_blocked_result()

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "已基于2篇论文重新生成研究背景",
            "intent": "generate_introduction",
            "topic": "课堂行为分析",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "generation_blocked": False,
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=fake_runner)
    service.handle(AgentRequest(
        user_query="生成课堂行为分析研究背景，引用不少于3篇",
        session_id="accept-available",
    ))
    result = service.handle(AgentRequest(
        user_query="接受当前2篇继续生成",
        session_id="accept-available",
        clarification_answer="接受当前2篇继续生成",
    ))

    assert result["status"] == "completed"
    assert len(runner_calls) == 1
    assert len(regenerated) == 1
    assert regenerated[0]["required_reference_count"] == 2
    assert regenerated[0]["research_request"]["required_reference_count"] == 2


def test_quality_decision_expands_time_range_incrementally(monkeypatch):
    db = _db_session()
    calls = []
    continued = []

    def fake_runner(query, db=None, initial_state=None):
        calls.append({"query": query, "state": initial_state})
        return _quality_blocked_result()

    def fake_continue(editable, **kwargs):
        continued.append(editable)
        return {
            "answer": "扩大年份后完成",
            "intent": "generate_introduction",
            "topic": "课堂行为分析",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.continue_research_agent", fake_continue)
    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=fake_runner)
    service.handle(AgentRequest(
        user_query="生成课堂行为分析研究背景，引用不少于3篇",
        session_id="expand-years",
    ))
    result = service.handle(AgentRequest(
        user_query="扩大到近五年继续检索",
        session_id="expand-years",
        clarification_answer="扩大到近五年继续检索",
    ))

    assert result["status"] == "completed"
    assert len(calls) == 1
    assert len(continued) == 1
    resumed_request = continued[0]["research_request"]
    assert resumed_request["start_year"] == 2022
    assert resumed_request["end_year"] == 2026
    assert continued[0]["incremental_search_window"] == {
        "start_year": 2022,
        "end_year": 2022,
    }
    assert len(continued[0]["paper_cards"]) == 2
    assert len(continued[0]["paper_details"]) == 2


def test_quality_decision_recognizes_taxonomy_repair_without_research_rerun():
    decision = ResearchConversationService._parse_quality_decision(
        "自动排除低相关论文并重新分类",
        {"phase": "pre_generation"},
    )
    assert decision == {"action": "repair_taxonomy"}


def test_negated_stop_phrases_are_not_parsed_as_stop():
    """“不要取消”等否定式表达不得误判为停止指令。"""
    for answer in ("不要取消", "先别停止", "我不想取消任务", "不要终止"):
        decision = ResearchConversationService._parse_quality_decision(
            answer, {"phase": "pre_generation"}
        )
        assert decision is None or decision.get("action") != "stop", answer
    # 独立停止短语仍然生效
    assert ResearchConversationService._parse_quality_decision(
        "取消任务", {"phase": "pre_generation"}
    ) == {"action": "stop"}
    assert ResearchConversationService._parse_quality_decision(
        "不想做了", {"phase": "pre_generation"}
    ) == {"action": "stop"}


def test_quality_decision_recognizes_supplemental_search_and_direct_generation():
    taxonomy_gate = {
        "phase": "pre_generation",
        "blocking_issues": [{"code": "taxonomy_not_ready"}],
    }

    assert ResearchConversationService._parse_quality_decision(
        "补充检索", taxonomy_gate
    ) == {"action": "retry_search"}
    assert ResearchConversationService._parse_quality_decision(
        "直接生成", taxonomy_gate
    ) == {"action": "force_generate"}
    assert ResearchConversationService._parse_quality_decision(
        "接受当前篇数", taxonomy_gate
    ) == {"action": "force_generate"}


def _post_generation_citation_shortfall(required: int = 3, actual: int = 2) -> dict:
    blocked = _quality_blocked_result(required=required, available=actual)
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "post_generation",
        "blocking_issues": [{
            "code": "minimum_cited_references_not_met",
            "message": f"要求正文至少引用 {required} 篇，实际有效引用 {actual} 篇",
            "requested": required,
            "actual": actual,
        }],
        "recovery_options": ["基于现有证据保守重写"],
    }
    return blocked


def test_force_generate_keeps_original_reference_requirement(monkeypatch):
    """force_generate 只标记降级，不得把用户显式的引用篇数要求改成当前水平。"""
    db = _db_session()
    regenerated = []
    blocked = _post_generation_citation_shortfall()

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "已生成当前最佳可用草稿",
            "intent": "generate_introduction",
            "topic": "课堂行为分析",
            "quality_gate": {
                "passed": False,
                "draft_available": True,
                "draft_released": True,
                "draft_disposition": "released_best_effort",
                "partial_success": True,
                "phase": "post_generation",
                "blocking_issues": [
                    {"code": "user_accepted_best_effort_generation"},
                    {"code": "minimum_cited_references_not_met", "requested": 3, "actual": 2},
                ],
            },
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    service._persist_or_pause_result(
        "force-keeps-target", "生成课堂行为分析研究背景，引用不少于3篇", {}, blocked
    )
    result = service.handle(AgentRequest(
        user_query="直接基于现有证据生成最佳可用草稿",
        session_id="force-keeps-target",
        clarification_answer="直接基于现有证据生成最佳可用草稿",
    ))

    assert len(regenerated) == 1
    assert regenerated[0]["best_effort_generation"] is True
    assert regenerated[0]["required_reference_count"] == 3
    assert regenerated[0]["max_papers"] == 3
    assert regenerated[0]["research_request"]["required_reference_count"] == 3
    # 要求没被下调，所以门禁必须如实报告缺口（AGENTS.md 规则 5）。
    assert result["status"] == "partial"
    codes = {issue["code"] for issue in result["quality_gate"]["blocking_issues"]}
    assert "minimum_cited_references_not_met" in codes


def test_conservative_rewrite_clears_previous_best_effort_release(monkeypatch):
    """从最佳草稿回到保守重写时，必须重新启用严格门禁。"""
    db = _db_session()
    regenerated = []
    blocked = _post_generation_citation_shortfall(required=3, actual=2)
    blocked["research_state"]["best_effort_generation"] = True
    blocked["research_state"]["automatic_best_effort_generation"] = True
    blocked["research_state"]["allow_unvalidated_taxonomy"] = True
    blocked["research_state"]["forced_generation_issues"] = [{"code": "taxonomy_not_ready"}]
    blocked["quality_gate"]["blocking_issues"].append({
        "code": "user_accepted_best_effort_generation",
    })

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "严格边界重写结果",
            "intent": "generate_introduction",
            "topic": "课堂行为分析",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    service._persist_or_pause_result(
        "strict-after-best-effort", "生成课堂行为分析研究背景，引用不少于3篇", {}, blocked
    )
    result = service.handle(AgentRequest(
        user_query="保守重写",
        session_id="strict-after-best-effort",
        clarification_answer="保守重写",
    ))

    assert len(regenerated) == 1
    assert regenerated[0]["conservative_regeneration"] is True
    assert regenerated[0]["best_effort_generation"] is False
    assert regenerated[0]["automatic_best_effort_generation"] is False
    assert regenerated[0]["allow_unvalidated_taxonomy"] is False
    assert "forced_generation_issues" not in regenerated[0]
    assert result["status"] == "completed"


def test_quality_decision_answers_map_to_intended_actions():
    """系统提供的每种答复都必须落到语义相符的分支。"""
    post_generation = {
        "phase": "post_generation",
        "available": 2,
        "requested": 3,
        "blocking_issues": [{
            "code": "minimum_cited_references_not_met", "requested": 3, "actual": 2
        }],
    }
    pre_generation_count = {
        "phase": "pre_generation",
        "available": 2,
        "requested": 3,
        "blocking_issues": [{
            "code": "minimum_references_not_met", "requested": 3, "available": 2
        }],
    }
    taxonomy_gate = {
        "phase": "pre_generation",
        "blocking_issues": [{"code": "taxonomy_not_ready"}],
    }
    cases = [
        # 保守重写：曾全部落到 force_generate，跑完整 LLM 重写后支持率反而下降。
        ("基于现有证据保守重写", post_generation, "regenerate_existing"),
        ("基于现有证据重新保守生成", post_generation, "regenerate_existing"),
        ("保守重写", post_generation, "regenerate_existing"),
        ("重写", post_generation, "regenerate_existing"),
        # 无"保守/重写"字样的直接生成仍是 force_generate。
        ("基于现有证据直接写", post_generation, "force_generate"),
        ("直接基于现有证据生成最佳可用草稿", taxonomy_gate, "force_generate"),
        ("直接生成", taxonomy_gate, "force_generate"),
        ("接受当前篇数", pre_generation_count, "accept_available"),
        ("接受当前2篇继续生成", pre_generation_count, "accept_available"),
        ("扩大时间范围", pre_generation_count, "expand_time_range"),
        ("纳入更多文献类型", pre_generation_count, "include_more_types"),
        ("放宽主题范围", pre_generation_count, "broaden_scope"),
        ("自动重新分类", taxonomy_gate, "repair_taxonomy"),
        ("补充检索", pre_generation_count, "retry_search"),
        ("保持条件继续检索", post_generation, "retry_search"),
        ("结束本次任务", post_generation, "stop"),
    ]
    for answer, clarification, expected in cases:
        decision = ResearchConversationService._parse_quality_decision(
            answer, clarification
        )
        assert decision is not None, answer
        assert decision["action"] == expected, f"{answer} → {decision}"


def test_every_clarification_option_label_is_parsable():
    """结构护栏：问句里出现的每个选项原文都必须能被解析器解析。"""
    from app.services.research_conversation_service import _QUALITY_DECISION_OPTIONS

    cards = [{"paper_id": f"p{index}", "title": f"Paper {index}"} for index in range(1, 5)]
    gate_variants = [
        # 生成后引用不足且证据池已够 → 保守重写/补充检索/结束
        {
            "passed": False,
            "phase": "post_generation",
            "blocking_issues": [{
                "code": "minimum_cited_references_not_met", "requested": 3, "actual": 2
            }],
        },
        # 生成前可用篇数不足 → 接受当前篇数/扩大时间范围/放宽主题范围/继续检索
        {
            "passed": False,
            "phase": "pre_generation",
            "blocking_issues": [{
                "code": "minimum_references_not_met", "requested": 3, "available": 2
            }],
        },
        # 篇数足够但分类未通过 → 直接生成最佳可用草稿/自动重新分类/…
        {
            "passed": False,
            "phase": "pre_generation",
            "blocking_issues": [{"code": "taxonomy_not_ready"}],
        },
        # 生成前其他结构未达标
        {
            "passed": False,
            "phase": "pre_generation",
            "blocking_issues": [{"code": "route_validation_failed"}],
        },
        # 生成后主张证据未达标
        {
            "passed": False,
            "phase": "post_generation",
            "blocking_issues": [{"code": "claim_evidence_quality_not_met"}],
        },
    ]
    checked = 0
    for gate in gate_variants:
        clarification = ResearchConversationService._quality_clarification({
            "paper_cards": cards,
            "quality_gate": gate,
            "generation_readiness": {"usable_reference_count": 2},
        })
        assert clarification is not None, gate
        question = clarification["question"]
        for action, label, _pattern in _QUALITY_DECISION_OPTIONS.values():
            if label not in question:
                continue
            decision = ResearchConversationService._parse_quality_decision(
                label, clarification
            )
            assert decision is not None, f"问句选项无法解析：{label}"
            assert decision["action"] == action, f"{label} → {decision}"
            checked += 1
    # 篇数与分类分支仍复用共享词表；缺少可编辑检查点的两个兜底分支只说明
    # 恢复前提，不再向用户展示无法推动任务的重写/补检索选项。
    assert checked >= 13, checked


def test_taxonomy_failure_recovers_without_user_decision(monkeypatch):
    db = _db_session()
    runner_calls = []
    regenerated = []

    blocked = _quality_blocked_result(required=3, available=3)
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "pre_generation",
        "blocking_issues": [{
            "code": "taxonomy_not_ready",
            "message": "动态分类未通过验证",
        }],
        "recovery_options": ["直接生成", "补充检索"],
    }
    blocked["generation_readiness"] = {
        "ready": True,
        "usable_reference_count": 3,
    }

    def fake_runner(query, **kwargs):
        runner_calls.append(query)
        return blocked

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "已直接生成当前最佳可用草稿",
            "intent": "generate_introduction",
            "topic": "课堂行为分析",
            "quality_gate": {
                "passed": False,
                "draft_available": True,
                "draft_released": True,
                "draft_disposition": "released_best_effort",
                "partial_success": True,
                "phase": "post_generation",
                "blocking_issues": [{"code": "user_accepted_best_effort_generation"}],
            },
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=fake_runner)
    result = service.handle(AgentRequest(
        user_query="生成课堂行为分析研究背景和研究现状，引用不少于3篇",
        session_id="direct-generate",
    ))

    assert result["status"] == "partial"
    assert len(runner_calls) == 1
    assert len(regenerated) == 1
    assert regenerated[0]["force_taxonomy_remediation"] is True
    assert regenerated[0]["best_effort_generation"] is False


def test_exhausted_shared_recovery_budget_runs_final_best_effort(monkeypatch):
    from types import SimpleNamespace

    db = _db_session()
    regenerated = []

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "> 质量门禁提示\n\n## 研究现状\n\n最佳可用草稿",
            "intent": "generate_review",
            "topic": "课堂行为分析",
            "quality_gate": {
                "passed": False,
                "draft_available": True,
                "draft_released": True,
                "draft_disposition": "released_best_effort",
                "partial_success": True,
                "phase": "post_generation",
                "blocking_issues": [{
                    "code": "recovery_exhausted_best_effort_generation",
                    "message": "部分研究重点仍未完全达标",
                }],
            },
            "steps": [], "references": [],
            "paper_cards": editable["paper_cards"], "clusters": [], "errors": [],
            "research_state": editable,
        }

    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: SimpleNamespace(
            recovery_total_action_budget=6,
            enable_recovery_exhausted_best_effort_generation=True,
            reference_coverage_best_effort_ratio=0.85,
        ),
    )
    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=3, available=3)
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "pre_generation",
        "blocking_issues": [{"code": "taxonomy_not_ready", "message": "分类仍未通过"}],
        "recovery_options": ["继续检索"],
    }
    blocked["research_state"]["recovery_action_count"] = 6
    for card in blocked["paper_cards"]:
        card["abstract"] = "该研究基于课堂观察证据分析师生互动行为。"
    blocked["research_state"]["paper_cards"] = blocked["paper_cards"]
    blocked["research_state"]["paper_details"] = blocked["paper_cards"]

    result = service._persist_or_pause_result(
        "recovery-limit", "生成研究现状", {}, blocked
    )

    assert result["status"] == "partial"
    assert len(regenerated) == 1
    assert regenerated[0]["automatic_best_effort_attempted"] is True
    assert regenerated[0]["automatic_best_effort_generation"] is True
    assert regenerated[0]["best_effort_generation"] is True
    assert regenerated[0]["allow_unvalidated_taxonomy"] is True


def test_exhausted_automatic_generation_skips_evidence_below_85_percent():
    db = _db_session()
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    editable = _quality_blocked_result(required=40, available=33)["research_state"]
    editable["reference_coverage_stats"] = {"evidence_backed": 33}
    result = service._run_exhausted_best_effort_generation(
        session_id="below-85", original_query="调研课堂行为分析",
        state={}, result={"research_state": editable},
        decision={"issues": [{"code": "minimum_references_not_met"}]},
        history=[],
    )
    assert result is None


def test_exhausted_best_effort_generation_can_be_disabled(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: SimpleNamespace(
            recovery_total_action_budget=6,
            enable_recovery_exhausted_best_effort_generation=False,
            reference_coverage_best_effort_ratio=0.85,
        ),
    )
    db = _db_session()
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=3, available=3)
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "pre_generation",
        "blocking_issues": [{"code": "taxonomy_not_ready", "message": "分类仍未通过"}],
        "recovery_options": ["继续检索"],
    }
    blocked["research_state"]["recovery_action_count"] = 6

    result = service._persist_or_pause_result(
        "recovery-limit-disabled", "生成研究现状", {}, blocked
    )

    assert result["status"] == "blocked"
    assert "任务级恢复预算已耗尽" in result["answer"]


def test_request_strict_policy_overrides_enabled_best_effort_default(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: SimpleNamespace(
            recovery_total_action_budget=6,
            enable_recovery_exhausted_best_effort_generation=True,
            reference_coverage_best_effort_ratio=0.85,
        ),
    )
    db = _db_session()
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=3, available=3)
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "pre_generation",
        "blocking_issues": [{"code": "taxonomy_not_ready", "message": "分类仍未通过"}],
        "recovery_options": [],
    }
    blocked["research_state"].update({
        "recovery_action_count": 6,
        "best_effort_on_failure": False,
    })

    result = service._persist_or_pause_result(
        "recovery-limit-strict", "生成研究现状", {}, blocked
    )

    assert result["status"] == "blocked"
    assert result["research_state"]["best_effort_on_failure"] is False


def test_exhausted_best_effort_generation_runs_at_most_once(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "app.core.config.get_settings",
        lambda: SimpleNamespace(
            recovery_total_action_budget=6,
            enable_recovery_exhausted_best_effort_generation=True,
            reference_coverage_best_effort_ratio=0.85,
        ),
    )
    monkeypatch.setattr(
        "app.agent.graph.regenerate_research_agent",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("最终最佳草稿不得重复生成")
        ),
    )
    db = _db_session()
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=3, available=3)
    blocked["research_state"].update({
        "recovery_action_count": 6,
        "automatic_best_effort_attempted": True,
    })
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "pre_generation",
        "blocking_issues": [{"code": "taxonomy_not_ready", "message": "分类仍未通过"}],
        "recovery_options": [],
    }

    result = service._persist_or_pause_result(
        "recovery-limit-once", "生成研究现状", {}, blocked
    )

    assert result["status"] == "blocked"
    assert "任务级恢复预算已耗尽" in result["answer"]


def test_generation_runtime_error_does_not_enter_quality_recovery():
    result = {
        "quality_gate": {
            "passed": False,
            "phase": "post_generation",
            "draft_released": False,
            "blocking_issues": [{
                "code": "deliverable_generation_failed",
                "message": "正文生成过程出现运行时错误",
            }],
        },
    }

    clarification = ResearchConversationService._quality_clarification(result)

    assert clarification is None


def test_blocked_session_can_generate_best_effort_draft_without_new_search(monkeypatch):
    db = _db_session()
    blocked = _quality_blocked_result(required=3, available=3)
    for card in blocked["paper_cards"]:
        card["abstract"] = "该研究分析课堂互动编码。"
    saved_state = {
        "editable_research_state": blocked["research_state"],
        "result_snapshot": {
            key: value for key, value in blocked.items()
            if key not in {"research_state", "session_id"}
        },
        "conversation_history": [],
    }
    saved_state["editable_research_state"]["paper_cards"] = blocked["paper_cards"]
    saved_state["editable_research_state"]["paper_details"] = blocked["paper_cards"]
    repo = ResearchSessionRepository(db)
    repo.save(
        session_id="blocked-best-effort",
        status="blocked",
        original_query="生成课堂行为分析研究现状，引用不少于3篇",
        state=saved_state,
    )
    db.commit()
    regenerated = []

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "> 质量门禁提示\n\n## 研究现状\n\n可用草稿",
            "intent": "generate_review", "topic": "课堂行为分析",
            "quality_gate": {
                "passed": False, "draft_available": True,
                "draft_released": True, "draft_disposition": "released_best_effort",
                "partial_success": True, "phase": "post_generation",
                "blocking_issues": [{"code": "user_accepted_best_effort_generation"}],
            },
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("blocked 草稿动作不得重新开始检索")
        ),
    )

    result = service.handle(AgentRequest(
        user_query="生成可用草稿",
        session_id="blocked-best-effort",
    ))

    assert result["status"] == "partial"
    assert len(regenerated) == 1
    assert regenerated[0]["best_effort_generation"] is True


def test_quality_resume_migrates_old_strict_frame_for_open_method_alternatives():
    class OpenAlternativeLLM:
        def complete(self, prompt: str, **kwargs) -> str:
            return json.dumps({
                "canonical_topic": "课堂行为分析",
                "application_domains": [],
                "research_objects": [{
                    "id": "classroom_behavior", "label": "classroom behavior",
                    "surface_text": "课堂行为", "explicit": True, "confidence": 0.95,
                }],
                "methods": [
                    {"id": "st_analysis", "label": "S-T analysis", "surface_text": "S-T分析法", "category": "analytical", "explicit": True, "confidence": 0.95},
                    {"id": "lag_sequential_analysis", "label": "lag sequential analysis", "surface_text": "滞后序列分析法", "category": "analytical", "explicit": True, "confidence": 0.95},
                ],
                "research_actions": [], "analysis_targets": [],
                "evidence_requirements": [{
                    "requirement_id": "analytical_method:open_alternatives",
                    "label": "适用的课堂行为分析方法",
                    "evidence_role": "analytical_method",
                    "aliases": ["S-T分析法", "S-T analysis", "滞后序列分析法", "lag sequential analysis"],
                    "context_aliases": ["课堂行为", "classroom behavior"],
                    "source_ids": ["st_analysis", "lag_sequential_analysis"],
                    "exact_method_required": False,
                    "selection_mode": "open_any",
                }],
            }, ensure_ascii=False)

    old_frame = {
        "evidence_requirements": [
            {"requirement_id": "analytical_method:st", "selection_mode": "all"},
            {"requirement_id": "analytical_method:lag", "selection_mode": "all"},
        ]
    }
    refreshed = ResearchConversationService._refresh_open_alternative_semantics(
        "调研课堂行为分析",
        [{
            "type": "clarification_answer",
            "content": (
                "先自动识别和自动编码，再采用S-T分析法或者"
                "滞后序列分析法等分析法进行分析"
            ),
        }],
        old_frame,
        "课堂行为分析",
        ["research_background", "research_status"],
        llm=OpenAlternativeLLM(),
    )

    analytical = [
        item for item in refreshed["evidence_requirements"]
        if item["evidence_role"] == "analytical_method"
    ]
    assert len(analytical) == 1
    assert analytical[0]["selection_mode"] == "open_any"


def test_post_generation_failure_uses_existing_evidence_before_search(monkeypatch):
    db = _db_session()
    regenerated = []

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "已基于现有证据池保守重写",
            "intent": "generate_review",
            "topic": "课堂行为分析",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=lambda *a, **k: {})
    blocked = _quality_blocked_result(required=3, available=4)
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "post_generation",
        "blocking_issues": [{
            "code": "minimum_cited_references_not_met",
            "message": "正文只引用2篇",
            "requested": 3,
            "actual": 2,
        }],
        "recovery_options": ["基于现有证据重写"],
    }
    result = service._persist_or_pause_result(
        "reuse-evidence", "原始请求", {}, blocked
    )

    assert result["status"] == "completed"
    assert len(regenerated) == 1
    assert regenerated[0]["conservative_regeneration"] is True
    assert regenerated[0]["force_claim_plan_rebuild"] is True


def test_post_generation_citation_gap_auto_recovers_when_pool_is_sufficient(monkeypatch):
    """证据池已满足显式篇数时，首次失败应自动保守重写而非追问用户。"""
    db = _db_session()
    regenerated = []

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "## 研究背景\n\n已按授权证据完成重写",
            "intent": "generate_review",
            "topic": "课堂行为分析",
            "body": "## 研究背景\n\n已按授权证据完成重写",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=3, available=4)
    # 隔离态响应会隐藏正文；draft_available 和章节验证仍证明写作已发生。
    blocked["draft_available"] = True
    blocked["deliverable_validation"] = [{"valid": True}]
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "post_generation",
        "blocking_issues": [{
            "code": "minimum_cited_references_not_met",
            "message": "正文只引用2篇",
            "requested": 3,
            "actual": 2,
        }],
    }

    result = service._persist_or_pause_result(
        "auto-recover-citation-gap", "原始请求", {}, blocked
    )

    assert result["status"] == "completed"
    assert len(regenerated) == 1
    assert regenerated[0]["conservative_regeneration"] is True
    assert regenerated[0]["quality_recovery_attempts"] == 1
    saved = ResearchSessionRepository(db).get("auto-recover-citation-gap")
    assert saved["state"]["editable_research_state"]["quality_recovery_attempts"] == 1
    progress = [
        item for item in saved["state"]["conversation_history"]
        if item.get("type") == "quality_recovery_progress"
    ]
    assert len(progress) == 1


def test_quality_recovery_migrates_public_generation_products_into_legacy_private_state(monkeypatch):
    db = _db_session()
    regenerated = []

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "恢复完成", "body": "恢复完成",
            "intent": "generate_review", "topic": "课堂行为分析",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "steps": [], "references": editable["references"],
            "paper_cards": editable["paper_cards"], "clusters": [], "errors": [],
            "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=3, available=4)
    blocked["references"] = ["旧引用一", "旧引用二"]
    blocked["citation_map"] = {"p1": 1, "p2": 2}
    blocked["claim_verification"] = {"unsupported": 2}
    blocked["unique_valid_cited_paper_count"] = 2
    blocked["reference_coverage_stats"] = {
        "actual_cited": 2, "final_valid": 2, "claim_authorized": 4,
    }
    blocked["research_state"].pop("references", None)
    blocked["research_state"].pop("claim_verification", None)

    result = service._persist_or_pause_result(
        "migrate-public-products", "原始请求", {}, blocked
    )

    assert result["status"] == "completed"
    assert regenerated[0]["references"] == ["旧引用一", "旧引用二"]
    assert regenerated[0]["citation_map"] == {"p1": 1, "p2": 2}
    assert regenerated[0]["claim_verification"] == {"unsupported": 2}
    assert regenerated[0]["unique_valid_cited_paper_count"] == 2


def test_quality_recovery_derives_legacy_counts_from_coverage_stats(monkeypatch):
    db = _db_session()
    regenerated = []

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "恢复完成", "body": "恢复完成",
            "intent": "generate_review", "topic": "课堂行为分析",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=3, available=4)
    blocked["reference_coverage_stats"] = {
        "actual_cited": 3, "final_valid": 2, "claim_authorized": 4,
    }
    blocked.pop("unique_cited_paper_count", None)
    blocked.pop("unique_valid_cited_paper_count", None)

    service._persist_or_pause_result("derive-legacy-counts", "原始请求", {}, blocked)

    assert regenerated[0]["unique_cited_paper_count"] == 3
    assert regenerated[0]["unique_valid_cited_paper_count"] == 2


def test_claim_failure_sets_force_section_rewrite(monkeypatch):
    db = _db_session()
    regenerated = []

    def fake_regenerate(editable, **kwargs):
        regenerated.append(editable)
        return {
            "answer": "恢复完成", "body": "恢复完成",
            "intent": "generate_review", "topic": "课堂行为分析",
            "quality_gate": {"passed": True, "phase": "post_generation"},
            "steps": [], "references": [], "paper_cards": editable["paper_cards"],
            "clusters": [], "errors": [], "research_state": editable,
        }

    monkeypatch.setattr("app.agent.graph.regenerate_research_agent", fake_regenerate)
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {}
    )
    blocked = _quality_blocked_result(required=0, available=3)
    blocked["quality_gate"] = {
        "passed": False,
        "phase": "post_generation",
        "blocking_issues": [{
            "code": "claim_evidence_quality_not_met",
            "message": "仍有未支持主张",
        }],
    }

    result = service._persist_or_pause_result(
        "force-section-rewrite", "原始请求", {}, blocked
    )

    assert result["status"] == "completed"
    assert regenerated[0]["force_section_rewrite"] is True


def test_released_best_effort_draft_is_persisted_with_partial_status():
    db = _db_session()
    service = ResearchConversationService(
        db,
        llm=ClearTopicLLM(),
        agent_runner=lambda *args, **kwargs: {},
    )
    result = _quality_blocked_result(required=3, available=3)
    result["answer"] = "> 质量门禁提示\n\n## 研究背景\n\n未完全达标草稿"
    result["quality_gate"] = {
        "passed": False,
        "draft_available": True,
        "draft_released": True,
        "draft_disposition": "released_best_effort",
        "partial_success": True,
        "phase": "post_generation",
        "blocking_issues": [{
            "code": "claim_evidence_quality_not_met",
            "message": "主张证据支持率未达标",
        }],
        "recovery_options": ["补充证据后重新生成"],
    }

    persisted = service._persist_or_pause_result(
        "partial-result",
        "生成课堂行为分析研究背景",
        {},
        result,
    )

    assert persisted["status"] == "partial"
    assert ResearchSessionRepository(db).get("partial-result")["status"] == "partial"


def test_unauthorized_failed_draft_is_blocked_instead_of_partial_when_budget_exhausted():
    """未获授权草稿在无法继续恢复时必须隔离，不能作为 partial 正文返回。"""
    from app.core.config import get_settings

    db = _db_session()
    service = ResearchConversationService(
        db,
        llm=ClearTopicLLM(),
        agent_runner=lambda *args, **kwargs: {},
    )
    result = _quality_blocked_result(required=3, available=3)
    result["research_state"]["recovery_action_count"] = get_settings().recovery_total_action_budget
    result["research_state"]["best_effort_on_failure"] = False
    result["answer"] = "## 研究背景\n\nQUARANTINE_SENTINEL 未经验证的正文"
    result["quality_gate"] = {
        "passed": False,
        "draft_available": True,
        "draft_released": False,
        "draft_disposition": "quarantined",
        "partial_success": False,
        "phase": "post_generation",
        "blocking_issues": [{
            "code": "claim_evidence_quality_not_met",
            "message": "主张证据支持率未达标",
        }],
        "recovery_options": ["补充证据后重新生成"],
    }

    persisted = service._persist_or_pause_result(
        "quarantined-result",
        "生成课堂行为分析研究背景",
        {},
        result,
    )

    assert persisted["status"] == "blocked"
    assert "QUARANTINE_SENTINEL" not in persisted["answer"]
    assert ResearchSessionRepository(db).get("quarantined-result")["status"] == "blocked"


def test_budget_stop_with_checkpoint_settles_blocked_not_missing_checkpoint_clarification():
    """T07：有检查点的预算终止按 blocked 结算，不转成"缺少检查点"澄清。"""
    db = _db_session()
    service = ResearchConversationService(
        db, llm=ClearTopicLLM(), agent_runner=lambda *args, **kwargs: {},
    )
    # 该结果带有真实篇数缺口（会触发质量澄清），但终止原因是预算耗尽。
    result = _quality_blocked_result(required=3, available=2)
    result["status"] = "blocked"
    result["errors"] = [
        {"code": "AgentBudgetExceeded",
         "message": "token reservation exceeds remaining budget"}
    ]
    # 检查点确实存在：可编辑状态与运行期检查点版本均已保存。
    result["research_state"]["runtime_checkpoint_version"] = 7
    state = {
        "editable_research_state": result["research_state"],
        "runtime_checkpoint_version": 7,
    }

    persisted = service._persist_or_pause_result(
        "budget-stop", "调研近三年课堂行为分析并引用不少于3篇", state, result,
    )

    # 硬性执行停止优先：不得包装成 needs_clarification 让用户重新提交。
    assert persisted["status"] == "blocked"
    assert ResearchSessionRepository(db).get("budget-stop")["status"] == "blocked"


def test_quality_clarification_preserves_authoritative_required_count():
    """P0-C：阻断列表缺少数量项时 requested 回退到权威需求，不显示 0。"""
    result = {
        "status": "blocked",
        "quality_gate": {
            "passed": False,
            "phase": "post_generation",
            "blocking_issues": [
                {"code": "claim_evidence_quality_not_met", "message": "支持率不足"}
            ],
        },
        "generation_readiness": {"requested_minimum_references": 40},
        "paper_cards": [{"paper_id": "p1"}],
    }

    clarification = ResearchConversationService._quality_clarification(result)

    assert clarification is not None
    assert clarification["requested"] == 40
    # 普通门禁失败不得推断检查点缺失。
    assert "检查点" not in clarification["question"]


_STRICT_QUALITY_QUERY = (
    "只检索标题严格等于 ZeroEvidence 的2024—2026年论文，至少引用3篇。"
    "若不足必须明确报告，不能扩大标题、年份或降低篇数。"
)


def test_strict_quality_options_exclude_forbidden_changes():
    result = _quality_blocked_result(available=0)
    prompt = ResearchConversationService._quality_clarification(result, _STRICT_QUALITY_QUERY)
    text = prompt["question"] + str(prompt["recovery_options"])
    for forbidden in ("接受当前篇数", "扩大时间范围", "放宽主题范围"):
        assert forbidden not in text


def test_strict_exhausted_recovery_persists_blocked_without_budget_misdiagnosis():
    db = _db_session()
    service = ResearchConversationService(db)
    result = _quality_blocked_result(available=0)
    final = service._persist_or_pause_result("strict-empty", _STRICT_QUALITY_QUERY, {}, result)
    assert final["status"] == "blocked"
    assert final["clarification"] is None
    assert not final["references"]
    assert final["quality_gate"]["passed"] is False
    assert "预算上限" not in final["answer"]
    saved = ResearchSessionRepository(db).get("strict-empty")
    assert saved["status"] == "blocked"
    assert saved["state"]["result_snapshot"]["status"] == "blocked"


def test_strict_zero_card_task_can_auto_search_in_original_scope(monkeypatch):
    db = _db_session()
    service = ResearchConversationService(db)
    result = _quality_blocked_result(available=0)
    result["research_state"]["allow_evidence_expansion"] = True
    seen = []
    def continue_search(session_id, query, state, editable):
        seen.append((query, editable))
        return {"status": "blocked", "answer": "bounded search executed"}
    monkeypatch.setattr(service, "_continue_retrieval_and_persist", continue_search)
    service._persist_or_pause_result("strict-search", _STRICT_QUALITY_QUERY, {}, result)
    assert len(seen) == 1
    assert seen[0][0] == _STRICT_QUALITY_QUERY
    assert seen[0][1]["active_quality_recovery"]["action"] == "TARGETED_SEARCH"


def test_strict_material_request_is_specific_not_scope_relaxation():
    service = ResearchConversationService(_db_session())
    result = _quality_blocked_result(available=0)
    result["quality_gate"]["blocking_issues"].append({
        "code": "missing_user_material", "message": "请提供指定论文的方法章节原文",
    })
    final = service._persist_or_pause_result("strict-material", _STRICT_QUALITY_QUERY, {}, result)
    assert final["status"] == "needs_clarification"
    assert "方法章节原文" in final["answer"]
    assert "扩大时间" not in final["answer"]


def test_old_quality_session_rechecks_authorization_before_execution(monkeypatch):
    service = ResearchConversationService(_db_session())
    result = _quality_blocked_result()
    state = {"editable_research_state": result["research_state"], "result_snapshot": result}
    def forbidden_execution(*args):
        raise AssertionError("unauthorized recovery executed")
    monkeypatch.setattr(service, "_regenerate_and_persist", forbidden_execution)
    final = service._resume_after_quality_decision(
        "old-strict", {"original_query": _STRICT_QUALITY_QUERY}, state,
        service._quality_clarification(result), "接受当前篇数",
    )
    assert final["status"] == "blocked"
    assert state["editable_research_state"]["required_reference_count"] == 3


def test_explicit_new_count_requirement_is_recorded_and_revalidated(monkeypatch):
    service = ResearchConversationService(_db_session(), llm=ClearTopicLLM())
    result = _quality_blocked_result()
    state = {"editable_research_state": result["research_state"], "result_snapshot": result}
    captured = []
    def regenerate(session_id, query, state, editable):
        captured.append(editable)
        return {"status": "blocked"}
    monkeypatch.setattr(service, "_regenerate_and_persist", regenerate)
    service._resume_after_quality_decision(
        "new-count", {"original_query": _STRICT_QUALITY_QUERY}, state,
        service._quality_clarification(result), "修改要求，接受当前篇数，引用2篇",
    )
    assert captured[0]["required_reference_count"] == 2
    assert captured[0]["quality_constraint_changes"][0]["action"] == "accept_available"


def test_ending_unsatisfied_research_does_not_become_completed():
    db = _db_session()
    service = ResearchConversationService(db)
    result = _quality_blocked_result()
    final = service._resume_after_quality_decision(
        "ended-quality", {"original_query": "研究背景至少3篇"},
        {"result_snapshot": result}, service._quality_clarification(result), "结束任务",
    )
    assert final["status"] == "blocked"
    assert final["termination_reason"] == "user_ended_unsatisfied_research"
    assert final["quality_gate"]["passed"] is False
    assert ResearchSessionRepository(db).get("ended-quality")["status"] == "blocked"


def test_constraint_authorization_only_changes_explicit_dimension():
    from app.agent.quality_recovery_policy import forbidden_quality_actions, explicit_constraint_change
    state = {"user_query": _STRICT_QUALITY_QUERY}
    assert "accept_available" in forbidden_quality_actions(state)
    assert not explicit_constraint_change("继续", "accept_available")
    state["quality_constraint_changes"] = [{"action": "accept_available", "source_text": "修改要求，接受2篇"}]
    denied = forbidden_quality_actions(state)
    assert "accept_available" not in denied
    assert "expand_time_range" in denied and "broaden_scope" in denied



def test_old_quality_retry_cannot_restart_exhausted_recovery():
    service = ResearchConversationService(_db_session())
    result = _quality_blocked_result()
    result["research_state"]["quality_recovery_attempts"] = 100
    final = service._resume_after_quality_decision(
        "exhausted-retry", {"original_query": _STRICT_QUALITY_QUERY},
        {"editable_research_state": result["research_state"], "result_snapshot": result},
        service._quality_clarification(result), "保持条件继续检索",
    )
    assert final["status"] == "blocked"
    assert "恢复预算已耗尽" in final["answer"]


def test_zero_usable_count_does_not_fall_back_to_raw_card_count():
    result = _quality_blocked_result()
    result["quality_gate"]["blocking_issues"][0]["available"] = 0
    result["generation_readiness"]["usable_reference_count"] = 0
    clarification = ResearchConversationService._quality_clarification(result)
    assert clarification["available"] == 0
    assert clarification["evidence_pool_available"] == 2


def test_multibranch_start_turn_persists_and_dispatches_combined_scope(monkeypatch):
    original = "调研课堂行为分析并生成研究背景"
    session_id = "multibranch-dispatch"
    ambiguity = json.loads(AmbiguousLLM().complete("结构化约束"))
    ambiguity["recommended_strategy"] = "multi_branch"
    monkeypatch.setattr(
        "app.services.research_conversation_service.analyze_topic_ambiguity",
        lambda query, llm: {
            "research_request": {"topic": "课堂行为分析", "task_type": "generate_review"},
            "ambiguity": ambiguity,
            "needs_clarification": False,
        },
    )

    with _db_session() as db:
        repo = ResearchSessionRepository(db)
        calls = []

        def run(query, initial_state):
            saved = repo.get(session_id)
            assert saved["status"] == "running"
            assert saved["original_query"] == original
            scope = saved["state"]["selected_scope"]
            assert scope == initial_state["selected_scope"]
            assert scope["scope_id"] == "multi_branch"
            assert scope["include_terms"] == ["概念甲", "概念乙"]
            assert scope["seed_queries"] == ["topic perspective a", "topic perspective b"]
            assert scope["exclude_terms"] == []
            assert initial_state["intent_context_role"] == "working_query"
            assert query.startswith(original)
            assert "跨分支综合" in query
            assert "概念甲、概念乙" in query
            assert "topic perspective a；topic perspective b" in query
            calls.append(query)
            return {"answer": "完成", "intent": "generate_review"}

        service = ResearchConversationService(db, llm=ClearTopicLLM(), agent_runner=run)
        result = service.handle(AgentRequest(session_id=session_id, user_query=original))

        assert result["status"] == "completed"
        assert len(calls) == 1
        saved = repo.get(session_id)
        assert saved["status"] == "completed"
        assert saved["original_query"] == original


def test_profile_reasks_until_ready_then_dispatches_trusted_scope(monkeypatch):
    session_id = "profile-reask-selected-scope"
    original = "帮我生成图神经网络论文的相关工作"
    scope = {"scope_id": "confirmed", "label": "金融欺诈检测"}

    with _db_session() as db:
        repo = ResearchSessionRepository(db)
        calls = []
        progress = []

        def run(query, initial_state, progress_callback):
            calls.append((query, initial_state))
            assert repo.get(session_id)["status"] == "running"
            return {"answer": "完成", "intent": "generate_related_work"}

        service = ResearchConversationService(
            db, llm=ClearTopicLLM(), agent_runner=run,
            progress_callback=lambda stage, current, total: progress.append(stage),
        )
        first = service.handle(AgentRequest(session_id=session_id, user_query=original))
        assert first["status"] == "needs_clarification"
        assert first["clarification"]["kind"] == "user_paper_profile"

        incomplete = "我还没想好"
        second = service.handle(AgentRequest(
            session_id=session_id, user_query=incomplete, clarification_answer=incomplete,
        ))
        assert second["status"] == "needs_clarification"
        assert second["clarification"]["missing_inputs"]
        assert calls == []
        saved = repo.get(session_id)
        assert saved["status"] == "needs_clarification"
        assert saved["original_query"] == original
        assert saved["clarification"] == second["clarification"]
        assert [
            (item["role"], item["content"], item["type"])
            for item in saved["state"]["conversation_history"][-2:]
        ] == [
            ("user", incomplete, "clarification_answer"),
            ("assistant", second["answer"], "clarification"),
        ]

        # selected_scope is trusted session state, so provide it through the stored conversation.
        repo.save(
            session_id=session_id, status=saved["status"], original_query=original,
            state={**saved["state"], "selected_scope": scope}, clarification=saved["clarification"],
        )
        db.commit()
        monkeypatch.setattr(
            "app.services.research_conversation_service.analyze_topic_ambiguity",
            lambda query, llm: {
                "research_request": {"topic": "金融欺诈检测", "task_type": "generate_related_work"},
                "ambiguity": {"scopes": [], "question": "请选择另一个范围"},
                "needs_clarification": True,
            },
        )
        answer = "我的论文采用图神经网络检测金融交易欺诈，重点解决类别不平衡问题"
        result = service.handle(AgentRequest(
            session_id=session_id, user_query=answer, clarification_answer=answer,
        ))

        assert result["status"] == "completed"
        assert len(calls) == 1
        query, state = calls[0]
        assert query == original
        assert state["selected_scope"] == scope
        assert state["user_paper_profile"]["proposed_method"] == "图神经网络"
        assert "preflight:clarification_ready" not in progress
        assert repo.get(session_id)["status"] == "completed"


def test_main_agent_clarification_commits_running_before_resume(monkeypatch):
    session_id = "main-agent-clarification-order"
    original = "调研课堂行为分析论文"
    question = "你需要多少篇参考文献？"
    answer = "引用不少于5篇"

    with _db_session() as db:
        repo = ResearchSessionRepository(db)
        repo.save(
            session_id=session_id, status="needs_clarification", original_query=original,
            clarification={"kind": "main_agent", "needed": True, "question": question},
            state={
                "conversation_history": [
                    {"role": "user", "content": original, "type": "research_request"},
                    {"role": "assistant", "content": question, "type": "clarification"},
                ],
                "editable_research_state": {
                    "intent": "generate_review", "topic": "课堂行为分析",
                    "user_operation_sequence": 7, "user_clarifications": ["侧重课堂视频"],
                    "research_request": {"topic": "课堂行为分析"},
                    "result_status": "needs_clarification", "autonomous_verified_fingerprint": "old",
                },
            },
        )
        db.commit()

        service = ResearchConversationService(db, llm=ClearTopicLLM())
        calls = []
        save = service.repo.save
        commit = db.commit

        def trace_save(**kwargs):
            calls.append(("save", kwargs["status"]))
            if kwargs["status"] == "running":
                assert kwargs["session_id"] == session_id
                assert kwargs["original_query"] == original
                assert "clarification" not in kwargs
                item = kwargs["state"]["conversation_history"][-1]
                assert (item["role"], item["content"], item["type"]) == (
                    "user", answer, "clarification_answer",
                )
            return save(**kwargs)

        def trace_commit():
            calls.append(("commit", None))
            return commit()

        def resume(editable, *, should_cancel, progress_callback):
            assert calls[-2:] == [("save", "running"), ("commit", None)]
            calls.append(("resume", None))
            assert repo.get(session_id)["status"] == "running"
            assert editable["session_id"] == session_id
            assert editable["user_operation_sequence"] == 8
            assert editable["user_clarifications"] == ["侧重课堂视频", answer]
            assert editable["required_reference_count"] == 5
            assert editable["research_request"]["required_reference_count"] == 5
            assert "result_status" not in editable
            assert "autonomous_verified_fingerprint" not in editable
            return {"answer": "完成", "intent": "generate_review"}

        monkeypatch.setattr(service.repo, "save", trace_save)
        monkeypatch.setattr(db, "commit", trace_commit)
        monkeypatch.setattr("app.agent.graph._run_autonomous_pipeline", resume)

        result = service.handle(AgentRequest(
            session_id=session_id, user_query=answer, clarification_answer=answer,
        ))

        assert result["status"] == "completed"
        assert calls.count(("save", "running")) == calls.count(("resume", None)) == 1
        resumed = calls.index(("resume", None))
        assert calls[resumed + 1:resumed + 3] == [("save", "completed"), ("commit", None)]
        assert repo.get(session_id)["status"] == "completed"
