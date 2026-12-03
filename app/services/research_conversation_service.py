"""多轮研究会话编排服务。"""

from __future__ import annotations

import re
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.agent.topic_disambiguation import (
    analyze_topic_ambiguity,
    resolve_scope,
    resolve_scope_conversational,
)
from app.agent.query_rewrite import rewrite_research_query
from app.database.repositories import ResearchSessionRepository
from app.schemas.agent_schema import AgentRequest, ResearchRevisionRequest
from app.services.research_execution_service import with_artifact_store
from app.agent.quality_recovery_policy import (
    concrete_quality_input, explicit_constraint_change, forbidden_quality_actions,
)

# 质量决策问句的选项词表：问句措辞与解析判据同源。
# WHY: 问句曾提供"基于现有证据保守重写"，但解析器里 force_generate 的宽口径
# 正则 基于(?:当前|现有).{0,12}(?:…|写) 排在前面先命中，系统等于提供了一个自己
# 解析不了的选项——保守重写实际跑了完整 LLM 重写，支持率反而从 47.1% 掉到
# 36.1%。词表的遍历顺序即解析优先级，保守重写必须排在 force_generate 之前。
_QUALITY_DECISION_OPTIONS: dict[str, tuple[str, str, str]] = {
    # option_id: (action, 问句中的选项原文, 命中该选项的判据)
    "stop": ("stop", "结束本次任务", r"结束本次任务|结束任务"),
    "conservative_rewrite": (
        "regenerate_existing",
        "基于现有证据保守重写",
        r"保守重写|重新保守生成|保守生成",
    ),
    "accept_available": ("accept_available", "接受当前篇数", r"接受当前篇数"),
    "expand_time_range": ("expand_time_range", "扩大时间范围", r"扩大时间范围"),
    # WHY: 只兼容旧会话已展示的选项；检索并无“排除预印本”的开关，
    # 新问句不再声称此选项能扩大可用文献类型。
    "include_more_types": (
        "include_more_types",
        "纳入更多文献类型",
        r"纳入更多文献类型",
    ),
    "broaden_scope": ("broaden_scope", "放宽主题范围", r"放宽主题范围"),
    "retry_search": ("retry_search", "补充检索", r"补充检索"),
    "keep_searching": ("retry_search", "保持条件继续检索", r"保持条件继续检索"),
    "repair_taxonomy": ("repair_taxonomy", "自动重新分类", r"自动重新分类"),
    "best_effort_draft": (
        "force_generate",
        "直接基于现有证据生成最佳可用草稿",
        r"直接基于现有证据生成最佳可用草稿",
    ),
}

_QUALITY_DECISION_ORDER: tuple[str, ...] = (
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


def _quality_option_label(option_id: str) -> str:
    """取问句中使用的选项原文，使问句与解析器不可能各说各话。"""
    return _QUALITY_DECISION_OPTIONS[option_id][1]


# WHY: 预算耗尽/截止/租约失权是硬性执行停止，代表系统已无法继续自动工作。
# 会话结算必须如实呈现该停止原因，不能再转成质量澄清——否则用户被要求重新
# 提交或选择恢复动作，重跑只会再次撞上同一停止，并把系统停止包装成"用户
# 范围不明确"。取消/失权已分别落在 cancelled/failed 状态，这里覆盖预算类 blocked。
_HARD_EXECUTION_STOP_CODES = {
    "AgentBudgetExceeded", "agent_budget_exhausted",
    "agent_token_budget_exhausted", "AgentExecutionStale",
    "LLMProviderUnavailableError",
}


def _has_hard_execution_stop(result: dict[str, Any]) -> bool:
    private = result.get("research_state") or {}
    # WHY: 新协议的恢复决策已在Main循环内完成；会话结算不能在Main终止后另起恢复队列。
    # 旧会话继续兼容原恢复入口；用户显式再次恢复仍正常进入新的Main回合。
    if private.get("check_protocol_version") and private.get("result_status") in {"blocked", "failed", "cancelled"}:
        return True
    """判断结果是否因预算/截止/失权等硬性执行停止而终止。"""
    candidates: list[Any] = list(result.get("errors") or [])
    candidates.extend((result.get("research_state") or {}).get("errors") or [])
    return any(
        isinstance(item, dict) and item.get("code") in _HARD_EXECUTION_STOP_CODES
        for item in candidates
    )


def _terminal_status_for_exception(exc: BaseException) -> str:
    """把执行异常映射为会话终态，使 job/session/result 一致。

    WHY: 租约失权（AgentExecutionStale）继承 AgentCancelledError 以复用取消
    透传边界，但它不是用户取消，必须记 failed；否则前端显示"已取消"会掩盖
    真实失权原因，且与 job 服务的 stale→failed 分类不一致。
    """
    from app.agent.graph import AgentCancelledError
    from app.agent.execution_budget import AgentExecutionStale

    if isinstance(exc, AgentExecutionStale):
        return "failed"
    if isinstance(exc, AgentCancelledError):
        return "cancelled"
    return "failed"


_CHINESE_YEAR_DIGITS = {
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _extract_years(text: str) -> int:
    """从答复中抽取期望的时间跨度；未给出时沿用既有默认 5 年。"""
    number = re.search(r"近\s*(\d{1,2})\s*年", text)
    if number:
        return int(number.group(1))
    char = re.search(r"近\s*([四五六七八九十])\s*年", text)
    if char:
        return _CHINESE_YEAR_DIGITS.get(char.group(1), 5)
    return 5


def _extract_paper_count(text: str) -> int | None:
    """从答复中抽取用户明确写出的篇数。"""
    number = re.search(r"(\d{1,3})\s*篇", text)
    return int(number.group(1)) if number else None


class ResearchConversationService:
    """在耗时检索前处理主题澄清，并持久化可恢复状态。"""

    def __init__(
        self,
        db: Session,
        llm=None,
        agent_runner: Callable[..., dict] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> None:
        self.db = db
        self.repo = ResearchSessionRepository(db)
        if llm is None:
            from app.services.llm_service import LLMService

            llm = LLMService()
        self.llm = llm
        if agent_runner is None:
            from app.agent.graph import run_research_agent

            agent_runner = run_research_agent
        self.agent_runner = agent_runner
        self.should_cancel = should_cancel
        self.progress_callback = progress_callback

    def _retain_history(self, history):
        from app.services.durable_execution_service import active_runtime
        from app.services.research_memory_service import ResearchMemoryService
        runtime = active_runtime()
        if runtime:
            return ResearchMemoryService(self.db).archive_history(runtime.session_id, history)
        # 非执行期调用由仓储保存时归档；不在落库之前截断。
        return list(history)

    @with_artifact_store
    def handle(self, request: AgentRequest) -> dict[str, Any]:
        if self.should_cancel and self.should_cancel():
            from app.agent.graph import AgentCancelledError

            raise AgentCancelledError("任务在会话处理前已取消")
        if not request.session_id:
            raise ValueError("多轮研究请求必须提供 session_id")
        if request.resume_from_checkpoint:
            return self._resume_checkpoint(request)
        if request.clarification_answer:
            return self._resume_after_clarification(request)
        # 服务端兜底：同一 session 若正等待澄清，下一条自然语言消息
        # 默认就是该澄清回答。这样前端即使遗漏字段，也不会把回答
        # 误当成新的研究会话或新的主题请求。
        existing_session = self.repo.get(str(request.session_id))
        if existing_session and existing_session.get("status") == "needs_clarification":
            request.clarification_answer = request.user_query
            return self._resume_after_clarification(request)
        if existing_session and existing_session.get("status") == "blocked":
            saved_state = dict(existing_session.get("state") or {})
            snapshot = dict(saved_state.get("result_snapshot") or {})
            clarification = self._quality_clarification(snapshot, existing_session["original_query"], saved_state)
            decision = self._parse_quality_decision(
                request.user_query, clarification or {}
            )
            if clarification and decision:
                # WHY: blocked 会话中的恢复回答属于原任务；复用保存的证据和
                # 约束，执行前仍须重新授权，不能把恢复短句当成新研究主题。
                return self._resume_after_quality_decision(
                    session_id=str(request.session_id),
                    session=existing_session,
                    state=saved_state,
                    clarification=clarification,
                    answer=request.user_query,
                )
        return self._start_turn(request)

    def _resume_checkpoint(self, request: AgentRequest) -> dict[str, Any]:
        session = self.repo.get(str(request.session_id))
        if not session or session["status"] not in {"running", "failed", "cancelled", "blocked"}:
            raise ValueError("当前会话不处于可恢复的中断状态")
        state = dict(session.get("state") or {})
        editable = dict(state.get("editable_research_state") or {})
        from app.services.durable_execution_service import active_runtime
        runtime = active_runtime()
        if runtime:
            restored = runtime.restore()
            # WHY: 活动委派与显式配置修订以执行检查点为准，不能被较旧的会话结果覆盖。
            if restored.get('active_subagent') or restored.get('active_delegation_id') or restored.get('architecture_version') == 2:
                editable = restored
            elif restored.get('effective_config'):
                editable['effective_config'] = restored['effective_config']
        if not editable or not state.get("runtime_checkpoint_version"):
            raise ValueError("当前会话没有已提交的执行检查点")
        # WHY: 恢复是一个明确的新操作，只重决策未完成工作；原约束、证据和消耗全部保留。
        history = list(state.get("conversation_history") or [])
        history.append({"role": "user", "content": request.user_query, "type": "checkpoint_resume"})
        state["conversation_history"] = self._retain_history(history)
        from app.agent.graph import _run_autonomous_pipeline
        from app.agent.evidence_invalidation import prepare_resumed_card_rebuild
        from app.agent.orchestration import normalize_orchestration_mode

        normalize_orchestration_mode(editable)
        editable["user_operation_sequence"] = int(editable.get("user_operation_sequence") or 0) + 1
        prepare_resumed_card_rebuild(editable)
        result = _run_autonomous_pipeline(editable, should_cancel=self.should_cancel,
                                          progress_callback=self.progress_callback)
        return self._persist_or_pause_result(str(request.session_id), session["original_query"], state, result)

    def _start_turn(
        self,
        request: AgentRequest,
        trusted_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session_id = str(request.session_id)
        # trusted_state 只由服务内部的会话恢复路径提供；外部请求仍经过
        # AgentRequest 的公开字段白名单校验。
        initial_state = dict(trusted_state if trusted_state is not None else (request.state or {}))
        if request.delivery_mode is not None:
            initial_state["delivery_mode"] = request.delivery_mode
            if initial_state.get("effective_config"):
                # Existing tasks require the idle CAS revision API, not request-side overrides.
                if initial_state["effective_config"]["values"].get("review_delivery_mode") != request.delivery_mode:
                    raise ValueError("请先显式修订已保存任务的交付配置")
        if request.best_effort_on_failure is not None:
            initial_state["best_effort_on_failure"] = request.best_effort_on_failure
            initial_state["best_effort_policy_source"] = "request"
        elif "best_effort_on_failure" not in initial_state:
            from app.core.config import get_settings

            initial_state["best_effort_on_failure"] = bool(
                get_settings().enable_recovery_exhausted_best_effort_generation
            )
            initial_state["best_effort_policy_source"] = "configuration"
        # 顶层意图只在新研究请求上重新识别。澄清恢复由专用路径显式标记为
        # ``working_query``，避免把同一 session 携带的旧状态误当成当前请求。
        initial_state["intent_context_role"] = "request"
        # 一个对话只对应一个 session。新研究请求仍可在同一对话中开始，
        # 但必须保留历史上下文；研究证据等工作状态由本轮重新解析，
        # 避免把上一主题的论文池混入新主题。
        existing_session = self.repo.get(session_id)
        existing_state = (existing_session or {}).get("state") or {}
        if trusted_state is None:
            # WHY: 继承序号基线，统一由research_budget递增一次；同主题新研究也不能复用旧幂等结果。
            prior = existing_state.get("editable_research_state") or existing_state
            initial_state["user_operation_sequence"] = int(prior.get("user_operation_sequence") or 0)
        if "retrieval_profile" not in initial_state:
            from app.core.config import get_settings

            initial_state["retrieval_profile"] = (
                existing_state.get("retrieval_profile")
                or {"mode": "hybrid",
                    "version": "hybrid.v1"}
            )
        from app.agent.orchestration import normalize_orchestration_mode
        initial_state["agent_orchestration_mode"] = normalize_orchestration_mode(
            existing_state if existing_session else initial_state
        )
        history = list(
            initial_state.get("conversation_history")
            or existing_state.get("conversation_history")
            or []
        )
        current_query = str(request.user_query or "").strip()
        already_recorded = any(
            str(item.get("type") or "") == "research_request"
            and str(item.get("content") or "").strip() == current_query
            for item in history
            if isinstance(item, dict)
        )
        if current_query and not already_recorded:
            from app.services.research_memory_service import ResearchMemoryService

            memory = ResearchMemoryService(self.db)
            memory.import_legacy_history(session_id, initial_state)
            history.append({
                "role": "user",
                "content": current_query,
                "type": "research_request",
            })
            memory.append_event(
                session_id=session_id,
                event_type="research_request",
                payload={"content": current_query},
            )
        if history:
            initial_state["conversation_history"] = self._retain_history(history)
        if existing_state.get("revision_history") and "revision_history" not in initial_state:
            initial_state["revision_history"] = list(existing_state["revision_history"])

        # 能力检查必须早于主题消歧和论文检索，避免为不支持的任务消耗模型与数据源调用。
        from app.agent.unsupported_task_guard import check_unsupported_task

        guard = check_unsupported_task(request.user_query)
        initial_state["unsupported_task_guard"] = guard.model_dump(mode="json")
        if not guard.allowed:
            initial_state["conversation_history"] = [
                {"role": "user", "content": request.user_query, "type": "research_request"},
                {"role": "assistant", "content": guard.message, "type": "unsupported_task"},
            ]
            result = {
                "session_id": session_id,
                "status": "blocked",
                "answer": guard.message,
                "intent": None,
                "topic": None,
                "unsupported_task_guard": initial_state["unsupported_task_guard"],
                "generation_blocked": True,
                "core_deliverables": [item.value for item in guard.supported_deliverables],
                "steps": [
                    {
                        "step_name": "unsupported_task_guard",
                        "status": "blocked",
                        "tool_name": None,
                        "input_data": {"user_query": request.user_query},
                        "output_data": initial_state["unsupported_task_guard"],
                        "error": None,
                        "duration_ms": 0,
                    }
                ],
                "references": [],
                "paper_cards": [],
                "clusters": [],
                "errors": [],
            }
            initial_state["result_snapshot"] = dict(result)
            self.repo.save(
                session_id=session_id,
                status="blocked",
                original_query=request.user_query,
                state=initial_state,
            )
            self.db.commit()
            return result

        if self.progress_callback:
            self.progress_callback("preflight:semantic_parsing_and_scope", 0, 14)
        analysis = analyze_topic_ambiguity(request.user_query, llm=self.llm)
        if self.should_cancel and self.should_cancel():
            from app.agent.graph import AgentCancelledError

            raise AgentCancelledError("任务在主题消歧后已取消")
        initial_state["research_request"] = analysis["research_request"]
        initial_state["preflight_intent_result"] = analysis.get("intent_result")
        initial_state["canonical_topic"] = analysis["research_request"].get("topic")
        initial_state["research_semantic_frame"] = (
            analysis["research_request"].get("semantic_frame") or {}
        )
        initial_state["semantic_frame_source_query"] = request.user_query
        initial_state["topic_interpretations"] = analysis["ambiguity"].get("scopes") or []

        # 相关工作依赖用户自己的研究问题与方法方向，应在耗时检索前澄清。
        from app.agent.deliverable_router import (
            check_deliverable_readiness,
            extract_user_paper_profile,
            resolve_core_deliverables,
        )
        from app.schemas.deliverable_schema import CoreDeliverableType

        research_request = analysis["research_request"]
        core_deliverables = resolve_core_deliverables(
            str(research_request.get("task_type") or ""),
            research_request.get("requested_sections") or [],
        )
        initial_state["core_deliverables"] = [item.value for item in core_deliverables]
        profile = extract_user_paper_profile(request.user_query, initial_state)
        initial_state["user_paper_profile"] = profile.model_dump(mode="json")
        if CoreDeliverableType.RELATED_WORK in core_deliverables:
            readiness = check_deliverable_readiness(
                CoreDeliverableType.RELATED_WORK,
                initial_state,
                phase="pre_retrieval",
            )
            if not readiness.ready:
                question = readiness.clarification_question or "你的论文主要解决什么问题，并计划采用什么方法或研究路线？"
                clarification = {
                    "kind": "user_paper_profile",
                    "slot": "user_paper_profile",
                    "question": question,
                    "missing_inputs": readiness.missing_inputs,
                }
                initial_state["conversation_history"] = [
                    {"role": "user", "content": request.user_query, "type": "research_request"},
                    {"role": "assistant", "content": question, "type": "clarification"},
                ]
                self.repo.save(
                    session_id=session_id,
                    status="needs_clarification",
                    original_query=request.user_query,
                    state=initial_state,
                    clarification=clarification,
                )
                self.db.commit()
                return {
                    "session_id": session_id,
                    "status": "needs_clarification",
                    "answer": question,
                    "topic": research_request.get("topic"),
                    "research_request": research_request,
                    "clarification": clarification,
                    "steps": [], "references": [], "paper_cards": [], "clusters": [], "errors": [],
                }

        # 调用方已经显式指定范围时，完成交付物前置检查后不再重复消歧。
        if initial_state.get("selected_scope"):
            return self._run_and_persist(session_id, request.user_query, initial_state)

        if analysis["needs_clarification"]:
            if self.progress_callback:
                self.progress_callback("preflight:clarification_ready", 0, 14)
            clarification = analysis["ambiguity"]
            initial_state["conversation_history"] = [
                {"role": "user", "content": request.user_query, "type": "research_request"},
                {
                    "role": "assistant",
                    "content": clarification.get("question") or "请确认研究范围。",
                    "type": "clarification",
                },
            ]
            self.repo.save(
                session_id=session_id,
                status="needs_clarification",
                original_query=request.user_query,
                state=initial_state,
                clarification=clarification,
            )
            self.db.commit()
            return {
                "session_id": session_id,
                "status": "needs_clarification",
                "answer": clarification.get("question") or "请确认研究范围。",
                "topic": analysis["research_request"].get("topic"),
                "research_request": analysis["research_request"],
                "clarification": clarification,
                "steps": [],
                "references": [],
                "paper_cards": [],
                "clusters": [],
                "errors": [],
            }

        ambiguity = analysis["ambiguity"]
        if ambiguity.get("recommended_strategy") == "multi_branch":
            branches = ambiguity.get("scopes") or []
            combined_scope = {
                "scope_id": "multi_branch",
                "label": "跨分支综合",
                "description": "按识别出的多个研究范围进行综合检索",
                "include_terms": [
                    term for branch in branches for term in (branch.get("include_terms") or [])
                ],
                "exclude_terms": [],
                "seed_queries": [
                    query for branch in branches for query in (branch.get("seed_queries") or [])
                ],
                "branches": branches,
            }
            initial_state["selected_scope"] = combined_scope
            initial_state["intent_context_role"] = "working_query"
            scoped_query = build_scoped_query(request.user_query, combined_scope)
            from app.agent.research_semantic_parser import parse_research_semantics

            initial_state["research_semantic_frame"] = parse_research_semantics(
                scoped_query,
                str(initial_state.get("canonical_topic") or request.user_query),
                deliverables=initial_state.get("core_deliverables") or [],
                llm=self.llm,
            ).model_dump(mode="json")
            return self._run_and_persist(
                session_id,
                scoped_query,
                initial_state,
                original_query=request.user_query,
            )
        return self._run_and_persist(session_id, request.user_query, initial_state)

    def _resume_after_clarification(self, request: AgentRequest) -> dict[str, Any]:
        session_id = str(request.session_id)
        session = self.repo.get(session_id)
        if not session:
            raise ValueError("研究会话不存在或已过期，请重新提交原始研究请求")
        if session.get("status") != "needs_clarification":
            raise ValueError("当前研究会话没有待回答的澄清问题")

        clarification = session.get("clarification") or {}
        state = dict(session.get("state") or {})
        state.update(request.state or {})
        answer = request.clarification_answer or ""
        if clarification.get("kind") == "main_agent":
            from app.agent.graph import _run_autonomous_pipeline
            from app.services.research_memory_service import ResearchMemoryService
            editable = dict(state.get("editable_research_state") or {})
            prior_answers = list(editable.get("user_clarifications") or [])
            editable.setdefault("user_clarifications", []).append(answer)
            editable["session_id"] = session_id
            editable["user_operation_sequence"] = int(editable.get("user_operation_sequence") or 0) + 1
            editable.pop("result_status", None)
            editable.pop("clarification", None)
            from app.agent.slot_extractor import extract_slots
            from app.agent.research_semantic_parser import parse_research_semantics
            slots = extract_slots(answer, editable.get("intent") or "generate_review")
            updated_request = dict(editable.get("research_request") or {})
            keys = []
            if slots.year_range_explicit:
                keys += ["start_year", "end_year", "year_range_explicit", "strict_year_range"]
            if slots.max_papers_explicit:
                keys += ["required_reference_count", "max_papers", "max_papers_explicit", "retrieval_target", "generation_limit"]
            for key in keys:
                editable[key] = updated_request[key] = getattr(slots, key)
            editable["research_request"] = updated_request
            rewrite = rewrite_research_query(
                session["original_query"], str(clarification.get("question") or ""),
                answer, llm=self.llm, prior_answers=prior_answers,
            )
            editable["research_query_rewrite"] = rewrite
            semantic_query = rewrite["rewritten_query"]
            editable["user_query"] = semantic_query
            grounding_query = session["original_query"] + "\n" + "\n".join(editable["user_clarifications"])
            editable["research_semantic_frame"] = parse_research_semantics(
                semantic_query, str(editable.get("topic") or session["original_query"]),
                deliverables=editable.get("core_deliverables") or [], llm=self.llm,
                grounding_query=grounding_query,
            ).model_dump(mode="json")
            editable["semantic_frame_source_query"] = semantic_query
            if not editable["research_semantic_frame"].get("clarification_needed"):
                # WHY: 已回答的问题不能通过research_plan中的旧副本重新变成阻断事项。
                editable["clarification"] = {"needed": False}
            editable.pop("autonomous_verified_fingerprint", None)
            # WHY: 保留研究目标和已有证据，用户的新约束进入五字段后重新决策，
            # 不把澄清文本当成新主题，也不自动降低原有显式要求。
            history = list(state.get("conversation_history") or [])
            history.append({"role": "user", "content": answer, "type": "clarification_answer"})
            state["conversation_history"] = self._retain_history(history)
            memory = ResearchMemoryService(self.db)
            memory.append_event(session_id=session_id, event_type="clarification_answer",
                                payload={"content": answer, "resolved_question_ids": ["clarification"]})
            self.repo.save(session_id=session_id, status="running", original_query=session["original_query"], state=state)
            self.db.commit()
            result = _run_autonomous_pipeline(editable, should_cancel=self.should_cancel,
                                              progress_callback=self.progress_callback)
            return self._persist_or_pause_result(session_id, session["original_query"], state, result)
        if clarification.get("kind") == "quality_decision":
            return self._resume_after_quality_decision(
                session_id=session_id,
                session=session,
                state=state,
                clarification=clarification,
                answer=answer,
            )
        if clarification.get("kind") == "user_paper_profile":
            from app.agent.deliverable_router import (
                check_deliverable_readiness,
                extract_user_paper_profile,
            )
            from app.schemas.deliverable_schema import CoreDeliverableType

            profile = extract_user_paper_profile(
                answer,
                {"our_work": state.get("user_paper_profile") or state.get("our_work") or {}},
            )
            state["user_paper_profile"] = profile.model_dump(mode="json")
            state["our_work"] = {
                "research_problem": profile.research_problem,
                "method_name": profile.proposed_method or profile.research_direction or "",
                "method_summary": profile.proposed_method or profile.research_direction or "",
                "innovations": profile.main_contributions,
            }
            readiness = check_deliverable_readiness(
                CoreDeliverableType.RELATED_WORK, state, phase="pre_retrieval"
            )
            history = state.setdefault("conversation_history", [])
            history.append({"role": "user", "content": answer, "type": "clarification_answer"})
            if not readiness.ready:
                question = readiness.clarification_question or "请同时说明你的研究问题和计划采用的方法路线。"
                history.append({"role": "assistant", "content": question, "type": "clarification"})
                updated = {**clarification, "question": question, "missing_inputs": readiness.missing_inputs}
                self.repo.save(
                    session_id=session_id,
                    status="needs_clarification",
                    original_query=session["original_query"],
                    state=state,
                    clarification=updated,
                )
                self.db.commit()
                return {
                    "session_id": session_id, "status": "needs_clarification", "answer": question,
                    "topic": (state.get("research_request") or {}).get("topic"),
                    "research_request": state.get("research_request") or {}, "clarification": updated,
                    "steps": [], "references": [], "paper_cards": [], "clusters": [], "errors": [],
                }
            return self._start_turn(
                AgentRequest(
                    session_id=session_id,
                    user_query=session["original_query"],
                ),
                trusted_state=state,
            )
        if self.progress_callback:
            self.progress_callback("preflight:resolving_clarification", 0, 14)
        resolution = resolve_scope_conversational(clarification, answer, llm=self.llm)
        selected = resolution.get("selected_scope")
        history = state.setdefault("conversation_history", [])
        history.append(
            {
                "role": "user",
                "content": answer,
                "type": "clarification_answer",
            }
        )
        if not selected and resolution.get("needs_clarification"):
            question = resolution.get("question") or "你希望这次研究主要侧重哪个方向？"
            history.append(
                {
                    "role": "assistant",
                    "content": question,
                    "type": "clarification",
                }
            )
            clarification = {
                **clarification,
                "question": question,
                "turn_count": int(clarification.get("turn_count") or 1) + 1,
            }
            self.repo.save(
                session_id=session_id,
                status="needs_clarification",
                original_query=session["original_query"],
                state=state,
                clarification=clarification,
            )
            self.db.commit()
            return {
                "session_id": session_id,
                "status": "needs_clarification",
                "answer": question,
                "topic": (state.get("research_request") or {}).get("topic"),
                "research_request": state.get("research_request") or {},
                "clarification": clarification,
                "steps": [],
                "references": [],
                "paper_cards": [],
                "clusters": [],
                "errors": [],
            }

        direct = resolve_scope(clarification, answer)
        prior_answers = [
            str(item.get("content") or "") for item in history[:-1]
            if isinstance(item, dict) and item.get("type") == "clarification_answer"
        ]
        state["user_clarifications"] = [*prior_answers, answer]
        explicit_exclusions = [
            term.strip()
            for clause in re.findall(r"(?:排除|不包括|不纳入|剔除)([^，。；;,\n]{1,40})", answer)
            for term in re.split(r"[、]|(?:以及|并且)", clause)
            if term.strip()
        ]
        # WHY: 自由回答可越过候选列表；模型匹配候选只作解释，不带入候选排除词和检索词。
        state["selected_scope"] = {
            "scope_id": str(direct.get("scope_id") or "confirmed") if direct else "user_clarification",
            "label": str(direct.get("label") or answer) if direct else answer,
            "description": "",
            "include_terms": [],
            "exclude_terms": list(dict.fromkeys(explicit_exclusions)),
            "seed_queries": [],
        }
        state["intent_context_role"] = "working_query"
        state["topic_interpretations"] = clarification.get("scopes") or []
        from app.agent.slot_extractor import extract_requested_sections, extract_slots
        request_data = dict(state.get("research_request") or {})
        # WHY: 前一轮澄清可能已修订篇数/年份；最终回答只给研究视角时不能
        # 再退回原始数值。按用户轮次顺序合并，最后一次显式修订生效。
        for clarification_text in [*prior_answers, answer]:
            revision = extract_slots(
                clarification_text,
                request_data.get("task_type") or "generate_review",
            )
            if revision.year_range_explicit:
                for key in ("start_year", "end_year", "year_range_explicit", "strict_year_range"):
                    request_data[key] = getattr(revision, key)
            if revision.max_papers_explicit:
                for key in ("required_reference_count", "max_papers", "max_papers_explicit", "retrieval_target", "generation_limit"):
                    request_data[key] = getattr(revision, key)
            extra_sections = extract_requested_sections(clarification_text, "lookup")
            if extra_sections:
                request_data["requested_sections"] = (
                    extra_sections if re.search(r"改为|只要|仅需", clarification_text)
                    else list(dict.fromkeys([
                        *(request_data.get("requested_sections") or []), *extra_sections,
                    ]))
                )
        state["research_request"] = request_data
        rewrite = rewrite_research_query(
            session["original_query"],
            str(clarification.get("question") or ""),
            answer,
            llm=self.llm,
            confirmed_scope=str(direct.get("label") or "") if direct else "",
            prior_answers=prior_answers,
        )
        state["research_query_rewrite"] = rewrite
        scoped_query = rewrite["rewritten_query"]
        from app.agent.research_semantic_parser import parse_research_semantics

        semantic_query = "\n".join([
            session["original_query"].rstrip(), *prior_answers,
            str(direct.get("label") or "") if direct else answer.strip(),
        ])
        state["research_semantic_frame"] = parse_research_semantics(
            scoped_query,
            str((state.get("research_request") or {}).get("topic") or session["original_query"]),
            deliverables=state.get("core_deliverables") or [],
            llm=self.llm,
            grounding_query=semantic_query,
        ).model_dump(mode="json")
        state["semantic_frame_source_query"] = scoped_query
        state.pop("compiled_scope", None)
        state.pop("screening_protocol", None)
        return self._run_and_persist(
            session_id,
            scoped_query,
            state,
            original_query=session["original_query"],
        )

    def _resume_after_quality_decision(
        self,
        session_id: str,
        session: dict[str, Any],
        state: dict[str, Any],
        clarification: dict[str, Any],
        answer: str,
    ) -> dict[str, Any]:
        """理解用户对质量门禁的自由回答，并从最小必要阶段恢复。"""
        decision = self._parse_quality_decision(answer, clarification)
        history = list(state.get("conversation_history") or [])
        history.append({
            "role": "user",
            "content": answer,
            "type": "quality_decision_answer",
        })
        if decision is None:
            question = (
                "我无法把这句话映射为可执行的恢复动作。请按上一条消息明确提供"
                "所需输入或访问条件；如果不再继续，请说明结束任务。"
            )
            if clarification.get("required_user_input"):
                question = f"继续执行仍需要：{clarification['required_user_input']}。请提供对应材料，或结束任务。"
            updated = {
                **clarification,
                "question": question,
                "turn_count": int(clarification.get("turn_count") or 1) + 1,
            }
            history.append({"role": "assistant", "content": question, "type": "clarification"})
            state["conversation_history"] = self._retain_history(history)
            self.repo.save(
                session_id=session_id,
                status="needs_clarification",
                original_query=session["original_query"],
                state=state,
                clarification=updated,
            )
            self.db.commit()
            return self._clarification_result(session_id, state, updated, question)

        if decision["action"] == "stop":
            snapshot = dict(state.get("result_snapshot") or {})
            message = "已按你的决定结束本次任务；未通过质量门禁的正文不会作为正式结果交付。"
            snapshot.update({
                "session_id": session_id,
                "status": "blocked",
                "clarification": None,
                "termination_reason": "user_ended_unsatisfied_research",
                "answer": message,
            })
            history.append({"role": "assistant", "content": message, "type": "quality_decision"})
            state["conversation_history"] = self._retain_history(history)
            state["result_snapshot"] = snapshot
            self.repo.save(
                session_id=session_id,
                status="blocked",
                original_query=session["original_query"],
                state=state,
            )
            self.db.commit()
            return snapshot

        editable = dict(state.get("editable_research_state") or {})
        from app.agent.recovery.generation_recovery import recovery_action_count
        from app.core.config import get_settings
        from app.agent.recovery.evidence_recovery import route_recovery_stop_reason

        stop_reason = (
            "任务级恢复预算已耗尽"
            if recovery_action_count(editable or state) >= int(get_settings().recovery_total_action_budget)
            # WHY: 明确选择补检索可撤销旧的“不扩证”决定，但不能重置检索轮次或总预算。
            else route_recovery_stop_reason({**editable, "allow_evidence_expansion": True})
            if decision["action"] in {"retry_search", "include_more_types"} else ""
        )
        if stop_reason:
            return self._persist_exhausted_quality_result(
                session_id=session_id, original_query=session["original_query"], state=state,
                result=dict(state.get("result_snapshot") or {}),
                decision={"reason": stop_reason, "issues": clarification.get("blocking_issues") or []},
                history=history,
            )
        denied = forbidden_quality_actions({**state, **editable}, session["original_query"])
        action = decision["action"]
        if action in denied:
            if explicit_constraint_change(answer, action):
                changes = list(editable.get("quality_constraint_changes") or state.get("quality_constraint_changes") or [])
                changes.append({"action": action, "source_text": answer})
                editable["quality_constraint_changes"] = changes
                state["quality_constraint_changes"] = changes
                # WHY: 改约后旧恢复决策不再代表当前授权；历史及总预算仍保留。
                editable.pop("active_quality_recovery", None)
                editable.pop("quality_recovery_decision", None)
            else:
                return self._persist_exhausted_quality_result(
                    session_id=session_id, original_query=session["original_query"],
                    state=state, result=dict(state.get("result_snapshot") or {}),
                    decision={"reason": denied[action], "issues": clarification.get("blocking_issues") or []},
                    history=history,
                )
        recovery_attempts = int(
            editable.get("quality_recovery_attempts")
            or state.get("quality_recovery_attempts")
            or clarification.get("recovery_attempts")
            or 0
        )
        from app.agent.topic_disambiguation import reconcile_selected_scope_from_history

        reconciled_scope = reconcile_selected_scope_from_history(
            editable.get("selected_scope") or state.get("selected_scope"),
            state.get("topic_interpretations") or [],
            history,
        )
        if reconciled_scope:
            state["selected_scope"] = reconciled_scope
            editable["selected_scope"] = reconciled_scope
        research_request = dict(
            editable.get("research_request")
            or state.get("research_request")
            or {}
        )
        # 旧会话可能只将“至少 N 篇”保存在 research_request；恢复时把约束
        # 来源同步到工作状态，确保重试仍执行同一篇数门禁。
        if research_request.get("max_papers_explicit") is not None:
            editable["max_papers_explicit"] = bool(
                research_request.get("max_papers_explicit")
            )
        for key in ("required_reference_count", "max_papers"):
            if editable.get(key) is None and research_request.get(key) is not None:
                editable[key] = research_request[key]
        refreshed_frame = self._refresh_open_alternative_semantics(
            session["original_query"],
            history,
            editable.get("research_semantic_frame") or state.get("research_semantic_frame") or {},
            str(
                editable.get("canonical_topic")
                or state.get("canonical_topic")
                or research_request.get("topic")
                or session["original_query"]
            ),
            editable.get("core_deliverables") or state.get("core_deliverables") or [],
            llm=self.llm,
        )
        if refreshed_frame:
            editable["research_semantic_frame"] = refreshed_frame
            state["research_semantic_frame"] = refreshed_frame
            research_request["semantic_frame"] = refreshed_frame
        if decision["action"] == "force_generate":
            if not editable or not (editable.get("paper_cards") or []):
                raise ValueError("当前会话没有可用于生成的论文证据，请重新提交研究请求")
            # WHY: force_generate 是"照原要求尽力生成"，不是"把要求降到当前水平"。
            # 曾在此用阻断消息里的 actual（生成后即已引用篇数）覆盖
            # required_reference_count/max_papers，使 synthesis 的 cited < requested
            # 恒假、用户显式的 40 篇要求凭空消失并被判为达标。降低达标线只能由
            # accept_available 分支执行（用户明确说"接受当前 N 篇"，属授权路径）。
            editable.update({
                "best_effort_generation": True,
                "automatic_best_effort_generation": False,
                "allow_unvalidated_taxonomy": True,
                "quality_recovery_attempts": recovery_attempts,
                "research_request": research_request,
                "conversation_history": self._retain_history(history),
            })
            return self._regenerate_and_persist(
                session_id, session["original_query"], state, editable
            )
        if decision["action"] in {"accept_available", "regenerate_existing", "repair_taxonomy"}:
            available = int(
                decision.get("available")
                or clarification.get("available")
                or len(editable.get("paper_cards") or [])
            )
            if available < 1 or not editable:
                raise ValueError("当前会话没有可恢复的论文证据，请重新提交研究请求")
            if decision["action"] == "accept_available":
                if "original_required_reference_count" not in editable:
                    editable["original_required_reference_count"] = editable.get("required_reference_count")
                if "original_required_reference_count" not in research_request:
                    research_request["original_required_reference_count"] = research_request.get("required_reference_count")
                editable.update({
                    "required_reference_count": available,
                    "max_papers": available,
                    "max_papers_explicit": True,
                    "generation_limit": max(available, int(editable.get("generation_limit") or 0)),
                })
                research_request.update({
                    "required_reference_count": available,
                    "max_papers": available,
                    "max_papers_explicit": True,
                })
            else:
                editable["conservative_regeneration"] = True
                if decision["action"] == "regenerate_existing":
                    # “保守重写”要求回到严格证据边界；之前获准发布的
                    # best-effort 标记不能继续让本轮失败正文被当作可发布草稿。
                    editable["best_effort_generation"] = False
                    editable["automatic_best_effort_generation"] = False
                    editable["allow_unvalidated_taxonomy"] = False
                    editable.pop("forced_generation_issues", None)
                    if re.search(r"基于(?:当前|现有).{0,8}证据", str(answer or "")):
                        editable["allow_evidence_expansion"] = False
                        research_request["allow_evidence_expansion"] = False
                
            if decision["action"] == "repair_taxonomy":
                from app.schemas.taxonomy_schema import DynamicTaxonomy
                from app.tools.cluster_papers import taxonomy_fingerprint
                
                taxonomy_data = editable.get("dynamic_taxonomy") or state.get("dynamic_taxonomy") or {}
                if taxonomy_data and taxonomy_data.get("themes"):
                    current_fp = taxonomy_fingerprint(DynamicTaxonomy.model_validate(taxonomy_data))
                    last_fp = editable.get("last_taxonomy_fingerprint")
                    if last_fp and current_fp == last_fp:
                        raise ValueError(
                            "分类结果与上一版本相同，不能通过重复分类取得进展；"
                            "系统会保留现有证据和已验证检查点。"
                        )
                    editable["last_taxonomy_fingerprint"] = current_fp
                
                editable["force_taxonomy_remediation"] = True
                
            editable["research_request"] = research_request
            editable["conversation_history"] = self._retain_history(history)
            editable["quality_recovery_attempts"] = recovery_attempts + 1
            return self._regenerate_and_persist(
                session_id, session["original_query"], state, editable
            )

        if decision["action"] == "retry_search" and clarification.get("recovery_kind") == "focus_coverage":
            from app.agent.recovery.generation_recovery import decide_generation_recovery
            from app.core.config import get_settings
            from app.schemas.recovery_schema import RecoveryAction, RecoveryStatus

            # WHY: 用户撤销“禁止扩证”后必须重新运行质量恢复决策；普通 retry_search
            # 没有活动重点决策，在自主模式下可能只做路线补检索，仍漏掉缺失重点。
            editable["allow_evidence_expansion"] = True
            research_request["allow_evidence_expansion"] = True
            editable["research_request"] = research_request
            state["research_request"] = research_request
            state["editable_research_state"] = editable
            recovery = decide_generation_recovery(
                editable, max_actions=int(get_settings().recovery_total_action_budget)
            )
            recovery_data = recovery.model_dump(mode="json")
            if recovery.status == RecoveryStatus.EXHAUSTED:
                return self._persist_exhausted_quality_result(
                    session_id=session_id,
                    original_query=session["original_query"],
                    state=state,
                    result={"research_state": editable},
                    decision=recovery_data,
                    history=history,
                )
            if recovery.action != RecoveryAction.TARGETED_SEARCH:
                raise ValueError(f"当前重点补检索不能执行：{recovery.reason}")
            return self._execute_quality_recovery_decision(
                session_id=session_id,
                original_query=session["original_query"],
                state=state,
                result={"research_state": editable},
                decision=recovery_data,
                history=history,
            )

        # 生成后“引用篇数不足”不一定意味着证据池不足。若现有卡片已经达到
        # 用户要求，优先做确定性保守重写，避免用完全相同的查询重复检索。
        if decision["action"] == "retry_search" and clarification.get("phase") == "post_generation":
            requested = int(clarification.get("requested") or 0)
            evidence_pool = len(editable.get("paper_cards") or [])
            if requested and evidence_pool >= requested and editable:
                editable["conservative_regeneration"] = True
                editable["conversation_history"] = self._retain_history(history)
                editable["quality_recovery_attempts"] = recovery_attempts + 1
                return self._regenerate_and_persist(
                    session_id, session["original_query"], state, editable
                )

        # 改变检索边界时以 editable_research_state 为工作底稿，复用前轮候选、
        # 详情和证据卡片；只有范围本身被重新定义时才需要完整重新规划。
        query_suffix = ""
        editable["quality_recovery_attempts"] = recovery_attempts + 1
        state["quality_recovery_attempts"] = recovery_attempts + 1
        if decision["action"] == "expand_time_range":
            years = int(decision.get("years") or 5)
            end_year = int(research_request.get("end_year") or editable.get("end_year") or 0)
            if not end_year:
                from app.utils.date_utils import current_year

                end_year = current_year()
            previous_start = int(
                research_request.get("start_year") or editable.get("start_year") or end_year
            )
            expanded_start = end_year - years + 1
            research_request.update({
                "start_year": expanded_start,
                "end_year": end_year,
                "year_range_explicit": True,
            })
            editable.update({
                "start_year": expanded_start,
                "end_year": end_year,
                "year_range_explicit": True,
                "incremental_retrieval": True,
                "incremental_search_window": {
                    "start_year": expanded_start,
                    "end_year": previous_start - 1,
                },
            })
            query_suffix = f"用户在质量决策中将时间范围扩大为近{years}年。"
        elif decision["action"] == "broaden_scope":
            research_request["scope_adjustment"] = answer
            relaxed_scope = dict(editable.get("selected_scope") or state.get("selected_scope") or {})
            relaxed_scope["exclude_terms"] = []
            relaxed_scope["label"] = str(relaxed_scope.get("label") or "研究范围") + "（已放宽）"
            editable["selected_scope"] = relaxed_scope
            state["selected_scope"] = relaxed_scope
            editable["incremental_retrieval"] = True
            query_suffix = f"用户在质量决策中放宽研究范围：{answer}"
        else:
            # WHY: 旧会话的 include_more_types 答案仍可恢复；文献类型从未
            # 被该字段筛除，因此按有界补检索执行，不写无人消费的开关。
            editable["incremental_retrieval"] = True
            editable["allow_evidence_expansion"] = True
            research_request["allow_evidence_expansion"] = True
            query_suffix = "用户要求保持当前约束并继续补充检索。"

        state["research_request"] = research_request
        state["intent_context_role"] = "working_query"
        state["conversation_history"] = self._retain_history(history)
        editable["research_request"] = research_request
        editable["conversation_history"] = self._retain_history(history)
        resumed_query = f"{session['original_query']}\n\n{query_suffix}"
        if decision["action"] in {
            "expand_time_range", "retry_search", "broaden_scope", "include_more_types"
        } and editable:
            return self._continue_retrieval_and_persist(
                session_id,
                session["original_query"],
                state,
                editable,
            )
        return self._run_and_persist(
            session_id,
            resumed_query,
            state,
            original_query=session["original_query"],
        )

    def _continue_retrieval_and_persist(
        self,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        editable: dict[str, Any],
    ) -> dict[str, Any]:
        """从持久化证据池继续检索，不重新执行语义解析与研究规划。"""
        self.repo.save(
            session_id=session_id,
            status="running",
            original_query=original_query,
            state=state,
        )
        self.db.commit()
        try:
            from app.agent.graph import continue_research_agent

            result = continue_research_agent(
                editable,
                should_cancel=self.should_cancel,
                progress_callback=self.progress_callback,
            )
        except Exception as exc:
            self.repo.save(
                session_id=session_id,
                status=_terminal_status_for_exception(exc),
                original_query=original_query,
                state=state,
            )
            self.db.commit()
            raise
        return self._persist_or_pause_result(
            session_id, original_query, state, result
        )

    @staticmethod
    def _refresh_open_alternative_semantics(
        original_query: str,
        history: list[dict[str, Any]],
        semantic_frame: dict[str, Any],
        canonical_topic: str,
        deliverables: list[str],
        llm=None,
    ) -> dict[str, Any] | None:
        """使用 LLM 重新解析旧会话语义；不再用连接词正则猜测方法关系。"""
        if llm is None:
            return None
        semantic_answers = [
            str(item.get("content") or "").strip()
            for item in history
            if item.get("type") == "clarification_answer"
            and str(item.get("content") or "").strip()
        ]
        semantic_text = "\n".join([str(original_query or "").strip(), *semantic_answers])

        from app.agent.research_semantic_parser import parse_research_semantics

        refreshed = parse_research_semantics(
            semantic_text,
            canonical_topic,
            deliverables=deliverables,
            llm=llm,
        ).model_dump(mode="json")
        return refreshed if refreshed.get("evidence_requirements") else None

    @staticmethod
    def _parse_quality_decision(
        answer: str,
        clarification: dict[str, Any],
    ) -> dict[str, Any] | None:
        text = str(answer or "").strip().lower()
        # 先剔除否定式表达（“不要取消”“别停止”），避免被误判为停止指令；
        # “不想做”“不做了”等独立停止短语不受影响。
        text = re.sub(
            r"(?:不要|不想|先别|别|不能|不可|无需|不用)(?:取消任务|取消|停止|结束|终止)",
            "",
            text,
        )
        post_generation = clarification.get("phase") == "post_generation"
        has_count_issue = any(
            issue.get("code") in {
                "minimum_references_not_met", "minimum_cited_references_not_met"
            }
            for issue in clarification.get("blocking_issues") or []
        )
        # 问句原样选项优先于自由文本模式：系统提供的每个选项都必须能被解析，
        # 否则会反复追问，或落到语义相反的分支（保守重写 → 强制重新生成）。
        for option_id in _QUALITY_DECISION_ORDER:
            action, _label, pattern = _QUALITY_DECISION_OPTIONS[option_id]
            if not re.search(pattern, text):
                continue
            if option_id == "stop":
                return {"action": "stop"}
            if option_id == "conservative_rewrite":
                if not post_generation:
                    continue
                return {
                    "action": action,
                    "available": clarification.get("available"),
                }
            if option_id == "accept_available":
                # 无篇数类阻断时"接受当前篇数"就是"照现状生成"，沿用既有语义。
                if not has_count_issue:
                    return {"action": "force_generate"}
                return {
                    "action": action,
                    "available": (
                        _extract_paper_count(text) or clarification.get("available")
                    ),
                }
            if option_id == "expand_time_range":
                return {"action": action, "years": _extract_years(text)}
            return {"action": action}
        if re.search(r"结束|停止|不做了|取消任务|取消|不想做", text):
            return {"action": "stop"}
        # 保守重写必须排在 force_generate 之前：后者的宽口径正则
        # 基于(?:当前|现有).{0,12}(?:…|写) 会吞掉"基于现有证据保守重写"。
        if post_generation and re.search(
            r"保守重写|重新保守生成|保守生成|重新生成|重新写|重写", text
        ):
            return {
                "action": "regenerate_existing",
                "available": clarification.get("available"),
            }
        if re.search(
            r"直接生成|立即生成|就此生成|按(?:当前|现有).{0,8}生成|生成(?:当前|现有).{0,8}(?:正文|草稿|结果)"
            # 宽口径的"直接…"句式：用户常答"直接基于现有证据生成最佳可用草稿"，
            # "直接"与"生成/草稿"之间隔了其他词，逐字模式匹配不上导致反复追问。
            r"|直接.{0,12}(?:生成|草稿|输出|写)"
            r"|基于(?:当前|现有).{0,12}(?:生成|草稿|输出|写)"
            r"|(?:当前|现有).{0,6}最佳.{0,6}(?:草稿|版本|结果)"
            r"|最佳(?:可用)?草稿"
            # blocked 会话提供的短动作也必须被当作交付策略。限定“草稿”可避免
            # 把普通的“生成研究现状”误识别为绕过门禁。
            r"|(?:强制)?生成.{0,6}(?:可用)?草稿",
            text,
        ):
            return {"action": "force_generate"}
        # 特异性高的意图优先匹配，避免 "接受/继续生成" 等宽泛模式覆盖具体意图
        if re.search(r"近\s*[四五六七八九十\d]+\s*年|扩大.*年|扩大.*时间|放宽.*时间|更长.*时间", text):
            return {"action": "expand_time_range", "years": _extract_years(text)}
        if re.search(r"预印本|会议论文|更多文献类型|更多类型", text):
            return {"action": "include_more_types"}
        if re.search(r"重新分类|修复分类|排除.*低相关|删除.*兜底|处理.*其他", text):
            return {"action": "repair_taxonomy"}
        if re.search(r"放宽.*(?:主题|范围)|扩大.*(?:主题|范围)|相邻领域|交叉领域", text):
            return {"action": "broaden_scope"}
        if re.search(r"补充检索|补充搜索|继续检索|继续搜索|保持.*条件|不要改变.*范围|再找", text):
            return {"action": "retry_search"}
        if re.search(r"接受|就按|按当前|当前篇数|少于|降低.*篇|继续生成", text):
            if not has_count_issue:
                return {"action": "force_generate"}
            return {
                "action": "accept_available",
                "available": (
                    _extract_paper_count(text) or clarification.get("available")
                ),
            }
        return None

    @staticmethod
    def _quality_clarification(
        result: dict[str, Any], original_query: str = "", state: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        gate = result.get("quality_gate") or {}
        if gate.get("passed") is not False:
            return None
        # 只有明确获准发布的 best-effort 草稿才进入 partial 终态；普通失败
        # 草稿仍处于隔离区，必须进入质量决策流程，不能被当作可展示结果。
        if gate.get("draft_released") is True:
            return None
        issues = gate.get("blocking_issues") or []
        issue_codes = {str(issue.get("code") or "") for issue in issues}
        if "deliverable_generation_failed" in issue_codes:
            # WHY: 运行时编程错误无法通过检索、重写或重验改善。让它进入质量
            # 恢复会重复执行同一故障并耗尽任务预算；保留原始技术错误终态，
            # 修复部署后由下一次研究请求使用全新的任务预算重新执行。
            return None
        phase = str(gate.get("phase") or "post_generation")
        count_issue = next(
            (
                issue for issue in issues
                if issue.get("code") in {
                    "minimum_references_not_met",
                    "minimum_planned_references_not_met",
                    "minimum_cited_references_not_met",
                }
            ),
            None,
        )
        requested = int(
            (count_issue or {}).get("requested")
            # WHY: 阻断列表缺少数量项时不得显示 requested=0；回退到权威需求
            # （readiness/研究状态/结果保留的 required_reference_count），确保
            # 用户始终看到真实的篇数要求（如 40），而不是被清空的 0。
            or (result.get("generation_readiness") or {}).get("requested_minimum_references")
            or (result.get("research_state") or {}).get("required_reference_count")
            or result.get("required_reference_count")
            or 0
        )
        # WHY: 0 是已核验的有效计数，不能用 or 回退成原始卡片数。
        available = next((int(value) for value in (
            (count_issue or {}).get("available"), (count_issue or {}).get("actual"),
            (result.get("generation_readiness") or {}).get("usable_reference_count"),
            len(result.get("paper_cards") or []),
        ) if value is not None), 0)
        evidence_pool_available = len(result.get("paper_cards") or [])
        if count_issue and phase == "post_generation" and evidence_pool_available >= requested:
            question = (
                f"现有证据池包含 {evidence_pool_available} 篇论文，但正文当前只有效引用了 {available} 篇，"
                f"未达到至少 {requested} 篇的要求。你希望{_quality_option_label('conservative_rewrite')}、"
                f"{_quality_option_label('retry_search')}，还是{_quality_option_label('stop')}？"
            )
        elif count_issue:
            question = (
                f"当前只核验到 {available} 篇可用论文，未达到至少 {requested} 篇的要求。"
                f"你希望{_quality_option_label('accept_available')}、"
                f"{_quality_option_label('expand_time_range')}、"
                f"{_quality_option_label('broaden_scope')}，"
                f"还是{_quality_option_label('keep_searching')}？"
            )
        elif issue_codes & {"fallback_theme_present", "taxonomy_not_ready"}:
            question = (
                "当前论文数量已经足够，但动态分类仍包含兜底或单篇碎片主题。"
                f"你可以{_quality_option_label('best_effort_draft')}，也可以"
                f"{_quality_option_label('repair_taxonomy')}、"
                f"{_quality_option_label('retry_search')}、"
                f"{_quality_option_label('broaden_scope')}或{_quality_option_label('stop')}。"
            )
        elif phase == "pre_generation":
            # WHY: 写作前被阻断（授权/重点缺口等）不等于检查点缺失。只有
            # _resume_checkpoint 的真实读取/还原失败才报告检查点不可恢复；这里
            # 只陈述当前证据未达写作前提，并给出能推进任务的真实选项。
            question = (
                "当前证据尚未满足写作前的硬性要求，未通过核验的内容不会交付。"
                f"你可以{_quality_option_label('best_effort_draft')}、"
                f"{_quality_option_label('retry_search')}，"
                f"或{_quality_option_label('stop')}。"
            )
        else:
            # WHY: 普通门禁失败不得推断检查点缺失。草稿确已隔离（未发布），
            # 如实说明并给出修复/最佳努力/停止的真实选项。
            question = (
                "未通过验证的草稿已被隔离，不会作为正式结果交付。"
                f"你可以{_quality_option_label('conservative_rewrite')}、"
                f"{_quality_option_label('best_effort_draft')}，"
                f"或{_quality_option_label('stop')}。"
            )
        policy_state = {**(state or {}), **((state or {}).get("editable_research_state") or {}),
                        **(result.get("research_state") or {})}
        denied = forbidden_quality_actions(policy_state, original_query)
        options = None
        if denied:
            # 展示与执行共用授权判断；旧 gate 的自由文本选项不能绕过过滤。
            options = [label for action, label, _ in _QUALITY_DECISION_OPTIONS.values()
                       if action not in denied and action in {"accept_available", "expand_time_range", "broaden_scope", "stop"}]
            options = list(dict.fromkeys(options))
            missing = concrete_quality_input(issues)
            question = (f"当前可用证据 {available}/{requested}，未满足交付要求。"
                        + (f"继续需要：{missing}。" if missing else "当前要求保持不变。"))
            if not missing:
                question += "可执行的恢复将先在原约束和预算内进行。"
        return {
            "kind": "quality_decision",
            "slot": "quality_decision",
            "phase": phase,
            "question": question,
            "requested": requested,
            "available": available,
            "evidence_pool_available": evidence_pool_available,
            "blocking_issues": issues,
            "recovery_options": options if options is not None else gate.get("recovery_options") or [],
            "turn_count": 1,
            "recovery_attempts": 0,
            "resume_from": "generation_readiness" if phase == "pre_generation" else "post_generation_repair",
        }

    @staticmethod
    def _clarification_result(
        session_id: str,
        state: dict[str, Any],
        clarification: dict[str, Any],
        question: str,
    ) -> dict[str, Any]:
        snapshot = state.get("result_snapshot") or {}
        return {
            **snapshot,
            "session_id": session_id,
            "status": "needs_clarification",
            "answer": question,
            "clarification": clarification,
            "quality_failure_answer": snapshot.get("answer"),
            "steps": snapshot.get("steps") or [],
            "references": snapshot.get("references") or [],
            "paper_cards": snapshot.get("paper_cards") or [],
            "clusters": snapshot.get("clusters") or [],
            "errors": snapshot.get("errors") or [],
        }

    def _regenerate_and_persist(
        self,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        editable: dict[str, Any],
    ) -> dict[str, Any]:
        self.repo.save(
            session_id=session_id,
            status="running",
            original_query=original_query,
            state=state,
        )
        self.db.commit()
        try:
            from app.agent.graph import regenerate_research_agent

            # P0 修复已移除 regenerate_research_agent 的 db 参数（Agent 不应
            # 持有数据库会话），但两处调用点当时未同步更新，导致 TypeError。
            result = regenerate_research_agent(
                editable,
                should_cancel=self.should_cancel,
                progress_callback=self.progress_callback,
            )
        except Exception as exc:
            self.repo.save(
                session_id=session_id,
                status=_terminal_status_for_exception(exc),
                original_query=original_query,
                state=state,
            )
            self.db.commit()
            raise
        return self._persist_or_pause_result(
            session_id, original_query, state, result
        )

    def _persist_or_pause_result(
        self,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        result["session_id"] = session_id
        history = list(state.get("conversation_history") or [])
        if not history:
            history.append({"role": "user", "content": original_query, "type": "research_request"})
        snapshot = {
            key: value for key, value in result.items()
            if key not in {"research_state", "session_id", "status", "clarification"}
        }
        persisted_state = {
            **state,
            "topic": result.get("topic"),
            "intent": result.get("intent"),
            "selected_paper_ids": [
                card.get("paper_id") for card in (result.get("paper_cards") or [])
            ],
            "editable_research_state": result.get("research_state") or state.get("editable_research_state") or {},
            "result_snapshot": snapshot,
            "revision_history": list(state.get("revision_history") or []),
            "revision_number": int(state.get("revision_number") or 0),
        }
        # WHY: 模型可见上下文是可重建视图，必须与本次可编辑研究状态使用
        # 同一来源指纹持久化。将其存成独立 artifact 后，后续任务只传引用，
        # 不需要在主 Agent 上下文中携带完整论文卡和历史轨迹。
        from app.services.research_artifact_service import ResearchArtifactService

        authoritative_state = result.get("research_state") or state
        authoritative_state["session_id"] = session_id
        from app.agent.orchestration import normalize_orchestration_mode

        persisted_state["agent_orchestration_mode"] = normalize_orchestration_mode(
            authoritative_state
        )
        ResearchArtifactService(self.db).persist_main_context(
            session_id, authoritative_state
        )
        from app.services.research_memory_service import ResearchMemoryService

        memory = ResearchMemoryService(self.db)
        memory.import_legacy_history(session_id, persisted_state)
        memory.append_event(
            session_id=session_id,
            event_type="research_result",
            payload={
                "findings": authoritative_state.get("main_agent_context", {}).get(
                    "key_evidence", []
                ),
                "decisions": authoritative_state.get("main_agent_context", {}).get(
                    "decisions", []
                ),
                "open_questions": authoritative_state.get("main_agent_context", {}).get(
                    "open_questions", []
                ),
                "citations": [
                    ref
                    for item in authoritative_state.get("main_agent_context", {}).get(
                        "key_evidence", []
                    )
                    for ref in item.get("source_refs", [])
                ],
            },
            source_refs=[authoritative_state.get("main_context_artifact_ref", "")],
        )
        persisted_state["research_memory_artifact_ref"] = memory.rebuild_summary(session_id)
        authoritative_state["research_memory_artifact_ref"] = persisted_state["research_memory_artifact_ref"]
        result["research_state"] = authoritative_state
        persisted_state["editable_research_state"] = authoritative_state
        persisted_state["main_context_artifact_ref"] = authoritative_state.get(
            "main_context_artifact_ref"
        )
        main_clarification = result.get("clarification") or authoritative_state.get("clarification") or {}
        if main_clarification.get("kind") == "main_agent" and main_clarification.get("needed"):
            question = main_clarification["question"]
            history.append({"role": "assistant", "content": question, "type": "clarification"})
            persisted_state["conversation_history"] = self._retain_history(history)
            self.repo.save(session_id=session_id, status="needs_clarification",
                           original_query=original_query, state=persisted_state, clarification=main_clarification)
            self.db.commit()
            return self._clarification_result(session_id, persisted_state, main_clarification, question)
        clarification = (
            self._quality_clarification(result, original_query, persisted_state)
            if result.get("status") not in {"failed", "cancelled"}
            and not _has_hard_execution_stop(result)
            else None
        )
        if clarification:
            automatic = self._auto_recover_actionable_result(
                session_id=session_id,
                original_query=original_query,
                state=persisted_state,
                result=result,
                clarification=clarification,
                history=history,
            )
            if automatic is not None:
                return automatic
            recovery_attempts = int(
                (result.get("research_state") or {}).get("quality_recovery_attempts")
                or persisted_state.get("quality_recovery_attempts")
                or 0
            )
            clarification["recovery_attempts"] = recovery_attempts
            question = clarification["question"]
            history.append({"role": "assistant", "content": question, "type": "quality_decision"})
            persisted_state["conversation_history"] = self._retain_history(history)
            self.repo.save(
                session_id=session_id,
                status="needs_clarification",
                original_query=original_query,
                state=persisted_state,
                clarification=clarification,
            )
            self.db.commit()
            return self._clarification_result(
                session_id, persisted_state, clarification, question
            )

        from app.agent.graph import derive_result_status

        raw_status = str(result.get("status") or derive_result_status(result))
        result_status = "completed" if raw_status == "success" else raw_status
        result["status"] = result_status
        history.append({
            "role": "assistant",
            "content": (
                "研究任务已完成" if result_status == "completed"
                else "研究任务部分完成" if result_status == "partial"
                else "研究任务未能完成"
            ),
            "type": "generated_result",
            "paper_count": len(result.get("paper_cards") or []),
        })
        persisted_state["conversation_history"] = self._retain_history(history)
        persisted_state["result_snapshot"] = {
            key: value for key, value in result.items() if key != "research_state"
        }
        self.repo.save(
            session_id=session_id,
            status=result_status,
            original_query=original_query,
            state=persisted_state,
        )
        self.db.commit()
        return result

    def _auto_recover_actionable_result(
        self,
        *,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        result: dict[str, Any],
        clarification: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """诊断写作缺口，并在共享预算内执行无需用户改约束的恢复动作。"""
        if _has_hard_execution_stop(result):
            return None
        from app.agent.recovery.generation_recovery import decide_generation_recovery
        from app.core.config import get_settings
        from app.schemas.recovery_schema import RecoveryAction, RecoveryStatus

        private_state = result.get("research_state") or {}
        private_state.setdefault("user_query", original_query)
        private_state["quality_original_query"] = original_query
        if state.get("quality_constraint_changes"):
            private_state["quality_constraint_changes"] = state["quality_constraint_changes"]
        # 兼容修复前保存的会话：旧 research_state 没有携带引用表和逐句验证，
        # 但本轮 result 顶层仍有这些可信产物。恢复前把它们补进私有状态，确保
        # 候选版本退化时能事务式回到完整旧稿，而不是正文和引用表各回一半。
        recoverable_products = {
            key: result.get(key)
            for key in (
                "quality_gate", "generation_readiness", "paper_cards",
                "claim_verification", "claim_citation_consistency",
                "final_review_integrity", "citation_allocation_plan",
                "citation_allocation_plans", "references", "reference_papers",
                "citation_map", "citation_registry", "citation_validation",
                "citation_source_text", "citation_rendered_text",
                "generation_quality", "evidence_quality_report",
                "unique_cited_paper_count", "unique_valid_cited_paper_count",
                "final_requirement_met", "reference_coverage_stats",
                "required_reference_count", "review", "draft_available",
                "generation_blocked",
            )
            if result.get(key) is not None
        }
        private_state.update(recoverable_products)
        coverage = private_state.get("reference_coverage_stats") or {}
        private_state.setdefault(
            "unique_cited_paper_count", int(coverage.get("actual_cited") or 0)
        )
        private_state.setdefault(
            "unique_valid_cited_paper_count", int(coverage.get("final_valid") or 0)
        )
        result["research_state"] = private_state
        recovery_state = dict(private_state)
        settings = get_settings()
        decision = decide_generation_recovery(
            recovery_state,
            max_actions=int(settings.recovery_total_action_budget),
        )
        decision_data = decision.model_dump(mode="json")
        result["quality_recovery_decision"] = decision_data
        private_state["quality_recovery_decision"] = decision_data

        if decision.status == RecoveryStatus.EXHAUSTED:
            best_effort_on_failure = private_state.get(
                "best_effort_on_failure",
                state.get(
                    "best_effort_on_failure",
                    settings.enable_recovery_exhausted_best_effort_generation,
                ),
            )
            if bool(best_effort_on_failure):
                forced = self._run_exhausted_best_effort_generation(
                    session_id=session_id,
                    original_query=original_query,
                    state=state,
                    result=result,
                    decision=decision_data,
                    history=history,
                )
                if forced is not None:
                    return forced
            return self._persist_exhausted_quality_result(
                session_id=session_id,
                original_query=original_query,
                state=state,
                result=result,
                decision=decision_data,
                history=history,
            )
        if decision.action == RecoveryAction.REQUEST_USER_INPUT:
            denied = forbidden_quality_actions(private_state, original_query)
            missing = concrete_quality_input(decision_data["issues"])
            if missing:
                clarification.update(question=f"继续执行需要：{missing}。请提供对应材料或访问条件。",
                                     recovery_options=["提供所需材料或访问条件", "结束任务"],
                                     required_user_input=missing)
                return None
            if denied:
                labels = [label for action, label, _ in _QUALITY_DECISION_OPTIONS.values()
                          if action not in denied and action in {"accept_available", "expand_time_range", "broaden_scope", "stop"}]
                clarification.update(question="当前证据未达到原要求。你可以明确选择：" + "、".join(labels) + "。",
                                     recovery_options=labels)
                return None
            requested = int(clarification.get("requested") or 0)
            available = int(clarification.get("available") or 0)
            gap = max(requested - available, 0)
            if any(issue.get("category") == "reference_coverage" for issue in decision_data["issues"]):
                clarification.update({
                    "question": (
                        f"自动恢复已完成现有证据内可执行的分配和写作修复；当前有 "
                        f"{available} 篇通过有效性检查，距离要求的 {requested} 篇还差 {gap} 篇。"
                        "若保持原篇数，需要允许系统在原主题和时间范围内定向补充证据；"
                        "若只使用现有证据，请明确接受当前篇数。"
                    ),
                    "recovery_options": [
                        "允许在原主题和时间范围内定向补充证据",
                        f"接受当前 {available} 篇有效引用",
                        "结束任务",
                    ],
                    "required_user_input": decision.user_input_reason,
                })
            elif any(issue.get("category") == "focus_coverage" for issue in decision_data["issues"]):
                missing_focuses = list(dict.fromkeys(
                    str(focus).strip()
                    for issue in decision_data["issues"]
                    if issue.get("category") == "focus_coverage"
                    for focus in (issue.get("details") or {}).get("missing_focuses") or []
                    if str(focus).strip()
                ))
                focus_label = "、".join(missing_focuses) or "用户明确的研究重点"
                clarification.update({
                    "question": (
                        f"当前证据缺少对{focus_label}的直接支持，已验证内容和检查点均已保存。"
                        "若允许在原主题和时间范围内补充检索，可针对这些重点继续找证据；"
                        "也可明确接受未覆盖重点，生成标注限制的最佳可用草稿。"
                    ),
                    "recovery_options": [
                        _QUALITY_DECISION_OPTIONS["retry_search"][1],
                        _QUALITY_DECISION_OPTIONS["best_effort_draft"][1],
                        _QUALITY_DECISION_OPTIONS["stop"][1],
                    ],
                    "recovery_kind": "focus_coverage",
                    "required_user_input": decision.user_input_reason,
                })
            else:
                clarification.update({
                    "question": (
                        "系统已完成当前权限和预算内的自动恢复，但仍缺少继续执行所需的"
                        f"外部输入：{decision.user_input_reason}。已验证内容和检查点均已保存。"
                    ),
                    "recovery_options": ["提供所需材料或访问条件", "结束任务"],
                    "required_user_input": decision.user_input_reason,
                })
            return None
        if decision.action in {RecoveryAction.CONTINUE, RecoveryAction.DEGRADE}:
            return None
        return self._execute_quality_recovery_decision(
            session_id=session_id,
            original_query=original_query,
            state=state,
            result=result,
            decision=decision_data,
            history=history,
        )

    def _execute_quality_recovery_decision(
        self,
        *,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        result: dict[str, Any],
        decision: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        from app.agent.recovery.generation_recovery import start_recovery_action
        from app.schemas.recovery_schema import GenerationRecoveryDecision, RecoveryAction

        editable = dict(state.get("editable_research_state") or result.get("research_state") or {})
        if not editable or (not editable.get("paper_cards") and decision.get("action") != RecoveryAction.TARGETED_SEARCH.value):
            return None
        decision_obj = GenerationRecoveryDecision.model_validate(decision)
        start_recovery_action(editable, decision_obj)
        attempts = int(editable.get("quality_recovery_attempts") or 0) + 1
        editable["quality_recovery_attempts"] = attempts
        editable["conversation_history"] = self._retain_history(history)
        editable["best_effort_generation"] = False
        editable["automatic_best_effort_generation"] = False
        editable["allow_unvalidated_taxonomy"] = False
        editable.pop("forced_generation_issues", None)

        action = decision_obj.action
        step_by_action = {
            RecoveryAction.RECOMPUTE_STATE: "quality_recovery:recompute_state",
            RecoveryAction.REFRESH_EVIDENCE: "quality_recovery:refresh_evidence",
            RecoveryAction.REBUILD_STRUCTURE: "quality_recovery:rebuild_structure",
            RecoveryAction.REBUILD_CLAIMS: "quality_recovery:rebuild_claims",
            RecoveryAction.REALLOCATE_CITATIONS: "quality_recovery:reallocate_citations",
            RecoveryAction.REWRITE_SECTIONS: "quality_recovery:rewrite_sections",
            RecoveryAction.REVERIFY_CLAIMS: "quality_recovery:reverify_claims",
            RecoveryAction.TARGETED_SEARCH: "quality_recovery:targeted_search",
        }
        message_by_action = {
            RecoveryAction.RECOMPUTE_STATE: "正在刷新与当前证据版本不一致的派生状态。",
            RecoveryAction.REFRESH_EVIDENCE: "正在重新核验并提取现有论文的元数据与证据。",
            RecoveryAction.REBUILD_STRUCTURE: "正在依据现有证据重建研究结构并重新验证。",
            RecoveryAction.REBUILD_CLAIMS: "正在为可用证据重建主张授权和引用覆盖。",
            RecoveryAction.REALLOCATE_CITATIONS: "正在重新分配引用并修复缺少来源的章节。",
            RecoveryAction.REWRITE_SECTIONS: "正在仅重写未通过验证的章节。",
            RecoveryAction.REVERIFY_CLAIMS: "正在保留当前正文并重试未完成的语义主张验证。",
            RecoveryAction.TARGETED_SEARCH: "正在原主题和时间范围内定向补充缺失证据。",
        }
        history.append({
            "role": "assistant",
            "content": message_by_action.get(action, decision_obj.reason),
            "type": "quality_recovery_progress",
            "action": action.value,
            "attempt": attempts,
        })
        editable["conversation_history"] = self._retain_history(history)
        editable["target_section_ids"] = list(decision_obj.target_section_ids)
        editable["target_claim_ids"] = list(decision_obj.target_claim_ids)
        editable["conservative_regeneration"] = True

        if action == RecoveryAction.REBUILD_STRUCTURE:
            editable["force_taxonomy_remediation"] = True
        elif action == RecoveryAction.REBUILD_CLAIMS:
            editable["force_claim_plan_rebuild"] = True
        elif action == RecoveryAction.REWRITE_SECTIONS:
            # 无法从门禁定位章节时为空列表，此标志表示整篇按章节重写；若能
            # 定位，则 renderer 只强制生成 target_section_ids 中的章节。
            editable["force_section_rewrite"] = True
        elif action == RecoveryAction.REVERIFY_CLAIMS:
            editable["verification_only_recovery"] = True
        elif action == RecoveryAction.RECOMPUTE_STATE:
            request = editable.get("research_request") or {}
            for key in ("start_year", "end_year"):
                if request.get(key) is not None:
                    editable[key] = request[key]
            editable.pop("generation_readiness", None)
            editable.pop("state_invariant_check", None)
            # WHY: 陈旧派生报告一律丢弃，由下游节点针对当前快照重算。不在此处内联
            # 重算全局门禁，因为它的主张强度指标必须排在 claim_plans 之后才有意义。
            from app.agent.state_invariants import is_stale_evidence_snapshot

            for key in ("evidence_gap_report", "global_evidence_gate"):
                if is_stale_evidence_snapshot(editable.get(key) or {}, editable):
                    editable.pop(key, None)
        elif action == RecoveryAction.REFRESH_EVIDENCE:
            editable["refresh_existing_evidence"] = True
            editable["force_taxonomy_remediation"] = True
            editable["force_claim_plan_rebuild"] = True

        state["editable_research_state"] = editable
        state["quality_recovery_attempts"] = attempts
        state["recovery_action_count"] = editable.get("recovery_action_count")
        state["quality_recovery_history"] = editable.get("quality_recovery_history")
        state["conversation_history"] = self._retain_history(history)
        if self.progress_callback:
            current = int(editable.get("recovery_action_count") or 1)
            self.progress_callback(
                step_by_action.get(action, "quality_recovery"),
                current,
                max(current, current - 1 + int(decision_obj.remaining_budget)),
            )
        if action == RecoveryAction.TARGETED_SEARCH:
            editable["incremental_retrieval"] = True
            return self._continue_retrieval_and_persist(
                session_id, original_query, state, editable
            )
        return self._regenerate_and_persist(
            session_id, original_query, state, editable
        )

    def _run_exhausted_best_effort_generation(
        self,
        *,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        result: dict[str, Any],
        decision: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """恢复耗尽后，基于现有证据执行一次受控的最终草稿生成。"""
        from app.core.config import get_settings

        editable = dict(result.get("research_state") or {})
        if editable.get("automatic_best_effort_attempted"):
            return None
        issue_codes = {
            str(issue.get("code") or "")
            for issue in decision.get("issues") or []
            if isinstance(issue, dict)
        }
        non_generatable_codes = {
            "deliverable_generation_failed",
            "authentication_required",
            "human_action_required",
            "missing_user_material",
            "state_time_window_mismatch",
            "stale_evidence_snapshot",
            "recovery_readiness_conflict",
        }
        if issue_codes & non_generatable_codes:
            return None
        cards = list(editable.get("paper_cards") or [])
        coverage = editable.get("reference_coverage_stats") or {}
        readiness = editable.get("generation_readiness") or {}
        usable_count = int(
            coverage.get("evidence_backed")
            or readiness.get("usable_reference_count")
            or 0
        )
        requested_count = int(editable.get("required_reference_count") or 0)
        if (
            editable.get("max_papers_explicit")
            and requested_count > 0
            and usable_count / requested_count < float(
                get_settings().reference_coverage_best_effort_ratio
            )
        ):
            # WHY: 自动终局草稿也受用户新设的最低篇数比例约束；低于比例时
            # 不耗费一次 Writer 调用。用户单独确认的手动草稿策略仍独立处理。
            return None
        has_attributable_evidence = any(
            card.get("evidence_spans")
            or card.get("field_claims")
            or card.get("claims")
            or card.get("abstract")
            for card in cards
        )
        if not cards or usable_count <= 0 or not has_attributable_evidence:
            return None

        # WHY: 这是任务预算耗尽后的单次终态动作。它允许写作入口越过可写性
        # 门禁，但不删除门禁问题、不降低篇数要求，也不把草稿标成正式完成。
        editable.update({
            "automatic_best_effort_attempted": True,
            "automatic_best_effort_generation": True,
            "best_effort_generation": True,
            "allow_unvalidated_taxonomy": True,
            "conservative_regeneration": True,
        })
        history.append({
            "role": "assistant",
            "content": (
                "自动恢复已耗尽，正在基于当前可用证据生成一次明确标注限制的"
                "最佳可用草稿。"
            ),
            "type": "quality_recovery_progress",
            "action": "FINAL_BEST_EFFORT_GENERATION",
        })
        editable["conversation_history"] = self._retain_history(history)
        state["editable_research_state"] = editable
        state["conversation_history"] = self._retain_history(history)
        if self.progress_callback:
            self.progress_callback(
                "quality_recovery:final_best_effort_generation", 1, 1
            )
        return self._regenerate_and_persist(
            session_id, original_query, state, editable
        )

    def _persist_exhausted_quality_result(
        self,
        *,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        result: dict[str, Any],
        decision: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        vector = decision.get("progress") or {}
        remaining = [
            str(item.get("message") or item.get("code") or "未说明问题")
            for item in decision.get("issues") or []
        ]
        private_state = result.get("research_state") or {}
        saved_items: list[str] = []
        if private_state.get("section_checkpoints"):
            saved_items.append("已验证章节检查点")
        if private_state.get("quarantined_draft") or result.get("draft_available"):
            saved_items.append("隔离草稿")
        shortfall = int(vector.get("valid_reference_shortfall") or 0)
        parts = [str(decision.get("reason") or "当前约束下无法继续质量恢复") + "。"]
        if saved_items:
            parts.append("系统已保存" + "和".join(saved_items) + "。")
        if shortfall:
            parts.append(f"目前仍缺少 {shortfall} 篇有效引用。")
        if remaining:
            parts.append("剩余问题：" + "；".join(remaining))
        answer = "".join(parts)
        result.update({
            "session_id": session_id,
            "status": "blocked",
            "answer": answer,
            "quality_recovery_decision": decision,
            "clarification": None,
        })
        history.append({
            "role": "assistant",
            "content": answer,
            "type": "quality_recovery_exhausted",
        })
        state["conversation_history"] = self._retain_history(history)
        state["result_snapshot"] = {
            key: value for key, value in result.items()
            if key not in {"research_state", "session_id"}
        }
        self.repo.save(
            session_id=session_id,
            status="blocked",
            original_query=original_query,
            state=state,
        )
        self.db.commit()
        return result

    def _run_and_persist(
        self,
        session_id: str,
        query: str,
        state: dict[str, Any],
        original_query: str | None = None,
    ) -> dict[str, Any]:
        from app.agent.orchestration import normalize_orchestration_mode
        state["session_id"] = session_id
        normalize_orchestration_mode(state)
        self.repo.save(
            session_id=session_id,
            status="running",
            original_query=original_query or query,
            state=state,
        )
        self.db.commit()
        try:
            # Agent 只消费可序列化状态，不持有长生命周期数据库会话。
            # 持久化由本服务在节点运行前后负责。
            runner_kwargs = {"initial_state": state}
            if self.should_cancel is not None:
                runner_kwargs["should_cancel"] = self.should_cancel
            if self.progress_callback is not None:
                runner_kwargs["progress_callback"] = self.progress_callback
            result = self.agent_runner(query, **runner_kwargs)
        except Exception as exc:
            from app.agent.graph import AgentCancelledError
            from app.agent.execution_budget import AgentExecutionStale

            # WHY: 租约失效（AgentExecutionStale）继承 AgentCancelledError 以
            # 复用透传，但语义是 failed：它不是用户主动取消。
            cancelled = (
                isinstance(exc, AgentCancelledError)
                and not isinstance(exc, AgentExecutionStale)
            )
            self.repo.save(
                session_id=session_id,
                status="cancelled" if cancelled else "failed",
                original_query=original_query or query,
                state=state,
            )
            self.db.commit()
            raise

        return self._persist_or_pause_result(
            session_id,
            original_query or query,
            state,
            result,
        )

    @with_artifact_store
    def revise(self, request: ResearchRevisionRequest) -> dict[str, Any]:
        """排除指定论文并仅重跑聚类、生成和验证阶段。"""
        session = self.repo.get(request.session_id)
        if not session:
            raise ValueError("研究会话不存在或已过期")
        if session.get("status") not in {"completed", "partial"}:
            raise ValueError("只有已完成的研究会话可以修订")

        state = dict(session.get("state") or {})
        editable = dict(state.get("editable_research_state") or {})
        if not editable:
            raise ValueError("该会话由旧版本生成，没有可编辑研究状态，请重新生成一次")

        cards = list(editable.get("paper_cards") or [])
        known_ids = {
            str(card.get("paper_id") or "")
            for card in cards
            if card.get("paper_id")
        }
        excluded = {str(value) for value in request.excluded_paper_ids if str(value) in known_ids}
        instruction_text = request.instruction or ""
        requested_deliverable = None
        deliverable_patterns = (
            (r"研究背景|research_background", "research_background"),
            (r"研究现状|research_status", "research_status"),
            (r"相关工作|related_work", "related_work"),
            (r"叙述性综述|完整综述|narrative_review", "narrative_review"),
        )
        for pattern, value in deliverable_patterns:
            if re.search(pattern, instruction_text, re.IGNORECASE):
                requested_deliverable = value
                break
        if instruction_text:
            # 支持稳定 ID、完整标题以及“删除第 2、5 篇”等自然语言引用。
            excluded.update(paper_id for paper_id in known_ids if paper_id in instruction_text)
            for card in cards:
                title = str(card.get("title") or "").strip()
                if len(title) >= 4 and title in instruction_text:
                    excluded.add(str(card.get("paper_id")))
            if re.search(r"删除|去除|去掉|移除|排除|不符合", instruction_text):
                ordinal_numbers = {
                    int(value)
                    for value in re.findall(r"(?<!\d)(\d{1,3})(?!\d)", instruction_text)
                }
                chinese_digits = {
                    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
                    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
                }
                ordinal_numbers.update(
                    chinese_digits[value]
                    for value in re.findall(r"第([一二三四五六七八九十])篇", instruction_text)
                    if value in chinese_digits
                )
                for number in ordinal_numbers:
                    if 1 <= number <= len(cards):
                        paper_id = str(cards[number - 1].get("paper_id") or "")
                        if paper_id:
                            excluded.add(paper_id)
        if not excluded and not requested_deliverable:
            raise ValueError("没有识别到论文排除或交付物修改，请说明论文序号、标题或希望生成的四类任务")

        def keep(item: dict) -> bool:
            return str(item.get("paper_id") or "") not in excluded

        if excluded:
            editable["paper_details"] = [
                item for item in (editable.get("paper_details") or []) if keep(item)
            ]
            editable["paper_cards"] = [
                item for item in (editable.get("paper_cards") or []) if keep(item)
            ]
        if requested_deliverable:
            editable["core_deliverables"] = [requested_deliverable]
            editable["requested_sections"] = [requested_deliverable]
        # 仅修改交付物类型（未排除论文）时该键可能不存在，不能直接下标访问。
        if not (editable.get("paper_details") or []):
            raise ValueError("不能删除全部论文；请至少保留一篇")

        revision_number = int(state.get("revision_number") or 0) + 1
        instruction = request.instruction or f"排除 {len(excluded)} 篇不符合要求的论文"
        history = list(state.get("conversation_history") or [])
        history.append({"role": "user", "content": instruction, "type": "revision"})
        self.repo.save(
            session_id=request.session_id,
            status="running",
            original_query=session["original_query"],
            state={**state, "conversation_history": self._retain_history(history)},
        )
        self.db.commit()

        try:
            from app.agent.graph import regenerate_research_agent

            result = regenerate_research_agent(
                editable,
                should_cancel=self.should_cancel,
                progress_callback=self.progress_callback,
            )
        except Exception as exc:
            self.repo.save(
                session_id=request.session_id,
                status=_terminal_status_for_exception(exc),
                original_query=session["original_query"],
                state=state,
            )
            self.db.commit()
            raise

        # 与主流程 _persist_or_pause_result 对齐：门禁未过且无部分成功草稿时，
        # 进入澄清流程，而不是把未达标结果标记为 completed。硬性执行停止
        # （预算/截止/失权）优先按停止原因结算，不得转成质量澄清。
        clarification = (
            self._quality_clarification(result, session["original_query"], state)
            if not _has_hard_execution_stop(result)
            else None
        )
        if clarification:
            revision_status = "needs_clarification"
        else:
            from app.agent.graph import derive_result_status

            revision_status = derive_result_status(result)
        result.update(
            {
                "session_id": request.session_id,
                "status": revision_status,
                "revision_number": revision_number,
                "excluded_paper_ids": sorted(excluded),
                "incremental_regeneration": True,
            }
        )
        history.append(
            {
                "role": "assistant",
                "content": (
                    str(clarification.get("question"))
                    if clarification
                    else f"已排除 {len(excluded)} 篇论文并完成增量重生成"
                ),
                "type": "quality_decision" if clarification else "revised_result",
                "revision_number": revision_number,
            }
        )
        revisions = list(state.get("revision_history") or [])
        revisions.append(
            {
                "revision_number": revision_number,
                "instruction": instruction,
                "excluded_paper_ids": sorted(excluded),
                "remaining_paper_count": len(result.get("paper_cards") or []),
            }
        )
        snapshot = {key: value for key, value in result.items() if key != "research_state"}
        persisted = {
            **state,
            "editable_research_state": result.get("research_state") or editable,
            "result_snapshot": snapshot,
            "selected_paper_ids": [
                card.get("paper_id") for card in (result.get("paper_cards") or [])
            ],
            "excluded_paper_ids": sorted(
                set(state.get("excluded_paper_ids") or []) | excluded
            ),
            "conversation_history": self._retain_history(history),
            "revision_history": revisions,
            "revision_number": revision_number,
        }
        if clarification:
            automatic = self._auto_recover_actionable_result(
                session_id=request.session_id, original_query=session["original_query"],
                state=persisted, result=result, clarification=clarification, history=history,
            )
            if automatic is not None:
                return automatic
        self.repo.save(
            session_id=request.session_id,
            status=revision_status,
            original_query=session["original_query"],
            state=persisted,
            clarification=clarification,
        )
        self.db.commit()
        if clarification:
            return self._clarification_result(
                request.session_id, persisted, clarification, clarification["question"]
            )
        return result
