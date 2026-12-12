"""质量决策分发处理器。

从 ``ResearchConversationService._resume_after_quality_decision``
(原 346 行单方法)中提取出来。该方法本质是一个按 ``decision["action"]``
分发的分发表模式：9+ 个互斥或半互斥的处理分支共享同一组可变工作状态
(``state``/``editable``/``research_request``/``history`` 等)。

本模块把每个分支拆成一个独立的模块级函数，用 ``QualityDecisionContext``
承载这些共享的可变状态，使每个分支可以被单独阅读、测试和修改，不必
在 346 行里定位自己要改的那十几行。

WHY: 拆分只搬运控制流，不改变任何判断条件或执行顺序——
``ResearchConversationService._resume_after_quality_decision`` 现在是一个
顺序调用这些函数的瘦分发器，调用顺序与原方法逐行对应。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.agent.quality_recovery_policy import (
    explicit_constraint_change,
    forbidden_quality_actions,
)


class QualityDecisionServicePort(Protocol):
    """质量决策处理器依赖的最小会话服务接口，避免反向绑定完整会话服务类。"""

    db: Any
    repo: Any
    llm: Any

    def _retain_history(self, history: list[Any]) -> list[Any]: ...

    def _clarification_result(
        self,
        session_id: str,
        state: dict[str, Any],
        clarification: dict[str, Any],
        question: str,
    ) -> dict[str, Any]: ...

    def _persist_exhausted_quality_result(
        self,
        *,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        result: dict[str, Any],
        decision: dict[str, Any],
        history: list[Any],
    ) -> dict[str, Any]: ...

    def _refresh_open_alternative_semantics(
        self,
        original_query: str,
        history: list[Any],
        frame: dict[str, Any],
        topic: str,
        deliverables: list[str],
        *,
        llm: Any = None,
    ) -> dict[str, Any] | None: ...

    def _regenerate_and_persist(
        self,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        editable: dict[str, Any],
    ) -> dict[str, Any]: ...

    def _execute_quality_recovery_decision(
        self,
        *,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        result: dict[str, Any],
        decision: dict[str, Any],
        history: list[Any],
    ) -> dict[str, Any]: ...

    def _continue_retrieval_and_persist(
        self,
        session_id: str,
        original_query: str,
        state: dict[str, Any],
        editable: dict[str, Any],
    ) -> dict[str, Any]: ...

    def _run_and_persist(
        self,
        session_id: str,
        query: str,
        state: dict[str, Any],
        *,
        original_query: str,
    ) -> dict[str, Any]: ...


@dataclass
class QualityDecisionContext:
    """``_resume_after_quality_decision`` 全部分支共享的可变工作状态。

    字段语义与原方法局部变量完全对应；``editable``/``research_request``/
    ``recovery_attempts`` 在原方法里直到 ``stop``/``decision is None`` 分支
    之后才被赋值，因此这里允许为 ``None``/``0`` 的占位默认值。
    """

    service: QualityDecisionServicePort
    session_id: str
    session: dict[str, Any]
    state: dict[str, Any]
    clarification: dict[str, Any]
    answer: str
    decision: dict[str, Any]
    history: list[Any] = field(default_factory=list)
    editable: dict[str, Any] = field(default_factory=dict)
    research_request: dict[str, Any] = field(default_factory=dict)
    recovery_attempts: int = 0


def handle_unparseable_quality_decision(ctx: "QualityDecisionContext") -> dict[str, Any]:
    """对应 ``decision is None`` 分支（自由回答无法映射为恢复动作）。"""
    question = (
        "我无法把这句话映射为可执行的恢复动作。请按上一条消息明确提供"
        "所需输入或访问条件；如果不再继续，请说明结束任务。"
    )
    if ctx.clarification.get("required_user_input"):
        question = f"继续执行仍需要：{ctx.clarification['required_user_input']}。请提供对应材料，或结束任务。"
    updated = {
        **ctx.clarification,
        "question": question,
        "turn_count": int(ctx.clarification.get("turn_count") or 1) + 1,
    }
    ctx.history.append({"role": "assistant", "content": question, "type": "clarification"})
    ctx.state["conversation_history"] = ctx.service._retain_history(ctx.history)
    ctx.service.repo.save(
        session_id=ctx.session_id,
        status="needs_clarification",
        original_query=ctx.session["original_query"],
        state=ctx.state,
        clarification=updated,
    )
    ctx.service.db.commit()
    return ctx.service._clarification_result(ctx.session_id, ctx.state, updated, question)


def handle_quality_decision_stop(ctx: "QualityDecisionContext") -> dict[str, Any]:
    """对应 ``decision["action"] == "stop"`` 分支（用户选择结束任务）。"""
    snapshot = dict(ctx.state.get("result_snapshot") or {})
    message = "已按你的决定结束本次任务；未通过质量门禁的正文不会作为正式结果交付。"
    snapshot.update({
        "session_id": ctx.session_id,
        "status": "blocked",
        "clarification": None,
        "termination_reason": "user_ended_unsatisfied_research",
        "answer": message,
    })
    ctx.history.append({"role": "assistant", "content": message, "type": "quality_decision"})
    ctx.state["conversation_history"] = ctx.service._retain_history(ctx.history)
    ctx.state["result_snapshot"] = snapshot
    ctx.service.repo.save(
        session_id=ctx.session_id,
        status="blocked",
        original_query=ctx.session["original_query"],
        state=ctx.state,
    )
    ctx.service.db.commit()
    return snapshot


def check_quality_recovery_budget_exhausted(ctx: "QualityDecisionContext") -> dict[str, Any] | None:
    """检查任务级恢复预算是否已耗尽；耗尽则返回终止结果，否则返回 ``None``。

    必须在 ``ctx.editable`` 赋值之后、``check_quality_action_denied`` 之前调用。
    """
    from app.agent.recovery.evidence_recovery import route_recovery_stop_reason
    from app.agent.recovery.generation_recovery import recovery_action_count
    from app.core.config import get_settings

    stop_reason = (
        "任务级恢复预算已耗尽"
        if recovery_action_count(ctx.editable or ctx.state) >= int(get_settings().recovery_total_action_budget)
        # WHY: 明确选择补检索可撤销旧的"不扩证"决定，但不能重置检索轮次或总预算。
        else route_recovery_stop_reason({**ctx.editable, "allow_evidence_expansion": True})
        if ctx.decision["action"] in {"retry_search", "include_more_types"} else ""
    )
    if stop_reason:
        return ctx.service._persist_exhausted_quality_result(
            session_id=ctx.session_id, original_query=ctx.session["original_query"], state=ctx.state,
            result=dict(ctx.state.get("result_snapshot") or {}),
            decision={"reason": stop_reason, "issues": ctx.clarification.get("blocking_issues") or []},
            history=ctx.history,
        )
    return None


def check_quality_action_denied(ctx: "QualityDecisionContext") -> dict[str, Any] | None:
    """检查当前动作是否被禁止；被禁止且未显式改约则返回终止结果，否则返回 ``None``。

    若被禁止但用户显式改约，会原地修改 ``ctx.editable``/``ctx.state`` 并返回 ``None``
    让调用方继续往下走。
    """
    denied = forbidden_quality_actions({**ctx.state, **ctx.editable}, ctx.session["original_query"])
    action = ctx.decision["action"]
    if action in denied:
        if explicit_constraint_change(ctx.answer, action):
            changes = list(ctx.editable.get("quality_constraint_changes") or ctx.state.get("quality_constraint_changes") or [])
            changes.append({"action": action, "source_text": ctx.answer})
            ctx.editable["quality_constraint_changes"] = changes
            ctx.state["quality_constraint_changes"] = changes
            # WHY: 改约后旧恢复决策不再代表当前授权；历史及总预算仍保留。
            ctx.editable.pop("active_quality_recovery", None)
            ctx.editable.pop("quality_recovery_decision", None)
        else:
            return ctx.service._persist_exhausted_quality_result(
                session_id=ctx.session_id, original_query=ctx.session["original_query"],
                state=ctx.state, result=dict(ctx.state.get("result_snapshot") or {}),
                decision={"reason": denied[action], "issues": ctx.clarification.get("blocking_issues") or []},
                history=ctx.history,
            )
    return None


def reconcile_quality_decision_context(ctx: "QualityDecisionContext") -> None:
    """计算 ``recovery_attempts``，调和范围与 ``research_request``，刷新语义帧。

    原地修改 ``ctx``（赋值 ``ctx.recovery_attempts``/``ctx.research_request``，
    并可能更新 ``ctx.state``/``ctx.editable`` 里的 ``selected_scope``/
    ``research_semantic_frame``）。必须在 ``check_quality_action_denied`` 之后、
    任何 action 专属分支之前调用。
    """
    ctx.recovery_attempts = int(
        ctx.editable.get("quality_recovery_attempts")
        or ctx.state.get("quality_recovery_attempts")
        or ctx.clarification.get("recovery_attempts")
        or 0
    )
    from app.agent.topic_disambiguation import reconcile_selected_scope_from_history

    reconciled_scope = reconcile_selected_scope_from_history(
        ctx.editable.get("selected_scope") or ctx.state.get("selected_scope"),
        ctx.state.get("topic_interpretations") or [],
        ctx.history,
    )
    if reconciled_scope:
        ctx.state["selected_scope"] = reconciled_scope
        ctx.editable["selected_scope"] = reconciled_scope
    ctx.research_request = dict(
        ctx.editable.get("research_request")
        or ctx.state.get("research_request")
        or {}
    )
    # 旧会话可能只将"至少 N 篇"保存在 ctx.research_request；恢复时把约束
    # 来源同步到工作状态，确保重试仍执行同一篇数门禁。
    if ctx.research_request.get("max_papers_explicit") is not None:
        ctx.editable["max_papers_explicit"] = bool(
            ctx.research_request.get("max_papers_explicit")
        )
    for key in ("required_reference_count", "max_papers"):
        if ctx.editable.get(key) is None and ctx.research_request.get(key) is not None:
            ctx.editable[key] = ctx.research_request[key]
    refreshed_frame = ctx.service._refresh_open_alternative_semantics(
        ctx.session["original_query"],
        ctx.history,
        ctx.editable.get("research_semantic_frame") or ctx.state.get("research_semantic_frame") or {},
        str(
            ctx.editable.get("canonical_topic")
            or ctx.state.get("canonical_topic")
            or ctx.research_request.get("topic")
            or ctx.session["original_query"]
        ),
        ctx.editable.get("core_deliverables") or ctx.state.get("core_deliverables") or [],
        llm=ctx.service.llm,
    )
    if refreshed_frame:
        ctx.editable["research_semantic_frame"] = refreshed_frame
        ctx.state["research_semantic_frame"] = refreshed_frame
        ctx.research_request["semantic_frame"] = refreshed_frame


def handle_force_generate(ctx: "QualityDecisionContext") -> dict[str, Any]:
    """对应 ``decision["action"] == "force_generate"`` 分支。"""
    if not ctx.editable or not (ctx.editable.get("paper_cards") or []):
        raise ValueError("当前会话没有可用于生成的论文证据，请重新提交研究请求")
    # WHY: force_generate 是"照原要求尽力生成"，不是"把要求降到当前水平"。
    # 曾在此用阻断消息里的 actual（生成后即已引用篇数）覆盖
    # required_reference_count/max_papers，使 synthesis 的 cited < requested
    # 恒假、用户显式的 40 篇要求凭空消失并被判为达标。降低达标线只能由
    # accept_available 分支执行（用户明确说"接受当前 N 篇"，属授权路径）。
    ctx.editable.update({
        "best_effort_generation": True,
        "automatic_best_effort_generation": False,
        "allow_unvalidated_taxonomy": True,
        "quality_recovery_attempts": ctx.recovery_attempts,
        "research_request": ctx.research_request,
        "conversation_history": ctx.service._retain_history(ctx.history),
    })
    return ctx.service._regenerate_and_persist(
        ctx.session_id, ctx.session["original_query"], ctx.state, ctx.editable
    )


def handle_accept_regenerate_repair(ctx: "QualityDecisionContext") -> dict[str, Any]:
    """对应 ``decision["action"] in {"accept_available", "regenerate_existing", "repair_taxonomy"}`` 分支。"""
    available = int(
        ctx.decision.get("available")
        or ctx.clarification.get("available")
        or len(ctx.editable.get("paper_cards") or [])
    )
    if available < 1 or not ctx.editable:
        raise ValueError("当前会话没有可恢复的论文证据，请重新提交研究请求")
    if ctx.decision["action"] == "accept_available":
        if "original_required_reference_count" not in ctx.editable:
            ctx.editable["original_required_reference_count"] = ctx.editable.get("required_reference_count")
        if "original_required_reference_count" not in ctx.research_request:
            ctx.research_request["original_required_reference_count"] = ctx.research_request.get("required_reference_count")
        ctx.editable.update({
            "required_reference_count": available,
            "max_papers": available,
            "max_papers_explicit": True,
            "generation_limit": max(available, int(ctx.editable.get("generation_limit") or 0)),
        })
        ctx.research_request.update({
            "required_reference_count": available,
            "max_papers": available,
            "max_papers_explicit": True,
        })
    else:
        ctx.editable["conservative_regeneration"] = True
        if ctx.decision["action"] == "regenerate_existing":
            # "保守重写"要求回到严格证据边界；之前获准发布的
            # best-effort 标记不能继续让本轮失败正文被当作可发布草稿。
            ctx.editable["best_effort_generation"] = False
            ctx.editable["automatic_best_effort_generation"] = False
            ctx.editable["allow_unvalidated_taxonomy"] = False
            ctx.editable.pop("forced_generation_issues", None)
            if re.search(r"基于(?:当前|现有).{0,8}证据", str(ctx.answer or "")):
                ctx.editable["allow_evidence_expansion"] = False
                ctx.research_request["allow_evidence_expansion"] = False

    if ctx.decision["action"] == "repair_taxonomy":
        from app.schemas.taxonomy_schema import DynamicTaxonomy
        from app.tools.cluster_papers import taxonomy_fingerprint

        taxonomy_data = ctx.editable.get("dynamic_taxonomy") or ctx.state.get("dynamic_taxonomy") or {}
        if taxonomy_data and taxonomy_data.get("themes"):
            current_fp = taxonomy_fingerprint(DynamicTaxonomy.model_validate(taxonomy_data))
            last_fp = ctx.editable.get("last_taxonomy_fingerprint")
            if last_fp and current_fp == last_fp:
                raise ValueError(
                    "分类结果与上一版本相同，不能通过重复分类取得进展；"
                    "系统会保留现有证据和已验证检查点。"
                )
            ctx.editable["last_taxonomy_fingerprint"] = current_fp

        ctx.editable["force_taxonomy_remediation"] = True

    ctx.editable["research_request"] = ctx.research_request
    ctx.editable["conversation_history"] = ctx.service._retain_history(ctx.history)
    ctx.editable["quality_recovery_attempts"] = ctx.recovery_attempts + 1
    return ctx.service._regenerate_and_persist(
        ctx.session_id, ctx.session["original_query"], ctx.state, ctx.editable
    )


def handle_retry_search_focus_coverage(ctx: "QualityDecisionContext") -> dict[str, Any]:
    """对应 ``decision["action"] == "retry_search" and clarification.get("recovery_kind") == "focus_coverage"`` 分支。"""
    from app.agent.recovery.generation_recovery import decide_generation_recovery
    from app.core.config import get_settings
    from app.schemas.recovery_schema import RecoveryAction, RecoveryStatus

    # WHY: 用户撤销"禁止扩证"后必须重新运行质量恢复决策；普通 retry_search
    # 没有活动重点决策，在自主模式下可能只做路线补检索，仍漏掉缺失重点。
    ctx.editable["allow_evidence_expansion"] = True
    ctx.research_request["allow_evidence_expansion"] = True
    ctx.editable["research_request"] = ctx.research_request
    ctx.state["research_request"] = ctx.research_request
    ctx.state["editable_research_state"] = ctx.editable
    recovery = decide_generation_recovery(
        ctx.editable, max_actions=int(get_settings().recovery_total_action_budget)
    )
    recovery_data = recovery.model_dump(mode="json")
    if recovery.status == RecoveryStatus.EXHAUSTED:
        return ctx.service._persist_exhausted_quality_result(
            session_id=ctx.session_id,
            original_query=ctx.session["original_query"],
            state=ctx.state,
            result={"research_state": ctx.editable},
            decision=recovery_data,
            history=ctx.history,
        )
    if recovery.action != RecoveryAction.TARGETED_SEARCH:
        raise ValueError(f"当前重点补检索不能执行：{recovery.reason}")
    return ctx.service._execute_quality_recovery_decision(
        session_id=ctx.session_id,
        original_query=ctx.session["original_query"],
        state=ctx.state,
        result={"research_state": ctx.editable},
        decision=recovery_data,
        history=ctx.history,
    )


def check_retry_search_post_generation_shortcut(ctx: "QualityDecisionContext") -> dict[str, Any] | None:
    """对应 ``decision["action"] == "retry_search" and clarification.get("phase") == "post_generation"`` 分支。

    若现有证据池已达到用户要求的篇数，走保守重写捷径并返回结果；
    否则返回 ``None`` 让调用方继续走增量检索路径。
    """
    requested = int(ctx.clarification.get("requested") or 0)
    evidence_pool = len(ctx.editable.get("paper_cards") or [])
    if requested and evidence_pool >= requested and ctx.editable:
        ctx.editable["conservative_regeneration"] = True
        ctx.editable["conversation_history"] = ctx.service._retain_history(ctx.history)
        ctx.editable["quality_recovery_attempts"] = ctx.recovery_attempts + 1
        return ctx.service._regenerate_and_persist(
            ctx.session_id, ctx.session["original_query"], ctx.state, ctx.editable
        )
    return None


def handle_incremental_retrieval_decision(ctx: "QualityDecisionContext") -> dict[str, Any]:
    """处理方法尾部的通用增量检索路径：``expand_time_range``/``broaden_scope``/
    其余（``retry_search``/``include_more_types`` 等）三条分支，以及最终的
    ``_continue_retrieval_and_persist``/``_run_and_persist`` 分发。

    必须在前面所有分支都未返回结果时调用，是原方法的收尾逻辑。
    """
    query_suffix = ""
    ctx.editable["quality_recovery_attempts"] = ctx.recovery_attempts + 1
    ctx.state["quality_recovery_attempts"] = ctx.recovery_attempts + 1
    if ctx.decision["action"] == "expand_time_range":
        years = int(ctx.decision.get("years") or 5)
        end_year = int(ctx.research_request.get("end_year") or ctx.editable.get("end_year") or 0)
        if not end_year:
            from app.utils.date_utils import current_year

            end_year = current_year()
        previous_start = int(
            ctx.research_request.get("start_year") or ctx.editable.get("start_year") or end_year
        )
        expanded_start = end_year - years + 1
        ctx.research_request.update({
            "start_year": expanded_start,
            "end_year": end_year,
            "year_range_explicit": True,
        })
        ctx.editable.update({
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
    elif ctx.decision["action"] == "broaden_scope":
        ctx.research_request["scope_adjustment"] = ctx.answer
        relaxed_scope = dict(ctx.editable.get("selected_scope") or ctx.state.get("selected_scope") or {})
        relaxed_scope["exclude_terms"] = []
        relaxed_scope["label"] = str(relaxed_scope.get("label") or "研究范围") + "（已放宽）"
        ctx.editable["selected_scope"] = relaxed_scope
        ctx.state["selected_scope"] = relaxed_scope
        ctx.editable["incremental_retrieval"] = True
        query_suffix = f"用户在质量决策中放宽研究范围：{ctx.answer}"
    else:
        # WHY: 旧会话的 include_more_types 答案仍可恢复；文献类型从未
        # 被该字段筛除，因此按有界补检索执行，不写无人消费的开关。
        ctx.editable["incremental_retrieval"] = True
        ctx.editable["allow_evidence_expansion"] = True
        ctx.research_request["allow_evidence_expansion"] = True
        query_suffix = "用户要求保持当前约束并继续补充检索。"

    ctx.state["research_request"] = ctx.research_request
    ctx.state["intent_context_role"] = "working_query"
    ctx.state["conversation_history"] = ctx.service._retain_history(ctx.history)
    ctx.editable["research_request"] = ctx.research_request
    ctx.editable["conversation_history"] = ctx.service._retain_history(ctx.history)
    resumed_query = f"{ctx.session['original_query']}\n\n{query_suffix}"
    if ctx.decision["action"] in {
        "expand_time_range", "retry_search", "broaden_scope", "include_more_types"
    } and ctx.editable:
        return ctx.service._continue_retrieval_and_persist(
            ctx.session_id,
            ctx.session["original_query"],
            ctx.state,
            ctx.editable,
        )
    return ctx.service._run_and_persist(
        ctx.session_id,
        resumed_query,
        ctx.state,
        original_query=ctx.session["original_query"],
    )
