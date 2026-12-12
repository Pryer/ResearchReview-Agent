"""执行上下文原语：预算检查、取消/租约闸门、线程上下文传递与检索用量记账。

本模块只持有作用域 ``ContextVar`` 与不依赖高层业务编排的内核原语，
允许 ``clients`` / ``database`` / ``storage`` / ``tools`` / ``deliverables``
直接向下依赖。
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import Any

from app.runtime_kernel.exceptions import (
    AgentActionTimeout,
    AgentBudgetExceeded,
    AgentExecutionCancelled,
    AgentExecutionStale,
    AgentFinalizationRequired,
    RuntimeConflict,
)

# WHY: 这些 ContextVar 统一由运行内核持有，由 services/agent 的作用域管理器
# 进入时 set、退出时 reset，不在模块间新增全局可变回调注册表。
_RUNTIME: ContextVar[Any] = ContextVar("durable_research_runtime", default=None)
_TASK: ContextVar[Any] = ContextVar("durable_research_task", default=None)
_ACTIVE: ContextVar[dict[str, Any] | None] = ContextVar("research_budget", default=None)
_ACTION_DEPTH: ContextVar[int] = ContextVar("research_action_depth", default=0)
_RESEARCH_STAGE: ContextVar[str] = ContextVar("research_stage", default="")
_ACTION_DEADLINE: ContextVar[float | None] = ContextVar("research_action_deadline", default=None)
_LOCK = threading.RLock()


def active_runtime():
    runtime = _RUNTIME.get()
    return runtime.for_current_thread() if runtime is not None else None


def active_task_id():
    return _TASK.get()


@contextmanager
def task_scope(task_id):
    token = _TASK.set(task_id)
    try:
        yield
    finally:
        _TASK.reset(token)


def active_budget():
    return _ACTIVE.get()


def _runtime_check(runtime):
    """把账本层 RuntimeConflict 转换为图内统一的"执行失效"终止异常。"""
    try:
        runtime.check()
    except RuntimeConflict as exc:
        raise AgentExecutionStale(str(exc)) from exc


def _runtime_persist_budget(runtime, ledger):
    """persist_budget 内部也会 check()；同样转换，避免裸 RuntimeConflict 被降级。"""
    try:
        runtime.persist_budget(ledger)
    except RuntimeConflict as exc:
        raise AgentExecutionStale(str(exc)) from exc


def reset_research_counters(ledger):
    """新研究任务边界重置工作计数；会话Token/请求与未决预留始终累计。"""
    totals = ledger.setdefault("prior_task_usage", {})
    for name in (
        "decision_rounds",
        "retrieval_used",
        "recovery_used",
        "actions_reserved",
        "actions_committed",
        "elapsed_seconds",
    ):
        totals[name] = totals.get(name, 0) + (ledger.get(name) or 0)
        ledger[name] = 0
    ledger["research_generation"] = int(ledger.get("research_generation") or 0) + 1
    ledger.pop("finalization_reserve", None)


def check_execution():
    runtime = active_runtime()
    if runtime:
        _runtime_check(runtime)
    current = _ACTIVE.get()
    if current:
        current["ledger"]["elapsed_seconds"] = (
            current["elapsed_base"] + time.monotonic() - current["started"]
        )
        if current.get("exhausted"):
            raise AgentBudgetExceeded(current["exhausted"])
        if (
            int(current["ledger"].get("llm_tokens") or 0)
            + int(current["ledger"].get("retrieval_model_tokens") or 0)
            > int(current["ledger"]["token_limit"])
        ):
            raise AgentBudgetExceeded("actual token usage exceeded the reserved budget")
        if current["cancel"] and current["cancel"]():
            raise AgentExecutionCancelled("research execution cancelled")
        if time.monotonic() >= current["deadline"]:
            action_deadline = _ACTION_DEADLINE.get()
            if action_deadline is not None and action_deadline <= current["deadline"]:
                raise AgentActionTimeout("section revision action deadline exceeded")
            raise AgentBudgetExceeded("research execution deadline exceeded")


def submit_with_context(executor, fn, *args):
    def run():
        check_execution()
        return fn(*args)

    return executor.submit(copy_context().run, run)


def delivery_mode_of(state) -> str:
    # WHY: 新默认值不追溯放宽旧任务；旧策略只能通过显式修订变更。
    return str(
        state.get("delivery_mode")
        or (state.get("effective_config") or {}).get("values", {}).get("review_delivery_mode")
        or "strict"
    )


def finalization_reserve(state):
    from app.core.config import get_settings

    settings = get_settings()
    # WHY: 收尾额度是总账本内尚未动用的额度，与在途预留分开，不增加总预算。
    material_bytes = len(
        json.dumps(
            {k: state.get(k) for k in ("paper_cards", "claim_plans", "review")},
            ensure_ascii=False,
            default=str,
        ).encode()
    )
    return {
        "requests": settings.agent_finalization_reserve_requests,
        "tokens": max(
            settings.agent_finalization_reserve_tokens,
            material_bytes * 2 + int(state.get("target_length") or 600) * 4,
        ),
        "seconds": settings.agent_finalization_reserve_seconds,
        "main_rounds": settings.agent_finalization_reserve_main_rounds,
    }


def update_finalization(state, *, requests=0, tokens=0):
    current = active_budget()
    if not current or delivery_mode_of(state) != "draft_first":
        return False
    ledger = current["ledger"]
    if state.get("intent") == "search_papers" and not state.get("core_deliverables"):
        # WHY: 纯检索由代码格式化论文列表，无写作/Check收尾阶段；总预算、截止时间和取消仍按原规则检查。
        state.pop("finalization_phase", None)
        state.pop("finalization_reason", None)
        ledger.pop("finalization_reserve", None)
        return False
    reserve = finalization_reserve(state)
    ledger["finalization_reserve"] = reserve
    request_limit = int(ledger.get("model_request_limit") or 0)
    used_requests = int(ledger.get("llm_requests") or 0) + int(
        ledger.get("retrieval_model_requests") or 0
    )
    used_tokens = (
        int(ledger.get("llm_tokens") or 0)
        + int(ledger.get("retrieval_model_tokens") or 0)
        + int(ledger.get("tokens_reserved") or 0)
    )
    reasons = []
    if request_limit and request_limit - used_requests - requests <= reserve["requests"]:
        reasons.append("requests")
    if int(ledger["token_limit"]) - used_tokens - tokens <= reserve["tokens"]:
        reasons.append("tokens")
    if current["deadline"] - time.monotonic() <= reserve["seconds"]:
        reasons.append("deadline")
    if int(ledger.get("main_round_limit") or 96) - int(ledger.get("decision_rounds") or 0) <= reserve["main_rounds"]:
        reasons.append("main_rounds")
    if reasons:
        state["finalization_phase"] = "finalizing"
        state["finalization_reason"] = ",".join(reasons)
    return state.get("finalization_phase") == "finalizing"


def _guard_finalization(current, *, requests=0, tokens=0):
    stage = _RESEARCH_STAGE.get()
    if stage in {
        "search_and_rank",
        "targeted_search",
        "fetch_metadata",
        "extract_paper_cards",
        "validate_routes",
        "cluster_papers",
        "revise_scope",
    }:
        if update_finalization(current["state"], requests=requests, tokens=tokens):
            raise AgentFinalizationRequired(
                "budget_low: research stopped before consuming finalization reserve"
            )


def _check_model_request_budget(current):
    """调用者持有_LOCK；计数包含LLM预留尝试及每次检索模型HTTP尝试。"""
    ledger = current["ledger"]
    limit = int(ledger.get("model_request_limit") or 0)
    used = int(ledger.get("llm_requests") or 0) + int(
        ledger.get("retrieval_model_requests") or 0
    )
    if limit > 0 and used >= limit:
        current["exhausted"] = "total model request budget exhausted"
        raise AgentBudgetExceeded(current["exhausted"])


def record_retrieval_request(kind: str):
    """远程 embedding/rerank 每次 HTTP 尝试均计入同一执行账本。"""
    check_execution()
    current = _ACTIVE.get()
    if current is None:
        return
    from app.core.config import get_settings

    with _LOCK:
        ledger = current["ledger"]
        _check_model_request_budget(current)
        _guard_finalization(current, requests=1)
        used = int(ledger.get("retrieval_model_requests") or 0)
        if used >= int(
            ledger.get(
                "retrieval_model_request_limit",
                get_settings().retrieval_model_request_limit,
            )
        ):
            current["state"]["finalization_phase"] = "finalizing"
            current["state"]["finalization_reason"] = "retrieval_model_request_limit"
            raise AgentFinalizationRequired(
                "retrieval model request budget exhausted; finalization allowance retained"
            )
        ledger["retrieval_model_requests"] = used + 1
        ledger[f"retrieval_{kind}_requests"] = (
            int(ledger.get(f"retrieval_{kind}_requests") or 0) + 1
        )
        runtime = active_runtime()
        if runtime:
            _runtime_persist_budget(runtime, ledger)


def record_retrieval_usage(usage):
    current = _ACTIVE.get()
    if current is None:
        return
    with _LOCK:
        ledger = current["ledger"]
        value = usage.get("total_tokens") if isinstance(usage, dict) else None
        if isinstance(value, (int, float)) and value >= 0:
            ledger["retrieval_model_tokens"] = int(
                ledger.get("retrieval_model_tokens") or 0
            ) + int(value)
        else:
            ledger["retrieval_usage_unknown_count"] = (
                int(ledger.get("retrieval_usage_unknown_count") or 0) + 1
            )
        runtime = active_runtime()
        if runtime:
            _runtime_persist_budget(runtime, ledger)
    check_execution()
