"""真实请求边界和公开停止原因回归，外部服务完全替身。"""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from app.agent.execution_budget import AgentBudgetExceeded, budget_scope, budgeted_create
from app.agent.graph import _build_output


def client_with_usage(usage):
    create = Mock(return_value=NS(usage=usage))
    return NS(chat=NS(completions=NS(create=create))), create


@pytest.mark.parametrize('reasoning', [None, 15])
def test_reasoning_details_persist_without_double_counting_or_inventing_unknown(monkeypatch, reasoning):
    runtime = Mock()
    runtime.reserve_attempt.return_value = 'attempt'
    monkeypatch.setattr('app.services.durable_execution_service.active_runtime', lambda: runtime)
    usage = NS(total_tokens=120, prompt_tokens=100, completion_tokens=20,
               completion_tokens_details=NS(reasoning_tokens=reasoning))
    client, _ = client_with_usage(usage)
    state = {}
    with budget_scope(state):
        budgeted_create(client, messages=[], max_tokens=200)
    persisted = runtime.settle_attempt.call_args.args[1]
    assert persisted['total_tokens'] == 120
    assert state['agent_execution_budget']['llm_tokens'] == 120
    if reasoning is None:
        assert 'reasoning_tokens' not in persisted
    else:
        assert persisted['reasoning_tokens'] == reasoning


@pytest.mark.parametrize("cached_tokens", [None, 0, 256])
def test_openai_cache_breakdown_persists_without_changing_token_settlement(monkeypatch, cached_tokens):
    runtime = Mock()
    runtime.reserve_attempt.return_value = "attempt"
    monkeypatch.setattr("app.services.durable_execution_service.active_runtime", lambda: runtime)
    usage = NS(prompt_tokens=1024, completion_tokens=100,
               prompt_tokens_details=NS(cached_tokens=cached_tokens))
    client, _ = client_with_usage(usage)
    state = {}
    with budget_scope(state):
        budgeted_create(client, messages=[], max_tokens=200)

    persisted = runtime.settle_attempt.call_args.args[1]
    assert persisted["total_tokens"] == state["agent_execution_budget"]["llm_tokens"] == 1124
    assert persisted.get("prompt_cache_hit_tokens") == cached_tokens
    expected_miss = 1024 - cached_tokens if cached_tokens is not None else None
    assert persisted.get("prompt_cache_miss_tokens") == expected_miss


def test_old_failed_result_has_safe_balance_reason_for_frontend():
    from app.agent.public_errors import public_result_failure_reason
    reason = public_result_failure_reason({'errors': [{
        'code': 'LLMInvocationError', 'message': '402 Insufficient Balance request_id: SECRET',
    }]})
    assert '余额不足' in reason
    assert 'SECRET' not in reason


@pytest.mark.parametrize("cache_ratio", [0, 0.8, 1])
def test_full_output_and_cached_input_cannot_evade_total_token_limit(cache_ratio):
    state = {"agent_execution_budget": {"token_limit": 800, "cache_hit_ratio": cache_ratio}}
    client, create = client_with_usage(None)
    with budget_scope(state), pytest.raises(AgentBudgetExceeded):
        budgeted_create(client, messages=[{"role": "user", "content": "hello"}], max_tokens=1000)
    create.assert_not_called()
    assert state["agent_execution_budget"].get("llm_tokens", 0) == 0


def test_unexpected_actual_overrun_settles_before_rejecting_response():
    state = {"agent_execution_budget": {"token_limit": 800}}
    client, create = client_with_usage(NS(total_tokens=1050, prompt_tokens=1040, completion_tokens=10))
    reported = Mock()
    with budget_scope(state):
        with pytest.raises(AgentBudgetExceeded, match="actual token usage"):
            budgeted_create(client, messages=[], max_tokens=10, on_response=reported)
        with pytest.raises(AgentBudgetExceeded):
            budgeted_create(client, messages=[], max_tokens=10)
    assert create.call_count == reported.call_count == 1
    assert state["agent_execution_budget"]["llm_tokens"] == 1050
    assert state["agent_execution_budget"]["tokens_reserved"] == 0


def test_cache_telemetry_does_not_change_missing_usage_estimate():
    costs = []
    for ratio in (0, 1):
        state = {"agent_execution_budget": {"token_limit": 10000, "cache_hit_ratio": ratio}}
        client, _ = client_with_usage(None)
        with budget_scope(state):
            budgeted_create(client, messages=[{"role": "user", "content": "中文证据"}], max_tokens=1000)
        ledger = state["agent_execution_budget"]
        assert ledger["usage_estimated"]
        assert ledger["estimated_tokens"] >= 1000
        costs.append(ledger["estimated_tokens"])
    assert costs[0] == costs[1]


@pytest.mark.parametrize("error,expected", [
    ("search: private diagnostic", "查看服务端诊断"),
    ({"code": "LLMInvocationError", "message": "SECRET https://private.example/path"}, "模型服务调用失败"),
    ({"code": "unknown", "message": "SECRET C:\\private\\prompt.txt"}, "内部错误"),
    ({"code": "main_agent_blocked", "message": "缺少用户提供的论文方法说明"}, "缺少用户提供的论文方法说明"),
    ({"code": "main_agent_blocked", "message": "缺少 SECRET https://private.example"}, "必要输入不足"),
    ({"code": "AgentBudgetExceeded", "message": "research execution deadline exceeded"}, "执行已超过时限"),
    ({"code": "AgentBudgetExceeded", "message": "retrieval budget exhausted"}, "检索次数预算"),
    ({"code": "AgentBudgetExceeded", "message": "token reservation exceeds remaining budget"}, "剩余 token 预算不足"),
])
def test_public_stop_reason_is_safe_and_specific(error, expected):
    output = _build_output({"agent_orchestration_mode": "autonomous", "result_status": "blocked",
                            "generation_blocked": True, "errors": [error]})
    assert expected in output["answer"]
    assert "SECRET" not in output["answer"]
    assert "private" not in output["answer"]
    assert output["body"] == ""


def test_latest_stop_reason_takes_precedence_over_recovered_error():
    output = _build_output({"agent_orchestration_mode": "autonomous", "result_status": "blocked",
        "errors": ["search: recovered", {"code": "agent_no_progress", "message": "no progress"}]})
    assert "实质研究进展" in output["answer"]
    assert "search" not in output["answer"]


def test_reservation_rejection_logs_safe_diagnostic_and_sends_no_request(caplog):
    """T08：余额非零但不足预留时 provider 调用为 0，预留未占用且诊断不泄漏 prompt。"""
    import logging

    state = {"agent_execution_budget": {"token_limit": 1000}}
    client, create = client_with_usage(None)
    secret_prompt = "SECRET_PROMPT_CONTENT 机密提示词"
    with caplog.at_level(logging.WARNING):
        with budget_scope(state):
            with pytest.raises(AgentBudgetExceeded, match="reservation exceeds remaining"):
                budgeted_create(
                    client,
                    operation="verify_claim_entailment",
                    messages=[{"role": "user", "content": secret_prompt}],
                    max_tokens=5000,
                )
    create.assert_not_called()
    ledger = state["agent_execution_budget"]
    assert ledger.get("tokens_reserved", 0) == 0
    assert ledger.get("llm_tokens", 0) == 0
    # 拒绝前未调用 provider 的请求不计为已发送。
    assert ledger.get("llm_requests", 0) == 0
    diagnostic = "\n".join(record.getMessage() for record in caplog.records)
    assert "BUDGET_RESERVATION_REJECTED" in diagnostic
    assert "stage=reservation" in diagnostic
    assert "verify_claim_entailment" in diagnostic
    assert secret_prompt not in diagnostic
    assert "SECRET_PROMPT_CONTENT" not in diagnostic


@pytest.mark.parametrize(
    ("exc_factory", "expected"),
    [
        (lambda: __import__("app.runtime_kernel", fromlist=["AgentCancelledError"]).AgentCancelledError("c"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["AgentBudgetExceeded"]).AgentBudgetExceeded("b"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["AgentFinalizationRequired"]).AgentFinalizationRequired("f"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["AgentActionTimeout"]).AgentActionTimeout("t"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["AgentExecutionCancelled"]).AgentExecutionCancelled("ec"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["AgentExecutionStale"]).AgentExecutionStale("s"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["RuntimeConflict"]).RuntimeConflict("rc"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["ToolAuthorizationError"]).ToolAuthorizationError("ta"), True),
        (lambda: __import__("app.runtime_kernel", fromlist=["ContextBudgetExceeded"]).ContextBudgetExceeded("cb"), True),
        (lambda: __import__("app.core.exceptions", fromlist=["LLMProviderUnavailableError"]).LLMProviderUnavailableError("u"), True),
        (lambda: ValueError("ordinary"), False),
        (lambda: RuntimeError("ordinary"), False),
        (lambda: KeyError("ordinary"), False),
        (lambda: __import__("app.core.exceptions", fromlist=["LLMInvocationError"]).LLMInvocationError("inv"), False),
        (lambda: __import__("app.core.exceptions", fromlist=["PaperSearchError"]).PaperSearchError("search"), False),
    ],
)
def test_is_control_exception_classifies_all_stop_signals(exc_factory, expected):
    from app.agent.execution_budget import is_control_exception as legacy_check
    from app.runtime_kernel import is_control_exception

    exc = exc_factory()
    assert is_control_exception(exc) is expected
    assert legacy_check(exc) is expected


def test_runtime_kernel_reexports_preserve_class_and_contextvar_identity():
    from app import runtime_kernel
    from app.agent import execution, execution_budget, react_context
    from app.database import runtime_repository
    from app.runtime_kernel import context as kernel_context
    from app.runtime_kernel import tool_boundary
    from app.services import durable_execution_service, tool_execution

    assert execution.AgentCancelledError is runtime_kernel.AgentCancelledError
    assert execution_budget.AgentBudgetExceeded is runtime_kernel.AgentBudgetExceeded
    assert execution_budget.AgentExecutionCancelled is runtime_kernel.AgentExecutionCancelled
    assert execution_budget.AgentExecutionStale is runtime_kernel.AgentExecutionStale
    assert execution_budget.AgentFinalizationRequired is runtime_kernel.AgentFinalizationRequired
    assert execution_budget.AgentActionTimeout is runtime_kernel.AgentActionTimeout
    assert react_context.ContextBudgetExceeded is runtime_kernel.ContextBudgetExceeded
    assert runtime_repository.RuntimeConflict is runtime_kernel.RuntimeConflict
    assert tool_execution.ToolAuthorizationError is runtime_kernel.ToolAuthorizationError
    assert tool_execution.ToolContext is runtime_kernel.ToolContext
    assert tool_execution.research_tool is runtime_kernel.research_tool
    assert execution_budget._ACTIVE is kernel_context._ACTIVE
    assert durable_execution_service._RUNTIME is kernel_context._RUNTIME
    assert durable_execution_service._TASK is kernel_context._TASK
    assert tool_execution._CONTEXT is tool_boundary._CONTEXT
    assert tool_execution._CALL is tool_boundary._CALL
