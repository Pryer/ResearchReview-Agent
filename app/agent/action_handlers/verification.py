"""结果验证与独立 Check 报告动作。"""

from __future__ import annotations

from typing import Any

from app.agent.action_handlers import ActionHandlerContext
from app.agent.state import ResearchAgentState


def handle_validate_result(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph
    from app.agent.context_builder import _stable_hash

    from app.agent.checking import check_input_fingerprint, build_check_report
    fingerprint = check_input_fingerprint(current)
    verify_kwargs = None
    if ctx.local_verification and ctx.local_source == _stable_hash({key: current.get(key) for key in (
        "paper_details", "paper_cards", "claim_plans", "validated_routes",
    )}):
        verify_kwargs = ctx.local_verification
    from app.agent.execution_budget import is_control_exception
    # WHY: 检查失败不能复用上一轮的通过报告；局部复验的prior已由显式参数提供。
    current.pop("claim_verification", None)
    current.pop("generation_quality", None)
    try:
        graph._verify_generated_draft(current, **({"verify_claims_kwargs": verify_kwargs} if verify_kwargs else {}),
                                read_only=True, llm=graph._role_llm(ctx.llm, "check"))
        build_check_report(current, fingerprint)
    except Exception as exc:
        if is_control_exception(exc):
            raise
        build_check_report(current, fingerprint, failure=type(exc).__name__ + ": " + str(exc)[:240])
