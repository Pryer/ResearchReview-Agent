"""主张规划与证据门禁动作。"""

from __future__ import annotations

from typing import Any

from app.agent.action_handlers import ActionHandlerContext
from app.agent.state import ResearchAgentState


def handle_plan_claims(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph

    from app.agent.recovery.prewriting_recovery import charge_prewriting_recovery, settle_prewriting_analysis

    pending = current.get("pending_evidence_recovery") or {}
    if pending.get("kind") == "prewriting" and pending.get("no_new_materials"):
        settle_prewriting_analysis(current)
        return
    refill = (current.get("prewriting_recovery") or {}).get("phase") == "refill"
    if refill:
        charge_prewriting_recovery(current)
        graph.claim_evidence_gate_node(current, llm=graph._role_llm(ctx.llm, "analysis"), refill_only=True)
    else:
        graph.claim_plan_node(current, llm=graph._role_llm(ctx.llm, "analysis"))
        graph._run_claim_evidence_gate(current)
    from app.agent.delivery import supplement_draft_plans
    supplement_draft_plans(current)
    if current.get("paper_details") and ctx.settings.enable_global_evidence_gate:
        graph.global_evidence_gate_node(current)
    if (current.get("pending_evidence_recovery") or {}).get("kind") == "quality":
        from app.agent.recovery.delegation_recovery import settle_after_analysis
        settle_after_analysis(current)
    settle_prewriting_analysis(current)
