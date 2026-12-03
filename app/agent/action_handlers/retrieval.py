"""检索、定向补检和元数据获取动作。"""

from __future__ import annotations

from typing import Any

from app.agent.action_handlers import ActionHandlerContext
from app.agent.state import ResearchAgentState


def handle_search_and_rank(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph

    graph._search_rank_with_refinement(
        current,
        llm=graph._role_llm(ctx.llm, "search"),
        should_cancel=ctx.should_cancel,
        progress_callback=ctx.progress_callback,
        total_steps=max(1, int(ctx.settings.agent_main_max_rounds)),
    )


def handle_targeted_search(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph

    from app.agent.recovery.delegation_recovery import search_once
    from app.agent.recovery.evidence_recovery import targeted_search_kind
    from app.agent.recovery.metadata_recovery import search_metadata_round

    if targeted_search_kind(current) == "metadata":
        search_metadata_round(current, search=lambda value: handle_search_and_rank(ctx, value, {}))
        return
    if _arguments.get("queries"):
        current["recovery_decision"]={**(current.get("recovery_decision") or {}),
            "queries":list(_arguments["queries"]),"gap_ids":list(_arguments.get("gap_ids") or []),
            "reason":str(_arguments.get("purpose") or (current.get("recovery_decision") or {}).get("reason") or "定向补证")}
    citation_repair = targeted_search_kind(current) == "citation"
    # WHY: 引用缺口仍复用检索角色的互补查询精化，不能退化为重复上一批关键词。
    search_once(current,
        search=(lambda value, **kwargs: handle_search_and_rank(ctx, value, {})) if citation_repair else graph.search_node,
        rank=(lambda value: None) if citation_repair else (lambda value: graph.rank_node(value, llm=graph._role_llm(ctx.llm, "search"))),
        should_cancel=ctx.should_cancel)


def handle_fetch_metadata(ctx: ActionHandlerContext, current: ResearchAgentState, _arguments: dict[str, Any]) -> None:
    from app.agent import graph

    pending = current.get("pending_evidence_recovery") or {}
    if pending.get("refresh_paper_ids"):
        from app.agent.recovery.prewriting_recovery import charge_prewriting_recovery

        charge_prewriting_recovery(current)
        current["incremental_retrieval"] = True
    graph.fetch_detail_node(current, should_cancel=ctx.should_cancel, **(
        {"llm": graph._role_llm(ctx.llm, "search")} if (current.get("retrieval_profile") or {}).get("mode") == "hybrid" else {}
    ))
    from app.agent.recovery.metadata_recovery import record_metadata_fetch

    record_metadata_fetch(current)
    pending = current.get("pending_evidence_recovery") or {}
    if pending.get("kind") in {"route", "prewriting"}:
        pending["metadata_checked"] = True
    if ctx.settings.enable_pdf_pipeline:
        graph.download_pdf_node(current, should_cancel=ctx.should_cancel)
        if graph.should_parse_pdf(current):
            graph.parse_pdf_node(current, should_cancel=ctx.should_cancel)
