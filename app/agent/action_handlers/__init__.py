"""研究动作处理器的共享依赖与注册工厂。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

from app.agent.state import ResearchAgentState
from app.core.config import Settings

if TYPE_CHECKING:
    from app.services.llm_service import LLMService


@dataclass(frozen=True)
class ActionHandlerContext:
    llm: LLMService
    settings: Settings
    should_cancel: Callable[[], bool] | None
    progress_callback: Callable[[str, int, int], None] | None
    local_verification: dict[str, Any] | None
    local_source: str | None


def build_action_handlers(
    ctx: ActionHandlerContext,
) -> dict[str, Callable[[ResearchAgentState, dict[str, Any]], None]]:
    """将本轮共享依赖绑定到专业动作上。"""
    from app.agent.action_handlers.analysis import (
        handle_cluster_papers,
        handle_diagnose_evidence_gaps,
        handle_extract_paper_cards,
        handle_revise_scope,
        handle_validate_routes,
    )
    from app.agent.action_handlers.retrieval import (
        handle_fetch_metadata,
        handle_search_and_rank,
        handle_targeted_search,
    )
    from app.agent.action_handlers.synthesis import handle_plan_claims
    from app.agent.action_handlers.verification import handle_validate_result
    from app.agent.action_handlers.writing import handle_generate_deliverables

    write = partial(handle_generate_deliverables, ctx)
    return {
        "search_and_rank": partial(handle_search_and_rank, ctx),
        "targeted_search": partial(handle_targeted_search, ctx),
        "fetch_metadata": partial(handle_fetch_metadata, ctx),
        "extract_paper_cards": partial(handle_extract_paper_cards, ctx),
        "validate_routes": partial(handle_validate_routes, ctx),
        "cluster_papers": partial(handle_cluster_papers, ctx),
        "plan_claims": partial(handle_plan_claims, ctx),
        "diagnose_evidence_gaps": partial(handle_diagnose_evidence_gaps, ctx),
        "revise_scope": partial(handle_revise_scope, ctx),
        "generate_deliverables": write,
        "rewrite_sections": write,
        "validate_result": partial(handle_validate_result, ctx),
    }
