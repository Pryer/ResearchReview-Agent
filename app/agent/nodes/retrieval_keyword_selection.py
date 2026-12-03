"""检索节点派发前的纯关键词选择逻辑。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.agent.state import ResearchAgentState
    from app.core.config import Settings


def resolve_search_year_window(
    state: ResearchAgentState,
    incremental_window: Mapping[str, int | str],
    default_start: int,
    default_end: int,
) -> tuple[int, int]:
    """逐个端点按增量窗口、原范围和默认值回退。"""
    return (
        int(incremental_window.get("start_year") or state.get("start_year") or default_start),
        int(incremental_window.get("end_year") or state.get("end_year") or default_end),
    )


def resolve_raw_keywords_source(
    state: ResearchAgentState,
    pending_recovery: Mapping[str, Any],
) -> Sequence[str | dict[str, Any]]:
    """为本轮选择恢复查询或正常检索词。"""
    if pending_recovery.get("kind") == "prewriting" or (
        pending_recovery.get("kind") == "route" and "candidate_routes" in state
    ):
        # 路线修复使用本轮查询名额补足已诊断的缺口。
        return pending_recovery["decision"]["queries"]
    return state.get("keywords") or [state.get("topic", "")]


def normalize_keywords_and_roles(
    raw_keywords: Sequence[str | dict[str, Any]],
    state: ResearchAgentState,
) -> tuple[list[str], dict[str, str]]:
    """清洗原始检索词并让行内角色跟随清洗后的检索词。"""
    keywords: list[str] = []
    keyword_roles = {
        str(query).strip().casefold(): str(role).strip()
        for query, role in (state.get("query_roles") or {}).items()
        if str(query).strip() and str(role).strip()
    }
    for item in raw_keywords:
        if isinstance(item, dict):
            keyword = str(item.get("keyword") or item.get("query") or "").strip()
            role = str(item.get("role") or item.get("query_role") or "").strip()
            if role and keyword:
                keyword_roles[keyword.casefold()] = role
        else:
            keyword = str(item).strip()
        if keyword and keyword not in keywords:
            keywords.append(keyword)

    from app.core.source_capabilities import sanitize_search_keyword

    # WHY: 在查历史窗口之前规范化，原始指令词不能永远冒充新查询。
    normalized: list[str] = []
    for value in keywords:
        clean = sanitize_search_keyword(value)
        if clean and clean.casefold() not in {query.casefold() for query in normalized}:
            normalized.append(clean)
            if value.casefold() in keyword_roles:
                keyword_roles[clean.casefold()] = keyword_roles[value.casefold()]
    return normalized, keyword_roles


def merge_keyword_roles(
    keyword_roles: Mapping[str, str], state: ResearchAgentState
) -> dict[str, str]:
    """合并精确范围查询和角色标记，保留已声明的主题召回角色。"""
    scope_query_roles: dict[str, str] = {}
    for query in (state.get("scope_search_queries") or []):
        key = str(query).strip().casefold()
        if key:
            scope_query_roles[key] = "scope_precision"
    for query, role in (state.get("scope_query_roles") or {}).items():
        key = str(query).strip().casefold()
        role = str(role).strip()
        if not key or not role:
            continue
        # 主题召回是稳定的宽查询角色；不得被 scope 精确角色降级。
        if role == "topic_recall" or key not in scope_query_roles:
            scope_query_roles[key] = role
    for query, role in keyword_roles.items():
        if role == "topic_recall" or query not in scope_query_roles:
            scope_query_roles[query] = role
    return scope_query_roles


def compute_retrieval_target(state: ResearchAgentState, settings: Settings) -> tuple[int, int]:
    """返回本轮检索目标和受配置上下限约束的每词条数。"""
    retrieval_target = (
        state.get("retrieval_target") or state.get("max_papers") or settings.default_max_papers
    )
    max_results_per_keyword = min(
        settings.max_results_per_keyword,
        max(settings.min_results_per_keyword, retrieval_target),
    )
    return retrieval_target, max_results_per_keyword


def select_unseen_keywords(
    keywords: list[str],
    state: ResearchAgentState,
    search_start_year: int,
    search_end_year: int,
    *,
    incremental: bool,
    searched_windows: set[str],
) -> list[str]:
    """排除旧关键词、相同年份窗口及词序不同的等价窗口。"""
    from app.agent.nodes.retrieval import _normalized_window_key

    searched = {
        str(keyword).lower() for keyword in (state.get("searched_keywords") or [])
    } if not incremental and not searched_windows else set()
    return [
        keyword for keyword in keywords
        if (
            str(keyword).lower() not in searched
            and f"{str(keyword).strip().lower()}|{search_start_year}|{search_end_year}"
            not in searched_windows
            and _normalized_window_key(
                keyword, search_start_year, search_end_year
            ) not in searched_windows
        )
    ]


def rank_and_select_search_keywords(
    unseen_keywords: list[str],
    state: ResearchAgentState,
    settings: Settings,
    core_keys: set[str],
    scope_query_roles: Mapping[str, str],
) -> list[str]:
    """优先安排核心主题词，再按批次或分支选择并截断。"""
    from app.agent.nodes.retrieval import (
        _select_batch_first_keywords,
        _select_branch_diverse_keywords,
    )

    keyword_batches = state.get("keyword_batches") or []
    search_branches = state.get("search_branches") or []
    # 即使批次把扩展词排在前面，也优先考虑尚未检索的核心词。
    core_unseen = [item for item in unseen_keywords if str(item).strip().casefold() in core_keys]
    expanded_unseen = [item for item in unseen_keywords if item not in core_unseen]
    ordered_unseen = sorted(
        [*core_unseen, *expanded_unseen],
        key=lambda query: (
            scope_query_roles.get(str(query).strip().casefold(), "topic_recall") != "topic_recall"
        ),
    )
    if keyword_batches:
        # 批次优先：exact 完整表达先检，broader/variant 外扩后检。
        search_keywords = _select_batch_first_keywords(
            ordered_unseen, keyword_batches, search_branches, limit=settings.max_search_keywords
        )
    else:
        search_keywords = _select_branch_diverse_keywords(
            ordered_unseen, search_branches, limit=settings.max_search_keywords
        )
    # 批次选择后再次稳定提升核心词，避免分支多样性覆盖主题核心。
    selected_core = [item for item in search_keywords if str(item).strip().casefold() in core_keys]
    selected_expanded = [item for item in search_keywords if item not in selected_core]
    return [*selected_core, *selected_expanded][:settings.max_search_keywords]


def sanitize_and_filter_keywords(
    search_keywords: list[str], topic: str | None
) -> tuple[list[str], list[str]]:
    """清洗混杂关键词，保留诊断信息并过滤非主题通用词。"""
    from app.core.source_capabilities import (
        is_generic_search_keyword,
        sanitize_search_keyword,
    )

    sanitized_keywords: list[str] = []
    dropped_malformed_keywords: list[str] = []
    topic_for_generic_check = str(topic or "").strip()
    for keyword in search_keywords:
        cleaned = sanitize_search_keyword(keyword)
        if not cleaned:
            dropped_malformed_keywords.append(str(keyword))
            continue
        if cleaned != keyword:
            dropped_malformed_keywords.append(f"{keyword} -> {cleaned}")
        if is_generic_search_keyword(cleaned) and cleaned != topic_for_generic_check:
            dropped_malformed_keywords.append(f"{cleaned} (通用词，无区分力)")
            continue
        if cleaned not in sanitized_keywords:
            sanitized_keywords.append(cleaned)
    return sanitized_keywords, dropped_malformed_keywords


def order_and_drop_redundant_keywords(
    search_keywords: list[str], scope_query_roles: Mapping[str, str], topic_anchor: str
) -> tuple[list[str], list[str]]:
    """按查询角色稳定排序，再依原有规则去掉同批近重复词。"""
    from app.agent.nodes.retrieval import _drop_redundant_keywords

    # WHY: 主题召回词先参与去重，避免范围精确词成为唯一锚点。
    ordered_keywords = sorted(
        search_keywords,
        key=lambda query: (
            scope_query_roles.get(str(query).strip().casefold(), "topic_recall") != "topic_recall"
        ),
    )
    return _drop_redundant_keywords(ordered_keywords, topic_anchor)


def promote_topic_anchor(
    search_keywords: list[str], unseen_keywords: list[str], topic_anchor: str
) -> tuple[list[str], str | None]:
    """在锚点尚未入选时，让候选池里的第一个锚点取得末位名额。"""
    from app.core.source_capabilities import sanitize_search_keyword

    if not topic_anchor or any(topic_anchor in str(query) for query in search_keywords):
        return search_keywords, None
    anchor_in_pool = next((query for query in unseen_keywords if topic_anchor in str(query)), None)
    if anchor_in_pool is None:
        return search_keywords, None

    anchor_keyword = sanitize_search_keyword(str(anchor_in_pool)) or str(anchor_in_pool)
    if not search_keywords:
        return [anchor_keyword], f"(空批) -> {anchor_keyword}"
    displaced = search_keywords[-1]
    return [*search_keywords[:-1], anchor_keyword], f"{displaced} -> {anchor_keyword}"


def finalize_search_keywords(
    search_keywords: list[str],
    search_start_year: int,
    search_end_year: int,
    searched_windows: set[str],
) -> list[str]:
    """规范化最终派发词，避免锚点替换重新发送已完成的窗口。"""
    from app.agent.nodes.retrieval import _normalized_window_key
    from app.core.source_capabilities import sanitize_search_keyword

    # WHY: 锚点替换后必须再次去重；替换不能重新发送已完成的窗口。
    final_keywords: list[str] = []
    for query in search_keywords:
        query = sanitize_search_keyword(query)
        if not query or query.casefold() in {item.casefold() for item in final_keywords}:
            continue
        if _normalized_window_key(query, search_start_year, search_end_year) in searched_windows:
            continue
        final_keywords.append(query)
    return final_keywords
