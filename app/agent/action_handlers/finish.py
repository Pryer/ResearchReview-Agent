"""研究任务结束与结果交付判定。"""

from __future__ import annotations

from app.agent.action_handlers import ActionHandlerContext
from app.agent.state import ResearchAgentState


def evaluate_finish_condition(ctx: ActionHandlerContext, current: ResearchAgentState) -> bool:
    from app.agent import graph

    if current.get("intent") == "search_papers":
        from app.agent.focus_coverage import required_focus_coverage
        from app.agent.nodes.base import _paper_identity_key
        from app.utils.search_constraints import exact_search_title, search_count_bounds

        papers = list(current.get("ranked_papers") or [])
        requested_title = exact_search_title(current)
        if requested_title:
            # WHY: 指定题名是交付边界，候选相关度不能把相邻论文变成同名命中。
            def normalize_title(value):
                return " ".join(str(value or "").split()).casefold()
            papers = [paper for paper in papers if normalize_title(paper.get("title")) == normalize_title(requested_title)]
            current["ranked_papers"] = papers
        bounds = search_count_bounds(current)
        if bounds["maximum"] is not None:
            # WHY: 上限针对去重后的最终返回列表，完整候选池仍保留供溯源审查。
            unique = {}
            for paper in papers:
                unique.setdefault(_paper_identity_key(paper), paper)
            papers = list(unique.values())[:bounds["maximum"]]
            current["ranked_papers"] = papers
        actual = len({_paper_identity_key(paper) for paper in papers})
        requested = bounds["minimum"]
        coverage = required_focus_coverage(current.get("research_semantic_frame") or {}, papers)
        issues = []
        if not actual:
            issues.append("未检索到符合当前范围的论文")
        if requested and actual < requested:
            issues.append(f"要求返回至少 {requested} 篇，当前只有 {actual} 篇有效论文")
        missing_focuses = [str(item) for item in coverage.get("missing_focuses") or [] if str(item).strip()]
        if missing_focuses:
            issues.append("以下研究重点尚无匹配论文：" + "、".join(missing_focuses))
        current["search_result_quality"] = {
            "passed": not issues,
            "requested": requested,
            "maximum": bounds["maximum"],
            "exact_title": requested_title,
            "actual": actual,
            "issues": issues,
            "warnings": ["部分检索源失败，结果可能不完整"] if current.get("search_failed") else [],
        }
        # WHY: 检索任务没有正文，写作门禁和旧会话草稿状态不能决定论文列表的发布。
        current.pop("quality_gate", None)
        current["result_status"] = "blocked" if not actual else "partial" if issues else "completed"
        if not actual:
            current.setdefault("errors", []).append({"code": "search_results_empty", "message": ""})
        graph.final_answer_node(current)
        return True
    from app.agent.delivery import (
        draft_first,
        draft_preflight,
        draft_publication_leaks,
        published_delivery,
    )
    if draft_first(current):
        preflight = draft_preflight(current)
        if preflight["ready"]:
            from app.agent.controller import AgentController
            AgentController().publish_draft(current)
        published=published_delivery(current)
        if published:
            # WHY: 新候选失败不能阻止Main结束并交付此前仍有效的版本。
            current["result_status"]="completed" if published["grade"]=="final" else "partial"
            return True
        if draft_publication_leaks(current, preflight=preflight):
            return False
    if not str(current.get("review") or "").strip():
        return False
    if current.get("pending_result_validation"):
        return False
    # 只有当前正文已经过验证时才允许交付；模型不能用 finish 跳过验证。
    if not current.get("quality_gate"):
        return False
    if current.get("autonomous_verified_fingerprint") != graph._draft_fingerprint(current):
        return False
    # WHY: validate_result 已对同一指纹运行最终门禁；再次调用会重复写入
    # 质量诊断，且可能使恢复轮的事件和计数不再幂等。
    from app.agent.checking import check_is_current
    if current.get("check_protocol_version") and not check_is_current(current):
        return False
    if (current.get("check_report") or {}).get("execution_status", "completed") != "completed":
        return False
    status = graph.derive_result_status(current)
    if status == "success":
        current["result_status"] = "completed"
        graph.final_answer_node(current, prevalidated=True)
        return True
    quality = current.get("quality_gate") or {}
    from app.agent.recovery.generation_recovery import draft_has_unsafe_quality
    if status == "partial" and quality.get("draft_released") and not draft_has_unsafe_quality(current):
        current["result_status"] = "partial"
        graph.final_answer_node(current, prevalidated=True)
        return True
    return False
