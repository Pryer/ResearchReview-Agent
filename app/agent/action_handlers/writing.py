"""生成和重写交付物的共享动作。"""

from __future__ import annotations

import copy
from typing import Any

from app.agent.action_handlers import ActionHandlerContext
from app.agent.state import ResearchAgentState


def handle_generate_deliverables(ctx: ActionHandlerContext, current: ResearchAgentState, arguments: dict[str, Any]) -> None:
    from app.agent import graph

    from app.agent.recovery.generation_recovery import input_fingerprint
    if arguments.get("section_ids"):
        from app.agent.recovery.generation_recovery import resolve_rewrite_sections
        arguments = {**arguments, "section_ids": resolve_rewrite_sections(current, arguments["section_ids"])}
    previous = copy.deepcopy(current)
    # WHY: 保留版本比较到独立分析结束；快照只能由服务加载，不进入模型上下文。
    if previous.get("review") and not current.get("pending_generation_previous"):
        current["pending_generation_previous"] = {
            "products": graph._snapshot_generation_products(previous),
            "operation": "rewrite_sections" if arguments.get("section_ids") else "generate_deliverables",
            "input_fingerprint": input_fingerprint(previous),
        }
    current.pop("citation_source_text", None)
    current.pop("citation_rendered_text", None)
    # WHY: 清除上轮就绪/隔离诊断再写；已有草稿仅用于验证后质量比较。
    for key in ("generation_readiness", "deliverable_readiness", "generation_blocked", "generation_quality",
                "writer_section_diagnostics", "writer_diagnostics", "quarantined_draft"):
        current.pop(key, None)
    if arguments.get("section_ids"):
        current["target_section_ids"] = list(arguments["section_ids"])
    current.pop("quality_gate", None)
    current["writer_attempt_issues"] = []
    graph._generate_deliverables_or_block(current, should_cancel=ctx.should_cancel, llm=graph._role_llm(ctx.llm, 'writing'))
    from app.services.writer_support import substantive
    if (current.get('writer_attempt_issues') or current.get('writer_candidates')) and not substantive(current.get('review')) and substantive(previous.get('review')):
        issues = copy.deepcopy(current.get('writer_attempt_issues') or [])
        for key, value in graph._snapshot_generation_products(previous).items():
            current[key] = value
        current['writer_attempt_issues'] = issues
        current['pending_result_validation'] = False
        return
    if current.get("review") and current.get("writing_plans"):
        graph.citation_check_node(current, llm=None)
    from app.services.writer_support import substantive
    # WHY: 旧写作适配器无候选诊断时仍交Check，不能凭缺少新字段绕过既有核验。
    legacy_candidate = (not current.get('writer_candidates') and not current.get('writer_attempt_issues')
                        and bool(current.get('writing_plans')) and bool(str(current.get('review') or '').strip()))
    current['pending_result_validation'] = substantive(current.get('review')) or legacy_candidate
    if not current['pending_result_validation']:
        from app.services.writer_support import writer_issues
        current['quality_gate'] = {'passed': False, 'draft_available': False, 'draft_released': False,
            'phase': 'writing', 'blocking_issues': [{'code': i['code'], 'message': i['reason']}
                for i in writer_issues(current)], 'recovery_options': ['修复输入或重写后重新核验']}
        current['generation_blocked'] = True
    # 候选稿不产生最终验证指纹；Main 必须另行委派 Check 核验。
