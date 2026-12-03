"""交付物生成节点（generate_deliverables_node）。"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from app.agent.decorators import node, optional, provides, requires
from app.agent.nodes.base import (
    _compact_debug_value,
    _latest_step,
    _needs_current_time_tool,
    _paper_debug_item,
    _paper_identity_key,
    _preview_text,
    _select_branch_diverse_keywords,
    _select_search_keywords,
    _summarize_papers,
    append_step,
)
from app.core.config import get_review_threshold_policy, get_settings
from app.core.logger import get_logger
from app.schemas.paper_schema import SourceDiagnostic

if TYPE_CHECKING:
    from app.agent.state import ResearchAgentState

logger = get_logger(__name__)

from app.agent.nodes.synthesis.citation_allocation import (
    _citation_allocation_budget,
    _global_deliverable_citation_quotas,
    _claim_authorized_paper_ids,
    _plan_citation_allocation,
    _is_two_part_background_status_request,
    _backfill_global_citation_union,
)



def _with_display_number(plan, ordinal: int, *, enabled: bool):
    """在装配层给可见一级部分编号，规划器只保留语义标题。"""
    if not enabled or not plan.sections:
        return plan
    numerals = "一二三四五六七八九十"
    rendered = plan.model_copy(deep=True)
    prefix = numerals[ordinal - 1] if 0 < ordinal <= len(numerals) else str(ordinal)
    rendered.sections[0].title = f"{prefix}、{rendered.sections[0].title}"
    return rendered


@node(name="generate_deliverables", category="generation", description="通过 Spec → Synthesis → WritingPlan → SectionWriter 生成四类交付物")
@requires("paper_details", "paper_cards", "core_deliverables", "topic")
@provides(
    "writing_plans", "deliverable_readiness", "generation_readiness",
    "search_report", "evidence_quality_report", "theme_synthesis",
    "deliverable_validation", "deliverable_downgrades",
    "generation_blocked", "review", "body",
)
@optional(
    "clusters", "dynamic_taxonomy", "theme_synthesis", "canonical_topic",
    "our_work", "background", "existing_limitations", "verified_results",
    "language", "citation_style"
)
def generate_deliverables_node(
    state: "ResearchAgentState",
    llm=None,
    should_cancel=None,
) -> "ResearchAgentState":
    """通过 Spec → Synthesis → WritingPlan → SectionWriter 生成四类交付物。"""
    t0 = time.time()
    try:
        from app.agent.deliverable_router import (
            check_deliverable_readiness,
            check_generation_readiness,
            permits_reference_coverage_writing,
            resolve_core_deliverables,
        )
        from app.agent.writing_plan import build_writing_plan
        from app.schemas.deliverable_schema import CoreDeliverableType
        from app.tools.synthesize_themes import build_search_report, synthesize_themes
        from app.tools.validate_deliverable import validate_deliverable
        from app.tools.verify_claims import build_evidence_quality_report
        from app.tools.write_deliverable import promote_section_checkpoints, write_deliverable

        requested = state.get("core_deliverables") or [
            item.value for item in resolve_core_deliverables(
                str(state.get("intent") or ""),
                state.get("requested_sections") or [],
            )
        ]
        state["core_deliverables"] = requested
        state["search_report"] = build_search_report(state)
        state["evidence_quality_report"] = build_evidence_quality_report(
            state.get("paper_cards") or []
        )
        state["theme_synthesis"] = synthesize_themes(
            state.get("paper_cards") or [],
            state.get("dynamic_taxonomy") or {},
        )

        global_readiness = check_generation_readiness(state)
        if (
            not global_readiness.ready
            and state.get("best_effort_generation")
            and int(global_readiness.usable_reference_count or 0) > 0
        ):
            state["forced_generation_issues"] = list(global_readiness.blocking_issues)
            global_readiness = global_readiness.model_copy(update={"ready": True})
        from app.agent.delivery import draft_first, draft_materials
        if draft_first(state) and draft_materials(state) and any(p.get("claims") for p in state.get("claim_plans") or []):
            state["forced_generation_issues"] = list(global_readiness.blocking_issues)
            global_readiness = global_readiness.model_copy(update={"ready": True})
        coverage_writing_allowed = permits_reference_coverage_writing(
            state, global_readiness,
        )
        state["generation_readiness"] = global_readiness.model_dump(mode="json")
        state["generation_readiness"]["partial_writing_allowed"] = coverage_writing_allowed
        if coverage_writing_allowed:
            previous_gate = state.get("quality_gate") or {}
            previous_codes = {
                str(issue.get("code") or "")
                for issue in previous_gate.get("blocking_issues") or []
                if isinstance(issue, dict)
            }
            if previous_gate.get("phase") == "pre_generation" and previous_codes <= {
                "minimum_references_not_met", "minimum_planned_references_not_met",
            }:
                # WHY: 已授权的 85% 写作可从旧篇数阻断续跑；上轮门禁只属于
                # 未写作的旧版本，不能阻止新正文完成后的真实验证。
                state.pop("quality_gate", None)
        if not global_readiness.ready and not coverage_writing_allowed:
            issue_lines = "\n".join(
                f"- {item.get('message')}" for item in global_readiness.blocking_issues
            )
            option_lines = "\n".join(
                f"- {item}" for item in global_readiness.recovery_options
            )
            state["generation_blocked"] = True
            state["quality_gate"] = {
                "passed": False,
                "draft_available": False,
                "draft_released": False,
                "draft_disposition": "none",
                "partial_success": False,
                "phase": "pre_generation",
                "blocking_issues": global_readiness.blocking_issues,
                "recovery_options": global_readiness.recovery_options,
            }
            state["writing_plans"] = []
            state["deliverable_validation"] = []
            state["deliverable_readiness"] = []
            state["review"] = (
                "## 正文生成已阻止\n\n"
                "当前检索与证据状态未满足用户要求，因此系统没有生成研究背景、研究现状或其他正式正文。\n\n"
                f"### 阻断原因\n\n{issue_lines}\n\n"
                f"### 可选处理方式\n\n{option_lines or '- 补充满足约束的证据后重新执行'}"
            )
            append_step(
                state,
                "generation_readiness",
                "blocked",
                tool_name="check_generation_readiness",
                input_data={
                    "deliverables": requested,
                    "required_reference_count": state.get("required_reference_count"),
                    "paper_cards": len(state.get("paper_cards") or []),
                },
                output_data=state["generation_readiness"],
                duration_ms=int((time.time() - t0) * 1000),
            )
            return state

        state["writing_version"] = int(state.get("writing_version") or 0) + 1

        outputs: list[str] = []
        plans: list[dict[str, Any]] = []
        allocation_plans: list[dict[str, Any]] = []
        validations: list[dict[str, Any]] = []
        readiness_results: list[dict[str, Any]] = []
        downgrades: list[dict[str, Any]] = []
        generated_types: set[CoreDeliverableType] = set()
        display_names = {
            CoreDeliverableType.RESEARCH_BACKGROUND: "研究背景",
            CoreDeliverableType.RESEARCH_STATUS: "研究现状",
            CoreDeliverableType.RELATED_WORK: "相关工作",
            CoreDeliverableType.NARRATIVE_REVIEW: "叙述性综述初稿",
        }
        global_reference_target = min(
            int(state.get("required_reference_count") or 0),
            int(global_readiness.usable_reference_count or 0),
        )
        # 引用分配预算独立于验收下限：“不少于 N 篇”的 N 只是校验下限，
        # 分配层允许在预算内多选证据，让写手引用超过最低量的论文，
        # 而不是把下限当目标值精确执行（每次都恰好 N 篇）。
        citation_allocation_budget = _citation_allocation_budget(
            required=int(state.get("required_reference_count") or 0),
            usable=int(global_readiness.usable_reference_count or 0),
            generation_limit=int(state.get("generation_limit") or 0),
        )

        # 先完成全部交付物的 readiness / downgrade 解析，再分配全局引用量。
        # 旧逻辑先按原请求把 40 篇拆成 10+30，之后若研究现状降级并被
        # 去重跳过，30 篇配额会直接消失。预解析后，配额只在最终真正会
        # 生成的有效类型之间分配。
        resolved_deliverables: list[dict[str, Any]] = []
        for raw_type in requested:
            requested_dtype = CoreDeliverableType(raw_type)
            dtype = requested_dtype
            readiness = check_deliverable_readiness(dtype, state, phase="post_evidence")
            downgrade_reasons: list[str] = []
            visited_types = {dtype}
            while not readiness.ready and readiness.downgrade_suggestion:
                downgrade_reasons.extend([
                    *readiness.missing_inputs,
                    *readiness.insufficient_evidence,
                ])
                next_dtype = readiness.downgrade_suggestion
                if next_dtype in visited_types:
                    break
                dtype = next_dtype
                visited_types.add(dtype)
                readiness = check_deliverable_readiness(
                    dtype, state, phase="post_evidence"
                )

            unique_reasons = list(dict.fromkeys(downgrade_reasons))
            readiness_data = readiness.model_dump(mode="json")
            readiness_data["requested_type"] = requested_dtype.value
            readiness_data["effective_type"] = dtype.value
            readiness_data["downgrade_applied"] = (
                dtype != requested_dtype and readiness.ready
            )
            readiness_data["downgrade_reasons"] = unique_reasons
            readiness_results.append(readiness_data)
            if dtype != requested_dtype and readiness.ready:
                downgrades.append({
                    "requested_type": requested_dtype.value,
                    "effective_type": dtype.value,
                    "reasons": unique_reasons,
                })
            resolved_deliverables.append({
                "requested": requested_dtype,
                "effective": dtype,
                "readiness": readiness,
                "downgrade_reasons": unique_reasons,
            })

        effective_type_values: list[str] = []
        for item in resolved_deliverables:
            dtype = item["effective"]
            if (
                item["readiness"].ready
                and dtype.value not in effective_type_values
            ):
                effective_type_values.append(dtype.value)
        # 引用预算按用户请求的交付物分配，而不是按降级后的唯一类型重算。
        # 否则“研究现状未生成”会把整份40篇配额全部压到研究背景，破坏文体。
        citation_quotas = _global_deliverable_citation_quotas(
            [item["requested"].value for item in resolved_deliverables],
            global_reference_target,
        )
        # 分配预算沿用同一权重函数拆分到各交付物；只有预算高于验收下限
        # 时才计算，避免与下限配额完全一致造成误导性的两套数字。
        budget_quotas = (
            _global_deliverable_citation_quotas(
                [item["requested"].value for item in resolved_deliverables],
                citation_allocation_budget,
            )
            if citation_allocation_budget > global_reference_target
            else {}
        )
        globally_allocated_ids: set[str] = set()
        # 每轮生成重置路线并入诊断：build_writing_plan 会为每份交付物追加事件。
        state["route_merge_diagnostics"] = []
        visible_ordinal = 0
        # 每份正式交付物都由装配层统一编号；规划器与领域主题不携带编号。
        number_primary_sections = True
        for item in resolved_deliverables:
            # 分钟级写作循环的取消检查点：每份交付物之间响应取消，
            # 不再让用户等全部正文写完。
            if should_cancel and should_cancel():
                from app.agent.graph import AgentCancelledError

                raise AgentCancelledError("任务已在交付物生成间隙取消")
            requested_dtype = item["requested"]
            dtype = item["effective"]
            readiness = item["readiness"]
            downgrade_reasons = item["downgrade_reasons"]
            if not readiness.ready:
                continue
            if dtype in generated_types:
                continue
            plan = build_writing_plan(dtype, state, llm=llm)
            visible_ordinal += 1
            plan = _with_display_number(
                plan,
                visible_ordinal,
                enabled=number_primary_sections,
            )
            quota = citation_quotas.get(requested_dtype.value, 0)
            authorized_claim_ids = _claim_authorized_paper_ids(state)
            if authorized_claim_ids:
                # 交付物级配额不能超过当前 Claim Plan 真正授权的论文数；
                # 否则写作计划会要求引用未获主张授权的卡片，CCC 必然阻断。
                quota = min(quota, len(authorized_claim_ids))
            if quota:
                plan.citation_policy["minimum_unique_references"] = min(
                    quota,
                    len({
                        str(paper_id)
                        for section in plan.sections
                        for paper_id in section.supporting_paper_ids
                        if paper_id
                    }),
                )
            from app.core.config import get_settings
            citation_plan = _plan_citation_allocation(
                state=state,
                llm=(
                    llm
                    if get_settings().enable_llm_citation_planning
                    else None
                ),
                ranked_papers=state.get("ranked_papers") or state.get("paper_cards") or [],
                required_count=int(
                    plan.citation_policy.get("minimum_unique_references") or 0
                ),
                writing_plan=plan,
                excluded_ids=globally_allocated_ids,
                selection_target=(
                    citation_quotas.get(requested_dtype.value) or 0
                    if _is_two_part_background_status_request(state)
                    else budget_quotas.get(requested_dtype.value) or 0
                ),
            )
            # Writer 和确定性 fallback 都消费同一个、已经归一化为 paper_id
            # 的逐章节计划，不能再把 LLM 返回的论文序号当作可选提示。
            state["citation_allocation_plan"] = citation_plan
            globally_allocated_ids.update(
                str(paper_id)
                for section in citation_plan.get("sections") or []
                for paper_id in section.get("paper_ids") or []
                if paper_id
            )
            allocation_plans.append({
                "deliverable_type": dtype.value,
                **citation_plan,
            })
            # 保守重写限制可用证据与主张，不应关闭写作模型；关闭后只能落入
            # 确定性清单模板，容易形成重复句和低密度章节。
            text = write_deliverable(plan, state, llm=llm)
            validation = validate_deliverable(text, plan, state)
            promote_section_checkpoints(state, plan, validation)
            plans.append(plan.model_dump(mode="json"))
            validations.append(validation)
            generated_types.add(dtype)
            outputs.append(text)

        # 跨交付物引用并集兜底：分配层允许为缺失研究路线复用已引论文，
        # 逐节 LLM 改写也可能丢弃个别计划引用，两者都会让两份正文出现
        # 重叠（如 10+30 中重叠 2 篇、全局唯一仅 38/40）。此时把已分配但
        # 未被引用的论文补写进所属交付物，而不是留给门禁直接拦截。
        outputs, validations = _backfill_global_citation_union(
            state,
            llm=llm,
            outputs=outputs,
            validations=validations,
            plans=plans,
            allocation_plans=allocation_plans,
        )

        coverage_stats = dict(state.get("reference_coverage_stats") or {})
        coverage_stats["planned"] = len(globally_allocated_ids)
        state["reference_coverage_stats"] = coverage_stats

        state["deliverable_readiness"] = readiness_results
        state["writing_plans"] = plans
        state["citation_allocation_plans"] = allocation_plans
        state["deliverable_validation"] = validations
        state["deliverable_downgrades"] = downgrades
        state["generation_blocked"] = not bool(plans)
        state["review"] = "\n\n".join(outputs)
        state["body"] = state["review"]
        if requested == [CoreDeliverableType.RELATED_WORK.value]:
            state["related_work"] = state["review"]
        append_step(
            state,
            "generate_deliverables",
            "success",
            tool_name="write_deliverable",
            input_data={
                "deliverables": requested,
                "papers": len(state.get("paper_cards") or []),
                "themes": len(state.get("theme_synthesis") or []),
            },
            output_data={
                "writing_plans": len(plans),
                "route_merge_diagnostics": state.get("route_merge_diagnostics") or [],
                "readiness": readiness_results,
                "validations": validations,
                "writer_diagnostics": state.get("writer_diagnostics") or [],
                "writer_section_diagnostics": (
                    state.get("writer_section_diagnostics") or []
                ),
                "answer_preview": _preview_text(state["review"], 800),
            },
            duration_ms=int((time.time() - t0) * 1000),
        )
    except Exception as exc:
        from app.agent.execution_budget import is_control_exception

        if is_control_exception(exc):
            # WHY: 执行停止必须保留原类型，不能包装成可降级的写作质量失败。
            raise
        logger.error("generate_deliverables_node failed: %s", exc)
        # P1 集成：LLM 生成/写作管线失败可降级（fallback 模板），用
        # LLMGenerationError 统一记录结构化上下文；errors 仍写字符串。
        from app.agent.exceptions import LLMGenerationError

        error = LLMGenerationError(str(exc), step="generate_deliverables", original_error=exc)
        state.setdefault("errors", []).append(f"generate_deliverables: {exc}")
        append_step(state, "generate_deliverables", "failed", error=str(exc), output_data=error.to_dict())
        # Writer 自身已经负责 LLM 失败时的模板降级；能逃逸到这里的异常属于
        # 管线或数据契约错误，必须让后台任务失败，不能伪装成零篇检索结果。
        raise error from exc
    return state
