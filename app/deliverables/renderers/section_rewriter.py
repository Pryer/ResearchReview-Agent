"""交付物章节并发中文改写、局部英文残留修复与检查点复用调度。

从 ``app/deliverables/renderers/base_renderer.py`` 提取出来。本模块只依赖
``section_text``、``app.core``、``app.runtime_kernel`` 与 ``app.schemas``；
候选记录、引用归一化、缓存存取和章节校验由调用方注入，保持低耦合与可单测性。
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from app.core.citation_syntax import normalize_citation_syntax
from app.core.config import get_settings
from app.deliverables.renderers.section_text import (
    _allocation_by_section,
    _citation_ids,
    _claim_constraints_for_title,
    _clean_section_response,
    _conservative_evidence_section,
    _deduplicate_boilerplate_clauses,
    _english_residue_repair_prompt,
    _english_sentences,
    _is_safe_partial_section,
    _merge_failed_or_missing_sections,
    _only_english_residue,
    _requires_cross_route_synthesis,
    _section_candidate_score,
    _section_rewrite_prompt,
    _split_planned_sections,
    _strip_agent_process_clauses,
    _survey_papers,
    _validate_rewritten_section,
)
from app.runtime_kernel import is_control_exception, submit_with_context
from app.schemas.deliverable_schema import WritingPlan

logger = logging.getLogger(__name__)


def _attempt_english_residue_repair(
    *,
    plan: WritingPlan,
    section,
    best_candidate: str,
    best_score: float,
    last_errors: list[str],
    attempts_made: int,
    required_ids: list[str],
    section_cards: list[dict[str, Any]],
    trusted_numbers: dict[str, str],
    llm,
    audit_events: list[dict[str, Any]],
    cache_key: Any,
    cached_section_fn: Callable[..., Any] | None,
    normalize_citations_fn: Callable[..., tuple[str, list[dict[str, Any]]]],
    validate_fn: Callable[..., list[str]],
) -> tuple[str | None, dict[str, Any] | None, str, float, list[str], int]:
    """当最佳候选仅含英文整句残留时，执行一次定向局部翻译修复。"""
    english_residue = _english_sentences(best_candidate)
    if not (best_candidate and english_residue):
        return None, None, best_candidate, best_score, last_errors, attempts_made

    try:
        localized_prompt = _english_residue_repair_prompt(
            text=best_candidate,
            title=section.title,
            heading_level=section.heading_level or 2,
            required_ids=required_ids,
            english_sentences=english_residue,
        )
        localized_prompt += "\n【本次可信引用标签表】\n" + json.dumps(
            trusted_numbers, ensure_ascii=False
        )
        localized_response = llm.complete(
            localized_prompt,
            temperature=0.0,
            retry_empty=True,
            operation=(
                f"repair_english_fragments:{plan.deliverable_type.value}:{section.id}"
            ),
        )
        localized_audit = {
            "stage": f"section:{section.id}:english_repair",
            "raw": localized_response,
            "normalized": localized_response,
            "errors": ["section_validation_incomplete"],
        }
        audit_events.append(localized_audit)
        attempts_made += 1
        localized_response, localized_protocol = normalize_citations_fn(
            localized_response, section_cards, trusted_numbers=trusted_numbers
        )
        localized = _strip_agent_process_clauses(
            normalize_citation_syntax(
                _clean_section_response(
                    localized_response,
                    section.title,
                    section.heading_level or 2,
                ),
                required_ids,
            )
        )
        localized_errors = validate_fn(
            localized,
            section.title,
            required_ids,
            section.heading_level or 2,
        )
        localized_errors.extend(i["reason"] for i in localized_protocol)
        localized_audit.update(normalized=localized, errors=list(localized_errors))
        if not localized_errors:
            if cache_key and cached_section_fn is not None:
                cached_section_fn(cache_key, text=localized)
            return (
                localized,
                {
                    "section_id": section.id,
                    "status": "success_after_english_repair",
                    "attempts": attempts_made,
                    "required_citations": len(required_ids),
                    "english_fragments_repaired": len(english_residue),
                    "blueprint_applied": True,
                },
                best_candidate,
                best_score,
                last_errors,
                attempts_made,
            )
        localized_score = _section_candidate_score(
            localized,
            section.title,
            required_ids,
            section.heading_level or 2,
        )
        if localized_score > best_score:
            best_candidate = localized
            best_score = localized_score
            last_errors = localized_errors
    except Exception as exc:
        if is_control_exception(exc):
            raise
        last_errors = [*last_errors, f"英文残留局部修复失败：{exc}"]
    return None, None, best_candidate, best_score, last_errors, attempts_made


def _rewrite_single_section(
    section,
    *,
    plan: WritingPlan,
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    sections: dict[str, str],
    survey_papers: list[dict[str, Any]],
    claim_plans: list[dict[str, Any]],
    llm,
    audit_events: list[dict[str, Any]],
    validate_fn: Callable[..., list[str]],
    substantive_fn: Callable[[str], bool],
    normalize_citations_fn: Callable[..., tuple[str, list[dict[str, Any]]]],
    cache_ops: tuple[Callable[..., Any], Callable[..., Any], Callable[..., bool]]
    | None,
) -> tuple[str, str, dict[str, Any]]:
    """对单个计划章节执行检查点复用、多轮模型改写、英文残留修复与安全降级。"""
    reusable = state.get("_reusable_section_texts") or {}
    if section.id in reusable:
        retained = str(reusable[section.id])
        return (
            section.id,
            retained,
            {
                "section_id": section.id,
                "status": "reused_checkpoint",
                "attempts": 0,
                "required_citations": len(_citation_ids(retained)),
            },
        )
    original = sections[section.id]
    required_ids = list(
        dict.fromkeys(
            [
                *_citation_ids(original),
                *_allocation_by_section(plan, state, cards).get(section.id, []),
            ]
        )
    )
    section_ids = set(section.supporting_paper_ids) | set(required_ids)
    section_cards = [c for c in cards if c.get("paper_id") in section_ids]
    if not required_ids and state.get("claim_plans"):
        required_ids = [c["paper_id"] for c in section_cards if c.get("claims")]
    trusted_numbers = {str(i): c["paper_id"] for i, c in enumerate(section_cards, 1)}
    force_targets = {
        str(value) for value in state.get("target_section_ids") or [] if value
    }
    force_rewrite = bool(state.get("force_section_rewrite")) and (
        not force_targets or section.id in force_targets
    )
    if (
        not force_rewrite
        and not required_ids
        and not _english_sentences(original)
        and not re.search(r"论文明确报告|从其他纳入证据看", original)
        and substantive_fn(original)
    ):
        return (
            section.id,
            original,
            {
                "section_id": section.id,
                "status": "already_valid",
                "attempts": 0,
                "required_citations": len(required_ids),
            },
        )

    prompt = _section_rewrite_prompt(
        deliverable_type=plan.deliverable_type,
        section_id=section.id,
        title=section.title,
        heading_level=section.heading_level or 2,
        purpose=section.purpose,
        target_word_count=section.target_word_count,
        topic=str(state.get("canonical_topic") or state.get("topic") or ""),
        research_focus=" ".join(
            filter(
                None,
                [
                    str((state.get("selected_scope") or {}).get("description") or ""),
                    "必须覆盖："
                    + "；".join(
                        str(item)
                        for item in (
                            state.get("research_semantic_frame") or {}
                        ).get("required_focuses")
                        or []
                    ),
                    "证据角色："
                    + "；".join(
                        str(item.get("label") or "")
                        for item in (
                            state.get("research_semantic_frame") or {}
                        ).get("evidence_requirements")
                        or []
                        if str(item.get("label") or "").strip()
                    ),
                ],
            )
        ),
        original=original,
        required_ids=required_ids,
        survey_papers=survey_papers,
        comparison_dimensions=section.comparison_dimensions,
        claim_constraints=_claim_constraints_for_title(claim_plans, section.title),
        require_cross_route_synthesis=_requires_cross_route_synthesis(plan, section.id),
    )
    prompt += "\n【本节授权声明及使用边界】\n" + json.dumps(
        section_cards, ensure_ascii=False
    )
    prompt += "\n【本次可信引用标签表】\n" + json.dumps(
        trusted_numbers, ensure_ascii=False
    )

    cache_key = None
    cached_section_fn = None
    if cache_ops is not None:
        descriptor_fn, cached_section_fn, enabled_fn = cache_ops
        cache_key = (
            descriptor_fn(plan, section, state, llm, prompt)
            if enabled_fn(section.id, state)
            else None
        )
        if cache_key:
            restored = cached_section_fn(cache_key)
            if restored and not validate_fn(
                restored, section.title, required_ids, section.heading_level or 2
            ):
                return (
                    section.id,
                    restored,
                    {
                        "section_id": section.id,
                        "status": "recovered_calculation",
                        "attempts": 0,
                        "required_citations": len(required_ids),
                    },
                )

    last_errors: list[str] = []
    previous_candidate = ""
    best_candidate = ""
    best_score = float("-inf")
    attempts_made = 0
    for attempt in range(get_settings().writer_section_attempts):
        retry_context = ""
        if last_errors:
            retry_context = (
                "\n\n【上一次输出及机器检查结果】\n"
                + previous_candidate
                + "\n\n检查错误："
                + "；".join(last_errors)
                + "\n请在上一次中文输出基础上定向修复，不要从头自由发挥。"
                + "重点补齐明确列出的缺失引用、删除多余引用和英文整句。"
            )
        try:
            response = llm.complete(
                prompt + retry_context,
                temperature=0.05,
                # 统一使用 LLM_MAX_TOKENS，避免章节级小预算导致正文截断。
                retry_empty=True,
                operation=(
                    f"write_section:{plan.deliverable_type.value}:"
                    f"{section.id}:attempt_{attempt + 1}"
                ),
            )
            attempts_made = attempt + 1
        except Exception as exc:
            # WHY: 包括裸账本冲突在内的执行停止不能进入章节重试或旧文回退。
            if is_control_exception(exc):
                raise
            last_errors = [f"模型调用失败：{exc}"]
            continue
        audit = {
            "stage": f"section:{section.id}:attempt_{attempt + 1}",
            "raw": response,
            "normalized": response,
            "errors": ["section_validation_incomplete"],
        }
        audit_events.append(audit)
        response, protocol_issues = normalize_citations_fn(
            response, section_cards, trusted_numbers=trusted_numbers
        )
        candidate = _strip_agent_process_clauses(
            normalize_citation_syntax(
                _clean_section_response(
                    response, section.title, section.heading_level or 2
                ),
                required_ids,
            )
        )
        last_errors = validate_fn(
            candidate, section.title, required_ids, section.heading_level or 2
        )
        last_errors.extend(i["reason"] for i in protocol_issues)
        audit.update(normalized=candidate, errors=list(last_errors))
        score = _section_candidate_score(
            candidate, section.title, required_ids, section.heading_level or 2
        )
        if score > best_score:
            best_candidate = candidate
            best_score = score
        previous_candidate = candidate
        if not last_errors:
            if cache_key and cached_section_fn is not None:
                cached_section_fn(cache_key, text=candidate)
            return (
                section.id,
                candidate,
                {
                    "section_id": section.id,
                    "status": "success",
                    "attempts": attempt + 1,
                    "required_citations": len(required_ids),
                    "blueprint_applied": True,
                },
            )

    # 整章只因少量英文残留失败时，给模型一个更小、更明确的局部修复任务。
    # 旧逻辑会直接丢弃数千字且引用完整的正文，造成有效引用瞬间归零。
    (
        repaired_text,
        repaired_diag,
        best_candidate,
        best_score,
        last_errors,
        attempts_made,
    ) = _attempt_english_residue_repair(
        plan=plan,
        section=section,
        best_candidate=best_candidate,
        best_score=best_score,
        last_errors=last_errors,
        attempts_made=attempts_made,
        required_ids=required_ids,
        section_cards=section_cards,
        trusted_numbers=trusted_numbers,
        llm=llm,
        audit_events=audit_events,
        cache_key=cache_key,
        cached_section_fn=cached_section_fn,
        normalize_citations_fn=normalize_citations_fn,
        validate_fn=validate_fn,
    )
    if repaired_text is not None and repaired_diag is not None:
        return section.id, repaired_text, repaired_diag

    if _is_safe_partial_section(
        best_candidate, section.title, required_ids, section.heading_level or 2
    ):
        returned = best_candidate
        status = "partial_missing_citations"
    elif _only_english_residue(last_errors) and _is_safe_partial_section(
        best_candidate,
        section.title,
        required_ids,
        section.heading_level or 2,
        allow_english=True,
    ):
        # 局部修复仍未通过时保留引用完整、结构安全的最佳正文，让最终
        # 质量门禁准确报告英文残留；不能再用无引用占位句覆盖整章。
        returned = best_candidate
        status = "partial_english_residue"
    else:
        # 无法形成可靠正文时返回空值，稍后由路线合并器处理；禁止把
        # “证据边界/引用可核验性”等代理运行语言伪装成学术正文。
        returned = ""
        status = "evidence_limited"
    diagnostic = {
        "section_id": section.id,
        "status": status,
        "attempts": attempts_made,
        "required_citations": len(required_ids),
        "blueprint_applied": True,
        "errors": last_errors,
    }
    logger.warning(
        "Section writer did not fully pass: %s",
        json.dumps(diagnostic, ensure_ascii=False),
    )
    return section.id, returned, diagnostic


def write_sections_in_chinese(
    draft: str,
    plan: WritingPlan,
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    llm,
    *,
    validate_fn: Callable[..., list[str]] | None = None,
    substantive_fn: Callable[[str], bool],
    normalize_citations_fn: Callable[..., tuple[str, list[dict[str, Any]]]],
    record_candidate_fn: Callable[..., Any],
    cache_ops: tuple[Callable[..., Any], Callable[..., Any], Callable[..., bool]]
    | None = None,
) -> str:
    """逐节把证据草稿改写为中文综合文本，并保持引用集合不变。"""
    sections = _split_planned_sections(draft, plan)
    if len(sections) != len(plan.sections):
        return draft

    effective_validate = validate_fn or _validate_rewritten_section
    max_workers = min(get_settings().writer_section_max_workers, max(1, len(sections)))
    completed: dict[str, str] = {}
    diagnostics: list[dict[str, Any]] = []
    audit_events: list[dict[str, Any]] = []
    survey_papers = _survey_papers(cards)
    claim_plans = state.get("claim_plans") or []

    def rewrite(section) -> tuple[str, str, dict[str, Any]]:
        return _rewrite_single_section(
            section,
            plan=plan,
            state=state,
            cards=cards,
            sections=sections,
            survey_papers=survey_papers,
            claim_plans=claim_plans,
            llm=llm,
            audit_events=audit_events,
            validate_fn=effective_validate,
            substantive_fn=substantive_fn,
            normalize_citations_fn=normalize_citations_fn,
            cache_ops=cache_ops,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            # WHY: 章节改写在工作线程内调用模型；不复制上下文则预算账本、取消和
            # 截止时间全部失效，最重的 LLM 路径会静默绕过共享账本。
            submit_with_context(executor, rewrite, section): section.id
            for section in plan.sections
        }
        for future in as_completed(futures):
            section_id = futures[future]
            try:
                result_id, text, diagnostic = future.result()
            except Exception as exc:
                if is_control_exception(exc):
                    raise
                result_id = section_id
                text = sections[section_id]
                diagnostic = {
                    "section_id": section_id,
                    "status": "fallback",
                    "errors": [str(exc)],
                }
            completed[result_id] = text
            diagnostics.append(diagnostic)

    _merge_failed_or_missing_sections(
        plan=plan,
        state=state,
        cards=cards,
        sections=sections,
        completed=completed,
        diagnostics=diagnostics,
        rewrite=rewrite,
    )

    # 章节级不删空：所有救援与迁移后仍为空的计划章节补保守证据段。
    # 计划章节（尤其是承载章节头的第一节，如研究现状的 status_overview）
    # 一旦被静默丢弃，整章会从最终正文中消失，而 best-effort 又会带病
    # 出厂——宁可以列表式保守段落保住结构，把质量问题留给门禁如实报告。
    for section in plan.sections:
        if not completed.get(section.id, "").strip():
            completed[section.id] = _conservative_evidence_section(section, cards)
            diagnostics.append(
                {
                    "section_id": section.id,
                    "status": "conservative_evidence_fill",
                }
            )

    # WHY: 章节线程只收集响应，SQLite/Artifact写入回到所属线程，避免共享Session并发写。
    for audit in audit_events:
        record_candidate_fn(
            state,
            plan,
            audit["stage"],
            audit["raw"],
            audit["normalized"],
            {"valid": not audit["errors"], "errors": audit["errors"]},
        )
    state.setdefault("writer_section_diagnostics", []).append(
        {
            "deliverable_type": plan.deliverable_type.value,
            "sections": sorted(diagnostics, key=lambda item: item["section_id"]),
        }
    )
    ordered_sections = [
        (section.id, completed.get(section.id, ""))
        for section in plan.sections
        if completed.get(section.id, "").strip()
    ]
    return "\n\n".join(
        text for _sid, text in _deduplicate_boilerplate_clauses(ordered_sections)
    )
