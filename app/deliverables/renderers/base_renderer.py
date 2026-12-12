"""交付物渲染器基类（BaseRenderer）及章节改写/文本工具兼容导出。

纯文本/引用/校验辅助已拆分至 ``section_text.py``，并发章节中文改写与缓存调度
已拆分至 ``section_rewriter.py``；本模块承载 ``BaseRenderer`` 并再导出全部既有
模块级符号，保持子类与测试导入路径兼容。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable

from app.core.citation_syntax import normalize_citation_syntax as normalize_citation_syntax
from app.core.text_quality import AGENT_PROCESS_LANGUAGE_RE as AGENT_PROCESS_LANGUAGE_RE
from app.core.text_quality import EDITORIAL_LEAKAGE_RE as EDITORIAL_LEAKAGE_RE
from app.core.text_quality import detect_english_sentences as detect_english_sentences
from app.core.text_quality import detect_incomplete_fragments as detect_incomplete_fragments
from app.core.text_quality import detect_token_only_fragments as detect_token_only_fragments
from app.core.text_quality import strip_evidence_meta_language as strip_evidence_meta_language
from app.deliverables.few_shot_blueprints import get_plan_blueprints
from app.deliverables.few_shot_blueprints import get_section_blueprint as get_section_blueprint
from app.deliverables.registry import get_deliverable_spec
from app.deliverables.renderers.section_text import (
    _AGENT_PROCESS_LANGUAGE_RE as _AGENT_PROCESS_LANGUAGE_RE,
)
from app.deliverables.renderers.section_text import (
    _BOILERPLATE_CLAUSE_PATTERNS as _BOILERPLATE_CLAUSE_PATTERNS,
)
from app.deliverables.renderers.section_text import _EDITORIAL_LEAKAGE_RE as _EDITORIAL_LEAKAGE_RE
from app.deliverables.renderers.section_text import _allocated_paper_ids as _allocated_paper_ids
from app.deliverables.renderers.section_text import (
    _allocated_paper_ids_for_section,
    _citation_target_met,
    _claim_plan_claims_by_paper,
    _cross_route_summary,
    _deduplicate_fallback_claims,
    _neutralize_evidence_self_reference,
    _record_writer_diagnostic,
    _route_titles,
    _section_heading,
    _split_fallback_sections,
    _status_overview_lead,
    _strip_evidence_meta_language,
    _style_guidance,
    _survey_papers,
)
from app.deliverables.renderers.section_text import _allocation_by_section as _allocation_by_section
from app.deliverables.renderers.section_text import _citation_ids as _citation_ids
from app.deliverables.renderers.section_text import (
    _citation_recovery_paragraph as _citation_recovery_paragraph,
)
from app.deliverables.renderers.section_text import (
    _claim_constraints_for_title as _claim_constraints_for_title,
)
from app.deliverables.renderers.section_text import _clean_route_title as _clean_route_title
from app.deliverables.renderers.section_text import (
    _clean_section_response as _clean_section_response,
)
from app.deliverables.renderers.section_text import (
    _conservative_evidence_section as _conservative_evidence_section,
)
from app.deliverables.renderers.section_text import (
    _deduplicate_boilerplate_clauses as _deduplicate_boilerplate_clauses,
)
from app.deliverables.renderers.section_text import (
    _english_residue_repair_prompt as _english_residue_repair_prompt,
)
from app.deliverables.renderers.section_text import _english_sentences as _english_sentences
from app.deliverables.renderers.section_text import (
    _ensure_citation_coverage as _ensure_citation_coverage,
)
from app.deliverables.renderers.section_text import (
    _evidence_limited_section as _evidence_limited_section,
)
from app.deliverables.renderers.section_text import _first_sentence as _first_sentence
from app.deliverables.renderers.section_text import _has_body_text as _has_body_text
from app.deliverables.renderers.section_text import _heading as _heading
from app.deliverables.renderers.section_text import (
    _incomplete_section_fragments as _incomplete_section_fragments,
)
from app.deliverables.renderers.section_text import (
    _is_safe_partial_section as _is_safe_partial_section,
)
from app.deliverables.renderers.section_text import (
    _merge_failed_or_missing_sections as _merge_failed_or_missing_sections,
)
from app.deliverables.renderers.section_text import (
    _normalize_evidence_citations as _normalize_evidence_citations,
)
from app.deliverables.renderers.section_text import (
    _normalize_fallback_claim as _normalize_fallback_claim,
)
from app.deliverables.renderers.section_text import _only_english_residue as _only_english_residue
from app.deliverables.renderers.section_text import (
    _render_claim_constraints as _render_claim_constraints,
)
from app.deliverables.renderers.section_text import (
    _requires_cross_route_synthesis as _requires_cross_route_synthesis,
)
from app.deliverables.renderers.section_text import _safe_claim_for_body as _safe_claim_for_body
from app.deliverables.renderers.section_text import _safe_title_for_body as _safe_title_for_body
from app.deliverables.renderers.section_text import (
    _section_authorized_paper_ids as _section_authorized_paper_ids,
)
from app.deliverables.renderers.section_text import (
    _section_candidate_score as _section_candidate_score,
)
from app.deliverables.renderers.section_text import _section_merge_score as _section_merge_score
from app.deliverables.renderers.section_text import (
    _section_rewrite_prompt as _section_rewrite_prompt,
)
from app.deliverables.renderers.section_text import (
    _split_planned_sections as _split_planned_sections,
)
from app.deliverables.renderers.section_text import (
    _strip_agent_process_clauses as _strip_agent_process_clauses,
)
from app.deliverables.renderers.section_text import (
    _strip_stray_numeric_citations as _strip_stray_numeric_citations,
)
from app.deliverables.renderers.section_text import _synthesis_aspects as _synthesis_aspects
from app.deliverables.renderers.section_text import (
    _tidy_after_clause_removal as _tidy_after_clause_removal,
)
from app.deliverables.renderers.section_text import (
    _validate_rewritten_section as _validate_rewritten_section,
)
from app.runtime_kernel import is_control_exception
from app.runtime_kernel import submit_with_context as submit_with_context
from app.schemas.deliverable_schema import CoreDeliverableType, WritingPlan

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RendererDependencies:
    write_sections: Callable
    normalize_writer_citations: Callable
    record_candidate: Callable
    substantive: Callable
    validate_deliverable: Callable


class BaseRenderer:
    """交付物渲染器基类。"""

    def __init__(self, deliverable_type: CoreDeliverableType):
        self.deliverable_type = deliverable_type

    def render_fallback(
        self,
        plan: WritingPlan,
        state: dict[str, Any],
        cards: list[dict[str, Any]],
    ) -> str:
        """证据约束的降级写作器。用自然段落综合论文证据，不堆砌机械引用句式。"""
        claims_by_paper = {card["paper_id"]: card.get("claims") or [] for card in cards}
        claim_plan_claims_by_paper = _claim_plan_claims_by_paper(state)
        synthesis_by_name = {
            str(item.get("theme_name")): item for item in state.get("theme_synthesis") or []
        }
        topic = str(state.get("canonical_topic") or state.get("topic") or "本研究主题")
        parts: list[str] = []
        seen_gap_statements: set[str] = set()
        theme_paper_ids = {
            str(paper_id)
            for item in plan.sections
            if item.id.startswith("theme_")
            for paper_id in item.supporting_paper_ids
        }

        for section_idx, section in enumerate(plan.sections):
            parts.append(_section_heading(section))

            # ── 固定章节 ──────────────────────────────────────────────────────────
            if section.id == "scope_definition":
                parts.append(
                    f"本节以“{topic}”作为规范研究主题；相邻概念仅在论文明确讨论其与该主题的关系时纳入，"
                    "不替换本次研究边界。"
                )
                continue
            if section.id == "search_scope":
                report = state.get("search_report") or {}
                sources = "、".join(report.get("sources") or []) or "已配置论文数据源"
                parts.append(
                    f"本次初稿检索范围为 {report.get('start_year') or '未限定'}—"
                    f"{report.get('end_year') or '未限定'} 年，"
                    f"使用{sources}进行召回，经去重与相关性筛选后形成 "
                    f"{report.get('writing_pool_count', 0)} 篇写作候选。"
                    "该过程不包含双人独立筛选、PRISMA流程或偏倚风险评价，"
                    "因此本文定位为叙述性综述初稿。"
                )
                continue
            if section.id == "evidence_statement":
                limitations = (state.get("evidence_quality_report") or {}).get("limitations") or []
                parts.append(
                    " ".join(limitations)
                    or "当前证据质量以系统实际获得的摘要和全文为准，未获得内容不作补全。"
                )
                continue
            if section.id == "status_overview":
                overview_claims = []
                for p_id in section.supporting_paper_ids:
                    # 主题节会承担这些论文的事实陈述；概述不再复述同一句证据。
                    if str(p_id) in theme_paper_ids:
                        continue
                    for c in claims_by_paper.get(p_id, []):
                        if c.get("field") in {"research_problem", "method", "results"} and c.get("claim"):
                            claim = _neutralize_evidence_self_reference(c["claim"])
                            overview_claims.append(f"{claim}[{p_id}]")
                            break
                lead = _status_overview_lead(topic, _route_titles(plan))
                if overview_claims:
                    body = "；".join(overview_claims) + "。"
                    parts.append(lead + f"代表性证据分别涉及：{body}")
                else:
                    parts.append(lead + "现有材料可从相关证据所覆盖的对象、问题与分析方式加以梳理。")
                continue

            # ── 主题综合章节（research_status / related_work 的分主题节） ─────────
            # 保守重写必须使用当前 Claim Plan 已授权的句子；主题综合缓存或
            # 通用字段可能来自上一轮，直接复用会造成“引用存在但 CCC 无授权”。
            if state.get("conservative_regeneration") and claim_plan_claims_by_paper:
                authorized_points: list[tuple[str, str]] = []
                section_paper_ids = list(dict.fromkeys([
                    *section.supporting_paper_ids,
                    *_allocated_paper_ids_for_section(state, section.id),
                ]))
                for pid in section_paper_ids:
                    claim_texts = claim_plan_claims_by_paper.get(str(pid)) or []
                    if claim_texts:
                        authorized_points.append((claim_texts[0], str(pid)))
                if authorized_points:
                    parts.append(
                        "围绕该研究路线，已有证据分别报告："
                        + "；".join(f"{text}[{pid}]" for text, pid in authorized_points)
                        + "。"
                    )
                    continue

            synthesis = synthesis_by_name.get(section.title)
            if synthesis:
                para_parts: list[str] = []
                seen_theme_pids: set[str] = set()

                # 研究问题：综合多篇
                problems = (synthesis.get("reported_problems") or []) + (synthesis.get("common_problems") or [])
                prob_sents = []
                for item in problems:
                    claim = _neutralize_evidence_self_reference(
                        item.get("claim_text") or item.get("claim") or item.get("statement") or item.get("reported_problem") or ""
                    ).strip()
                    pid = str(item.get("paper_id") or "")
                    if claim and pid and pid in section.supporting_paper_ids:
                        prob_sents.append(f"{claim}[{pid}]")
                        seen_theme_pids.add(pid)
                if prob_sents:
                    lead = "在研究问题方面，" + prob_sents[0] + "。"
                    extra = "此外，" + "；".join(prob_sents[1:]) + "。" if len(prob_sents) > 1 else ""
                    para_parts.append(lead + extra)

                # 方法路线：综合多篇
                methods = (synthesis.get("reported_methods") or []) + (synthesis.get("common_methods") or [])
                meth_sents = []
                for item in methods:
                    claim = _neutralize_evidence_self_reference(
                        item.get("claim_text") or item.get("claim") or item.get("statement") or item.get("method_name") or ""
                    ).strip()
                    pid = str(item.get("paper_id") or "")
                    if claim and pid and pid in section.supporting_paper_ids and pid not in seen_theme_pids:
                        meth_sents.append(f"{claim}[{pid}]")
                        seen_theme_pids.add(pid)
                if meth_sents:
                    lead = "在方法路线方面，" + meth_sents[0] + "。"
                    extra = "同时，" + "；".join(meth_sents[1:]) + "。" if len(meth_sents) > 1 else ""
                    para_parts.append(lead + extra)

                # 实验结果
                findings = synthesis.get("reported_findings") or []
                find_sents = [
                    f"{_neutralize_evidence_self_reference(item.get('claim', '')).strip()}[{item.get('paper_id', '')}]"
                    for item in findings
                    if item.get("claim") and item.get("paper_id") and item.get("paper_id") in section.supporting_paper_ids and item.get("paper_id") not in seen_theme_pids
                ]
                if find_sents:
                    para_parts.append("在实验结果方面，" + "；".join(find_sents) + "。")
                    for item in findings:
                        seen_theme_pids.add(item.get("paper_id"))

                # 覆盖本节剩余论文
                remaining_pids = [pid for pid in section.supporting_paper_ids if pid not in seen_theme_pids]
                if remaining_pids:
                    rem_sents = []
                    for pid in remaining_pids:
                        for c in claims_by_paper.get(pid, []):
                            ctext = _neutralize_evidence_self_reference(
                                c.get("claim") or c.get("statement") or ""
                            ).strip()
                            if ctext:
                                rem_sents.append(f"{ctext}[{pid}]")
                                seen_theme_pids.add(pid)
                                break
                    if rem_sents:
                        para_parts.append("在应用探索与相关实践方面，" + "；".join(rem_sents) + "。")

                # 研究空白（避免不同章节输出完全相同的文字）
                gaps = synthesis.get("synthesized_gaps") or []
                gap_labels = {
                    "author_reported": "作者指出",
                    "cross_paper_inference": "综合来看",
                    "evidence_access_limitation": "受限于证据获取",
                }
                gap_sents = []
                for item in gaps:
                    if isinstance(item, dict) and item.get("statement"):
                        stmt = str(item.get("statement") or "").strip()
                        if stmt not in seen_gap_statements:
                            seen_gap_statements.add(stmt)
                            gap_sents.append(f"{gap_labels.get(str(item.get('gap_type', '')), '综合来看')}，{stmt}")
                if gap_sents:
                    para_parts.append("在研究局限与空白方面，" + "；".join(gap_sents) + "。")

                # 如果是 research_status 的最后一个主题章节，追加跨路线综合
                is_last_theme = (section_idx == len(plan.sections) - 1) or (
                    section_idx < len(plan.sections) - 1 and not plan.sections[section_idx + 1].id.startswith("theme_")
                )
                if plan.deliverable_type == CoreDeliverableType.RESEARCH_STATUS and is_last_theme:
                    para_parts.append(
                        _cross_route_summary(
                            topic,
                            _route_titles(plan),
                            list(state.get("theme_synthesis") or []),
                        )
                    )

                parts.append(
                    "\n\n".join(para_parts)
                    if para_parts
                    else "当前可访问证据不足以对该研究路线作细粒度分析。"
                )
                continue

            # ── 通用章节：从 paper_cards 整合证据，生成连贯段落 ──────────────────
            preferred_fields = {
                "problem_context": {"research_problem"},
                "importance": {"research_problem", "contributions"},
                "existing_approaches": {"method", "results"},
                "research_need": {"research_problem", "method"},
                "comparison": {"method", "results", "metrics"},
                "research_gaps": {"research_problem", "limitations"},
            }.get(section.id) or {"research_problem", "method", "results"}

            field_claims: dict[str, list[tuple[str, str]]] = {}
            for paper_id in section.supporting_paper_ids:
                for claim in claims_by_paper.get(paper_id, []):
                    field = str(claim.get("field") or "")
                    claim_text = _neutralize_evidence_self_reference(
                        claim.get("claim") or ""
                    ).strip()
                    if field in preferred_fields and claim_text and claim.get("explicitly_reported"):
                        field_claims.setdefault(field, []).append((paper_id, claim_text))

            if not field_claims:
                for paper_id in section.supporting_paper_ids:
                    for claim in claims_by_paper.get(paper_id, []):
                        claim_text = _neutralize_evidence_self_reference(
                            claim.get("claim") or ""
                        ).strip()
                        if claim_text and claim.get("explicitly_reported"):
                            field_claims.setdefault("general", []).append((paper_id, claim_text))

            included_pids = {pid for items in field_claims.values() for pid, _ in items}
            for paper_id in section.supporting_paper_ids:
                if paper_id not in included_pids:
                    for claim in claims_by_paper.get(paper_id, []):
                        claim_text = _neutralize_evidence_self_reference(
                            claim.get("claim") or ""
                        ).strip()
                        if claim_text:
                            field_claims.setdefault("general", []).append((paper_id, claim_text))
                            break

            if field_claims:
                para_sents: list[str] = []
                for fld, items in list(field_claims.items()):
                    sents = [f"{c}[{pid}]" for pid, c in items]
                    para_sents.append("；".join(sents))

                if len(para_sents) == 1:
                    paragraph = para_sents[0] + "。"
                else:
                    paragraph = para_sents[0] + "。此外，" + "。另外，".join(para_sents[1:]) + "。"

                if (
                    plan.deliverable_type == CoreDeliverableType.RESEARCH_BACKGROUND
                    and section.id == "problem_context"
                ):
                    paragraph = f"在{topic}领域，" + paragraph

                parts.append(paragraph)
            else:
                parts.append(f"当前检索证据不足以支撑{section.title}的详细叙述，保留章节框架供后续补充。")

            if plan.deliverable_type == CoreDeliverableType.RELATED_WORK and section.id == "gap_and_positioning":
                profile = state.get("user_paper_profile") or {}
                method = profile.get("proposed_method") or profile.get("research_direction") or "（未提供）"
                prob = profile.get("research_problem") or "（未提供）"
                parts.append(
                    f"综上，现有研究在{prob}方面已取得一定进展，但仍存在上述不足。"
                    f"本研究采用{method}，旨在填补上述研究空白。"
                    "以上定位基于用户提供的信息，不推断未提供的贡献或性能优势。"
                )

        rendered = "\n\n".join(parts)
        section_records = _split_fallback_sections(rendered, plan)
        deduplicated = _deduplicate_fallback_claims(section_records, plan, state)
        return "\n\n".join(text for _section_id, text in deduplicated)

    def render(
        self,
        plan: WritingPlan,
        state: dict[str, Any],
        cards: list[dict[str, Any]],
        safe_synthesis: list[dict[str, Any]],
        llm,
        *,
        dependencies: RendererDependencies,
    ) -> str:
        """执行统一交付物生成策略：尝试模型逐节/整篇生成，未通过时回退到确定性渲染器。"""
        normalize_writer_citations = dependencies.normalize_writer_citations
        record_candidate = dependencies.record_candidate
        validate_deliverable = dependencies.validate_deliverable
        substantive = dependencies.substantive
        spec = get_deliverable_spec(plan.deliverable_type)
        display_names = {
            CoreDeliverableType.RESEARCH_BACKGROUND: "研究背景",
            CoreDeliverableType.RESEARCH_STATUS: "研究现状",
            CoreDeliverableType.RELATED_WORK: "论文相关工作",
            CoreDeliverableType.NARRATIVE_REVIEW: "叙述性综述初稿",
        }
        forbidden_names = [
            name for dtype, name in display_names.items() if dtype != plan.deliverable_type
        ]
        deliverable_boundary = (
            f"只生成 {plan.deliverable_type.value}（{display_names[plan.deliverable_type]}）。"
            f"不得把正文命名或包装为：{'、'.join(forbidden_names)}。"
        )
        minimum_references = int(
            plan.citation_policy.get("minimum_unique_references") or 0
        )
        safe_state = {**state, "theme_synthesis": safe_synthesis}
        plan_blueprints = get_plan_blueprints(plan)
        style_guidance = _style_guidance(plan)

        global_reference_target = max(
            0,
            int(state.get("required_reference_count") or 0),
        )
        if llm is not None and (
            state.get("_reusable_section_texts")
            or minimum_references >= 20
            or global_reference_target >= 20
        ):
            fallback = self.render_fallback(plan, safe_state, cards)
            sectionwise = dependencies.write_sections(
                fallback, plan, state, cards, llm
            )
            sectionwise = _strip_evidence_meta_language(sectionwise)
            sectionwise, citation_issues = normalize_writer_citations(sectionwise, cards)
            state.setdefault('writer_attempt_issues', []).extend(citation_issues)

            sectionwise_validation = validate_deliverable(sectionwise, plan, state)
            state['selected_candidate_id'] = record_candidate(state, plan, 'sectionwise_assembled',
                sectionwise, sectionwise, sectionwise_validation, issues=citation_issues)
            _record_writer_diagnostic(
                state,
                plan,
                strategy="sectionwise_chinese_synthesis",
                validation=sectionwise_validation,
            )
            # 校验结果只作为诊断记录（_record_writer_diagnostic），不在这里
            # 静默丢弃已生成的分节文本；引用缺口与质量问题由下游校验和
            # 最终质量门禁如实报告。此前这里有一个两分支都 return 的死条件。
            return sectionwise

        candidates = []
        trusted_numbers = {str(i): c["paper_id"] for i, c in enumerate(cards, 1)}
        def evaluate(raw, stage):
            record_candidate(state, plan, stage + ":received", raw, raw, {"valid": False, "errors": [], "pending_validation": True})
            normalized, issues = normalize_writer_citations(raw, cards, trusted_numbers=trusted_numbers)
            validation = validate_deliverable(normalized, plan, state)
            if issues:
                validation = {**validation, "valid": False,
                    "errors": [*(validation.get("errors") or []), *[i["reason"] for i in issues]]}
            cid = record_candidate(state, plan, stage, raw, normalized, validation, issues=issues)
            candidates.append((normalized, validation, issues, cid))
            return normalized, validation, issues, cid

        survey_papers = _survey_papers(cards)
        if llm is not None:
            from app.prompt.writing.deliverable import WRITER_PROMPT
            writer_prompt = WRITER_PROMPT.format(
                spec_json=spec.model_dump_json(), deliverable_boundary=deliverable_boundary,
                plan_json=plan.model_dump_json(), claims_json=json.dumps(cards, ensure_ascii=False),
                synthesis_json=json.dumps(safe_synthesis, ensure_ascii=False),
                search_report_json=json.dumps(state.get("search_report") or {}, ensure_ascii=False),
                profile_json=json.dumps(state.get("user_paper_profile") or {}, ensure_ascii=False),
                canonical_topic=str(state.get("canonical_topic") or state.get("topic") or ""),
                evidence_report_json=json.dumps(state.get("evidence_quality_report") or {}, ensure_ascii=False),
                citation_plan_json=json.dumps(state.get("citation_allocation_plan") or {}, ensure_ascii=False),
                style_guidance=style_guidance, blueprint_json=json.dumps(plan_blueprints, ensure_ascii=False),
                survey_papers_json=json.dumps(survey_papers, ensure_ascii=False))
            writer_prompt += "\n【执行协议】内部正文使用[paper_id]，不生成文末书目；引用模块统一转换公开格式。以WritingPlan.target_char_range为本轮字数目标。"
            writer_prompt += "\n【本次输入的可信引用标签表】可逐字复制完整paper_id，或使用[P1]/[1]等表内标签；生成器会按此表还原完整ID，未知标签将拒绝：\n" + json.dumps(trusted_numbers, ensure_ascii=False)
            prior_body = str(state.get('citation_source_text') or state.get('review') or '')
            recovery = state.get('active_quality_recovery') or {}
            if recovery.get('issues'):
                from app.prompt.writing.deliverable import TARGETED_REPAIR_INSTRUCTION
                writer_prompt += TARGETED_REPAIR_INSTRUCTION.format(repair_json=json.dumps({
                    'target_section_ids': state.get('target_section_ids') or recovery.get('target_section_ids') or [],
                    'target_claim_ids': recovery.get('target_claim_ids') or [],
                    'issues': recovery['issues']}, ensure_ascii=False))
            if prior_body:
                writer_prompt += "\n【当前选定基稿，供按问题修改；不能视为事实来源】\n" + prior_body[:16000]
                if len(prior_body) > 16000:
                    writer_prompt += "\n基稿展示已截断；只修改指定节，完整历史按候选引用读取。"
            writer_prompt += "\n【独立核验发现的问题】\n" + json.dumps(
                (state.get('check_report') or {}).get('issues') or state.get('writer_attempt_issues') or [], ensure_ascii=False)
            for stage, operation in (("initial", "write_deliverable"), ("repair", "repair_deliverable")):
                prompt = writer_prompt
                if candidates:
                    last = candidates[-1]
                    prompt += "\n【上次候选具体失败项】\n" + json.dumps(last[1].get("errors") or [], ensure_ascii=False)
                    prompt += "\n【隔离候选，请按失败项修改，返回全部计划正文】\n" + last[0][:16000]
                try:
                    raw = llm.complete(prompt, temperature=0.1 if stage == "initial" else 0.05,
                        operation=f"{operation}:{plan.deliverable_type.value}")
                except Exception as exc:
                    if is_control_exception(exc):
                        raise
                    issue = {"code": "writer_execution_error", "reason": f"{stage}:{type(exc).__name__}"}
                    state.setdefault("writer_attempt_issues", []).append(issue)
                    record_candidate(state, plan, stage, "", "", {"valid": False, "errors": [issue["reason"]]}, issues=[issue])
                    break
                item = evaluate(raw, stage)
                if item[1].get("valid") and _citation_target_met(item[0], plan):
                    state["selected_candidate_id"] = item[3]
                    return item[0]

        # WHY: 确定性模板也必须有诊断；英文授权不能直接转述时，保留实际长稿供Main/Check恢复。
        fallback = self.render_fallback(plan, safe_state, cards)
        evaluate(fallback, "fallback")
        if llm is not None and any(item[0].strip() for item in candidates[:-1]):
            best = min((item for item in candidates[:-1] if item[0].strip()),
                       key=lambda x: (len(x[1].get("errors") or []), len(x[2])))
            try:
                polished = llm.complete(writer_prompt + "\n【最后一次有界修复，保持内部引用协议】\n"
                    + json.dumps(best[1].get("errors") or [], ensure_ascii=False) + "\n" + best[0][:16000],
                    temperature=0.05, operation=f"polish_fallback:{plan.deliverable_type.value}")
                evaluate(polished, "polish")
            except Exception as exc:
                if is_control_exception(exc):
                    raise
                state.setdefault("writer_attempt_issues", []).append({"code": "writer_execution_error",
                    "reason": f"polish:{type(exc).__name__}"})
        viable = [item for item in candidates if substantive(item[0])]
        if not viable:
            state.setdefault("writer_attempt_issues", []).append({"code": "writer_no_substantive_candidate",
                "reason": "模型与fallback均未形成实质正文，失败尝试已保存"})
            return ""
        # WHY: 选择仅决定下轮诊断/修复基稿，任何不合格稿仍须经独立Check且不能发布。
        best = min(viable, key=lambda x: (not x[1].get("valid", False), len(x[1].get("errors") or []), len(x[2])))
        state["selected_candidate_id"] = best[3]
        state["writer_attempt_issues"] = [*state.get("writer_attempt_issues", []), *best[2]]
        return best[0]
