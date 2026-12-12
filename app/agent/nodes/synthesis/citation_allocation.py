"""引用配额预算、分配与全局归成。"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Mapping

from app.core.logger import get_logger

if TYPE_CHECKING:
    from app.agent.state import ResearchAgentState

logger = get_logger(__name__)



# ============================================================
# 四交付物统一综合、规划与写作节点
# ============================================================
def _global_deliverable_citation_quotas(
    deliverables: list[str],
    target: int,
) -> dict[str, int]:
    """把整份正文的最低引用量分配到多个交付物，且总和严格等于 target。"""
    ordered = list(dict.fromkeys(str(item) for item in deliverables if item))
    if not ordered or target <= 0:
        return {item: 0 for item in ordered}
    if len(ordered) == 1:
        return {ordered[0]: target}

    # 权重近似各交付物的事实性章节数量。研究背景不应独自承担整份正文
    # 的 40 篇要求；研究现状通常包含更多主题章节，承担更高覆盖量。
    weights = {
        "research_background": 4,
        "research_status": 12,
        "related_work": 6,
        "narrative_review": 12,
    }
    minimums = {
        "research_background": 2,
        "research_status": 4,
        "related_work": 2,
        "narrative_review": 5,
    }
    quotas = {
        item: min(target, minimums.get(item, 1))
        for item in ordered
    }
    assigned = sum(quotas.values())
    if assigned > target:
        # 极小目标下按请求顺序每类最多分到一篇，避免配额和超过总目标。
        quotas = {item: 0 for item in ordered}
        for item in ordered[:target]:
            quotas[item] = 1
        return quotas

    remaining = target - assigned
    total_weight = sum(weights.get(item, 1) for item in ordered)
    raw_shares = {
        item: remaining * weights.get(item, 1) / max(1, total_weight)
        for item in ordered
    }
    for item in ordered:
        quotas[item] += int(raw_shares[item])
    leftover = target - sum(quotas.values())
    for item in sorted(
        ordered,
        key=lambda value: (
            raw_shares[value] - int(raw_shares[value]),
            weights.get(value, 1),
        ),
        reverse=True,
    )[:leftover]:
        quotas[item] += 1
    return quotas


def _citation_allocation_budget(
    required: int,
    usable: int,
    generation_limit: int,
) -> int:
    """引用分配预算：验收下限之外的写作证据上限。

    “不少于 N 篇”的 N 是校验下限；分配预算允许写手用满可用证据，
    至多到 ``generation_limit``（检索冗余与生成预算的既定上限）。
    可用证据不足下限时退化为可用量（降级路径，与旧行为一致）。
    """
    required = max(0, int(required or 0))
    usable = max(0, int(usable or 0))
    generation_limit = max(0, int(generation_limit or 0))
    ceiling = max(required, generation_limit)
    return min(usable, ceiling)


def _claim_authorized_paper_ids(state: Mapping[str, Any]) -> set[str]:
    """返回当前 Claim Plan 中有证据授权的论文 ID。"""
    from app.agent.claim_plan import _paper_id_from_evidence

    return {
        paper_id
        for claim_plan in (state.get("claim_plans") or [])
        for claim in claim_plan.get("claims") or []
        for evidence_id in claim.get("evidence_ids") or []
        if (paper_id := _paper_id_from_evidence(evidence_id))
    }


def _is_two_part_background_status_request(state: "ResearchAgentState") -> bool:
    """是否为仅交付研究背景和研究现状的论文正文请求。"""
    requested = set(state.get("requested_sections") or [])
    core = set(state.get("core_deliverables") or [])
    return (
        requested == {"background", "research_status"}
        or core == {"research_background", "research_status"}
    )


def _strip_invalid_citation_ids(
    text: str,
    invalid_ids: set[str],
    *,
    valid_ids: set[str],
) -> str:
    """移除正文引用组中的无效或未确认论文标识，保留同组内的有效引用。"""
    if not invalid_ids:
        return text
    from app.core.citation_syntax import (
        _ASCII_GROUP_RE,
        normalize_citation_syntax,
        split_citation_group,
    )

    normalized = normalize_citation_syntax(text, valid_ids)

    def replace_group(match: re.Match[str]) -> str:
        values = split_citation_group(match.group(1))
        if not any(value in invalid_ids for value in values):
            return match.group(0)
        kept = [value for value in values if value not in invalid_ids]
        return "[" + "; ".join(kept) + "]" if kept else ""

    return _ASCII_GROUP_RE.sub(replace_group, normalized)


def _backfill_global_citation_union(
    state: "ResearchAgentState",
    llm,
    outputs: list[str],
    validations: list[dict[str, Any]],
    plans: list[dict[str, Any]],
    allocation_plans: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """把已分配但未被引用的论文补写进所属交付物，保证全局引用并集达标。

    引用配额按交付物分配（如 10+30=40），但主题代表复用和逐节 LLM 改写
    可能造成两份正文重叠、唯一并集不足用户硬性要求。这里对拥有未引用
    计划论文的交付物做一次定向 LLM 补写：论文必须自然融入既有段落，
    不得新增凑数段落；补写结果必须保留原有有效引用集合并重新通过交付物
    校验才会被接受，否则保留原稿。
    """
    required = int(state.get("required_reference_count") or 0)
    if required <= 0 or not outputs:
        return outputs, validations

    from app.agent.deliverable_router import unconfirmed_reference_ids
    from app.core.citation_syntax import extract_citation_ids
    from app.schemas.deliverable_schema import WritingPlan
    from app.tools.validate_deliverable import validate_deliverable

    unconfirmed_ids = unconfirmed_reference_ids(state)
    cards_by_id = {
        str(card.get("paper_id") or ""): card
        for card in state.get("paper_cards") or []
        if card.get("paper_id") and card.get("quality_status") != "invalid"
        and str(card.get("paper_id")) not in unconfirmed_ids
    }
    # WHY: 语法上像引用的未知、失效或未确认论文不能抵扣用户的唯一论文下限；
    # 否则回填提前返回，明明有已分配的有效证据却不尝试修复引用缺口。
    valid_ids = set(cards_by_id)
    cited_union: set[str] = set()
    for text in outputs:
        cited_union.update(
            paper_id for paper_id in extract_citation_ids(text, valid_ids=valid_ids)
            if paper_id in valid_ids
        )
    if len(cited_union) >= required:
        return outputs, validations

    outputs = list(outputs)
    validations = list(validations)
    for index, allocation in enumerate(allocation_plans):
        if index >= len(outputs) or index >= len(plans) or len(cited_union) >= required:
            break
        allocated_ids = list(dict.fromkeys(
            str(paper_id)
            for section in allocation.get("sections") or []
            for paper_id in section.get("paper_ids") or []
            if paper_id
        ))
        shortfall = required - len(cited_union)
        missing_ids = [
            paper_id for paper_id in allocated_ids
            if paper_id not in cited_union and paper_id in cards_by_id
        ][:shortfall]
        if not missing_ids:
            continue

        plan_obj = WritingPlan.model_validate(plans[index])
        from app.services.writer_support import (
            authorized_writer_claims,
            normalize_writer_citations,
            record_candidate,
        )
        authorized_inputs = {pid: authorized_writer_claims(state, pid) for pid in missing_ids}
        if state.get('claim_plans') and any(not v for v in authorized_inputs.values()):
            state.setdefault('writer_attempt_issues', []).append({'code': 'citation_plan_input_mismatch',
                'reason': '引用补写请求缺少当前ClaimPlan授权，交Main重新规划'})
            continue
        raw_old_ids = set(extract_citation_ids(outputs[index], valid_ids=valid_ids))
        old_ids = raw_old_ids & valid_ids
        invalid_old_ids = sorted(raw_old_ids - valid_ids)
        if llm is None:
            from app.deliverables.renderers.base_renderer import _citation_recovery_paragraph

            recovery_paragraph = _citation_recovery_paragraph(
                missing_ids, list(cards_by_id.values())
            )
            if not recovery_paragraph:
                continue
            base_text = _strip_invalid_citation_ids(
                outputs[index], set(invalid_old_ids), valid_ids=valid_ids
            )
            revised = base_text.rstrip() + "\n\n" + recovery_paragraph
        else:
            paper_lines = []
            for paper_id in missing_ids:
                card = cards_by_id.get(paper_id) or {}
                summary = " ".join(filter(None, [
                    str(card.get("method") or ""),
                    str(card.get("contributions") or ""),
                    str(card.get("research_problem") or ""),
                ]))[:200]
                paper_lines.append(
                    f"- [{paper_id}] {card.get('title') or '未题名论文'}"
                    f"（{card.get('year') or '年份未知'}）：{summary}"
                )
            papers_block = (json.dumps(authorized_inputs, ensure_ascii=False) if state.get('claim_plans')
                            else "\n".join(paper_lines))
            invalid_notice = (
                "原稿中的以下引用标记无效或未经语义确认，请删除这些引用标记，不要保留未授权引用："
                + "、".join(f"[{paper_id}]" for paper_id in invalid_old_ids)
                + "。"
                if invalid_old_ids
                else ""
            )
            prompt = (
                "你是中文学术编辑。下面正文的唯一引用数未达到硬性要求，"
                "请把列出的论文自然融入最相关的段落：可以并入已有复合引用，"
                "也可以补一句基于要点的综合转述，但不得新增独立小节或文末凑数段落，"
                "不得改动既有有效引用标记和对应事实表述。"
                f"{invalid_notice}"
                "引用标记必须原样保留 [paper_id] 形式。"
                "请完整输出修改后的全文，不要任何解释。\n\n"
                f"需补入的论文：\n{papers_block}\n\n正文：\n{outputs[index]}"
            )
            try:
                revised = llm.complete(
                    prompt,
                    temperature=0.05,
                    operation=(
                        "backfill_citations:"
                        f"{allocation.get('deliverable_type') or index}"
                    ),
                )
            except Exception as exc:
                from app.agent.execution_budget import is_control_exception

                if is_control_exception(exc):
                    raise
                logger.warning("Citation backfill LLM call failed: %s", exc)
                continue
        if not revised or not revised.strip():
            continue

        record_candidate(state, plan_obj, 'backfill:received', revised, revised,
                         {'valid': False, 'errors': [], 'pending_validation': True})
        raw_revised = revised
        revised, protocol_issues = normalize_writer_citations(revised, list(cards_by_id.values()))
        new_ids = set(extract_citation_ids(revised, valid_ids=valid_ids))
        guard_errors = []
        if not set(missing_ids) <= new_ids or not old_ids <= new_ids:
            guard_errors.append('citation_coverage_not_monotonic')
        if new_ids - (old_ids | set(missing_ids)):
            guard_errors.append('unexpected_citations')
        if len(revised.strip()) < int(len(outputs[index].strip()) * 0.85):
            guard_errors.append('backfill_truncated')
        orig_headings = re.findall(r"^(#{2,4}\s+[^\n]+)", outputs[index], re.M)
        rev_headings = re.findall(r"^(#{2,4}\s+[^\n]+)", revised, re.M)
        if set(orig_headings) - set(rev_headings):
            guard_errors.append('backfill_missing_headings')
        try:
            new_validation = validate_deliverable(revised, plan_obj, state)
        except Exception as exc:
            from app.agent.execution_budget import is_control_exception
            if is_control_exception(exc):
                raise
            new_validation = {'valid': False, 'errors': [f'backfill_validation_error:{type(exc).__name__}']}
            guard_errors.extend(new_validation['errors'])
        if set(new_validation.get('errors') or []) - set(validations[index].get('errors') or []):
            guard_errors.append('backfill_introduced_validation_errors')
        guard_errors.extend(i['reason'] for i in protocol_issues)
        audit_validation = {**new_validation, 'valid': not guard_errors and new_validation.get('valid', False),
                            'errors': [*new_validation.get('errors', []), *guard_errors]}
        cid = record_candidate(state, plan_obj, 'backfill', raw_revised, revised, audit_validation, issues=protocol_issues)
        if guard_errors:
            continue
        state['selected_candidate_id'] = cid

        outputs[index] = revised
        validations[index] = new_validation
        cited_union.update(new_ids & valid_ids)
        logger.info(
            "Citation backfill applied: deliverable=%s added=%d union=%d/%d",
            allocation.get("deliverable_type"),
            len(set(missing_ids) & new_ids),
            len(cited_union),
            required,
        )
    return outputs, validations


def _resolve_allocation_pool(
    state: "ResearchAgentState",
    plan,
    ranked_papers: list,
    required_count: int,
    excluded_ids: set[str] | None,
    selection_target: int,
) -> tuple[dict[str, Any], set[str], list[str], list[str], set[str], int]:
    """构建可用卡片索引、授权论文集合、去重排序候选池与最终分配目标。"""
    from app.schemas.deliverable_schema import CoreDeliverableType

    cards_by_id = {
        str(card.get("paper_id") or ""): card
        for card in state.get("paper_cards") or []
        if card.get("paper_id") and card.get("quality_status") != "invalid"
    }
    allowed_ids = {
        str(paper_id)
        for section in (plan.sections if plan else [])
        for paper_id in section.supporting_paper_ids
        if str(paper_id) in cards_by_id
    } or set(cards_by_id)
    authorized_claim_ids = _claim_authorized_paper_ids(state)
    if authorized_claim_ids:
        allowed_ids &= authorized_claim_ids
        if (
            plan
            and plan.deliverable_type == CoreDeliverableType.RESEARCH_STATUS
            and state.get("max_papers_explicit")
            and _is_two_part_background_status_request(state)
        ):
            # WHY: 两份交付物共享同一个“至少 N 篇”全局并集；研究现状的
            # 概述节可以承载所有已获证据授权的覆盖主张，否则背景先占用的
            # 论文会让研究现状只能复用，最终并集永远低于用户下限。
            allowed_ids |= authorized_claim_ids

    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    for paper in [*ranked_papers, *(state.get("paper_cards") or [])]:
        paper_id = str(paper.get("paper_id") or "")
        if paper_id in allowed_ids and paper_id not in seen_ids:
            seen_ids.add(paper_id)
            ordered_ids.append(paper_id)
    target = min(max(0, int(required_count)), len(ordered_ids))
    selection_budget = max(0, int(selection_target or 0))
    if selection_budget > target:
        # 用户下限之上有预算余量时按预算多分配（仍受实际可用池约束），
        # 避免把“不少于 N 篇”的 N 当精确目标执行——那会让每次输出都
        # 恰好 N 篇引用，浪费已筛选的证据。
        target = min(selection_budget, len(ordered_ids))
    all_ordered_ids = list(ordered_ids)
    normalized_excluded = {str(value) for value in (excluded_ids or set()) if value}
    fresh_ids = [
        paper_id for paper_id in ordered_ids if paper_id not in normalized_excluded
    ]
    # 优先使用尚未被其他交付物占用的论文。只有剩余论文确实不足时，
    # 才允许复用，确保多个交付物的全局并集能够达到用户要求。
    if len(fresh_ids) >= target:
        ordered_ids = fresh_ids
    else:
        ordered_ids = [
            *fresh_ids,
            *[paper_id for paper_id in ordered_ids if paper_id in normalized_excluded],
        ]
    return (
        cards_by_id,
        authorized_claim_ids,
        ordered_ids,
        all_ordered_ids,
        normalized_excluded,
        target,
    )


def _select_round_robin_papers(
    state: "ResearchAgentState",
    plan,
    ordered_ids: list[str],
    all_ordered_ids: list[str],
    cards_by_id: dict[str, Any],
    excluded_ids: set[str],
    target: int,
) -> list[str]:
    """按动态研究路线轮转选文，并做缺失路线复用与章节下限补选兜底。"""
    from app.schemas.deliverable_schema import CoreDeliverableType

    # 按动态研究路线轮转选择最低引用集合，避免单一路线占满全部名额，而其他有证据支持的路线永远进不了 Writer。
    taxonomy = state.get("dynamic_taxonomy") or {}
    fallback_theme_ids = {
        str(theme.get("theme_id") or "")
        for theme in taxonomy.get("themes") or []
        if theme.get("theme_id")
        and re.search(
            r"其他|其它|未分类|兜底|other|misc",
            str(theme.get("name") or ""),
            re.I,
        )
    }
    theme_order = [
        str(theme.get("theme_id") or "")
        for theme in taxonomy.get("themes") or []
        if theme.get("theme_id")
        and str(theme.get("theme_id") or "") not in fallback_theme_ids
    ]
    theme_by_paper = {
        str(item.get("paper_id") or ""): str(item.get("primary_theme_id") or "")
        for item in taxonomy.get("assignments") or []
        if item.get("paper_id")
    }
    preferred_ordered_ids = [
        paper_id
        for paper_id in ordered_ids
        if theme_by_paper.get(paper_id) not in fallback_theme_ids
    ]
    fallback_ordered_ids = [
        paper_id
        for paper_id in ordered_ids
        if theme_by_paper.get(paper_id) in fallback_theme_ids
    ]
    # 当主要研究路线已有足够论文时，兜底主题不参与最低引用集合；
    # 只有主要路线数量确实不足，才把兜底论文放到最后补足。
    selection_order = [*preferred_ordered_ids, *fallback_ordered_ids]
    theme_buckets = {
        theme_id: [
            paper_id
            for paper_id in preferred_ordered_ids
            if theme_by_paper.get(paper_id) == theme_id
        ]
        for theme_id in theme_order
    }
    selected_ids: list[str] = []
    bucket_offsets = {theme_id: 0 for theme_id in theme_order}
    while len(selected_ids) < target:
        added = False
        for theme_id in theme_order:
            bucket = theme_buckets.get(theme_id) or []
            offset = bucket_offsets[theme_id]
            if offset >= len(bucket):
                continue
            paper_id = bucket[offset]
            bucket_offsets[theme_id] += 1
            if paper_id not in selected_ids:
                selected_ids.append(paper_id)
                added = True
            if len(selected_ids) >= target:
                break
        if not added:
            break
    for paper_id in selection_order:
        if len(selected_ids) >= target:
            break
        if paper_id not in selected_ids:
            selected_ids.append(paper_id)

    # 前一个交付物可能已用完某个小众但重要的研究路线。
    # 后续“研究现状”若完全排除这些论文，会出现有主题标题却
    # 没有任何证据的空节。允许每个缺失路线复用一篇代表论文，
    # 同时保留 target 篇未使用论文，因此不降低整份正文的全局引用并集。
    if (
        excluded_ids
        and plan
        and plan.deliverable_type == CoreDeliverableType.RESEARCH_STATUS
    ):
        represented_themes = {
            theme_by_paper.get(paper_id) for paper_id in selected_ids
        }
        for theme_id in theme_order:
            if theme_id in represented_themes:
                continue
            reusable = next(
                (
                    paper_id
                    for paper_id in all_ordered_ids
                    if paper_id in excluded_ids
                    and theme_by_paper.get(paper_id) == theme_id
                ),
                None,
            )
            if reusable and reusable not in selected_ids:
                selected_ids.append(reusable)

    # 章节级下限的选择兜底：轮转选择按 dynamic_taxonomy 主题分桶，而写作
    # 计划的路线小节可能来自证据要求路线或合并路线（section_id 不在
    # taxonomy 里），两者不同构时某条正式路线只会被选中一篇；独占归属又
    # 让它无法从别的小节借调证据，最终写成"本节纳入 1 篇文献"（2026-08-30
    # 实测）。这里只按该小节自身的授权论文补选，不复用他节论文、不放宽
    # 全局唯一引用要求；授权池本身不足时留给下面的缺口诊断如实报告。
    if plan:
        for section in plan.sections:
            floor = int(section.minimum_unique_references or 0)
            if floor <= 0:
                continue
            own_ids = [
                str(paper_id)
                for paper_id in section.supporting_paper_ids
                if str(paper_id) in cards_by_id
            ]
            chosen = [paper_id for paper_id in own_ids if paper_id in selected_ids]
            if len(chosen) >= floor:
                continue
            for candidate_pool in (ordered_ids, all_ordered_ids):
                for paper_id in own_ids:
                    if len(chosen) >= floor:
                        break
                    if paper_id in selected_ids or paper_id not in candidate_pool:
                        continue
                    selected_ids.append(paper_id)
                    chosen.append(paper_id)
                if len(chosen) >= floor:
                    break
    return selected_ids


def _build_section_allocation_specs(
    plan,
    selected_ids: list[str],
    authorized_claim_ids: set[str],
) -> list[dict[str, Any]]:
    """构造各可分配正文小节的候选论文白名单。"""
    structural_ids = {
        "scope_definition",
        "search_scope",
        "evidence_statement",
        "abstract",
        "conclusion",
    }
    section_specs: list[dict[str, Any]] = []
    if plan:
        for section in plan.sections:
            section_allowed = [
                str(paper_id)
                for paper_id in section.supporting_paper_ids
                if str(paper_id) in selected_ids
            ]
            if section_allowed and section.id not in structural_ids:
                section_specs.append(
                    {
                        "section_id": section.id,
                        "section": section.title,
                        "purpose": section.purpose,
                        "allowed_ids": section_allowed,
                    }
                )
    if not section_specs and selected_ids:
        section_specs = [
            {
                "section_id": "body",
                "section": "正文",
                "purpose": "按证据组织研究现状",
                "allowed_ids": list(selected_ids),
            }
        ]
    if section_specs and authorized_claim_ids:
        # 路线规划只承载核心论文，coverage plan 中的合格论文可能没有原始
        # 路线归属。把它们放入最宽泛的正文节，保持“每个引用都有章节授权”
        # 而不把论文重新伪装成新的研究路线。
        assigned_ids = {
            paper_id
            for spec in section_specs
            for paper_id in spec.get("allowed_ids") or []
        }
        uncovered_ids = [
            paper_id
            for paper_id in selected_ids
            if paper_id in authorized_claim_ids and paper_id not in assigned_ids
        ]
        if uncovered_ids:
            section_specs[0]["allowed_ids"].extend(uncovered_ids)
    return section_specs


def _collect_llm_section_preferences(
    state: "ResearchAgentState",
    llm,
    selected_ids: list[str],
    paper_summaries: list[dict[str, Any]],
    section_specs: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """向模型征询语义章节偏好；模型失败时优雅降级为空偏好（保留确定性分配）。"""
    from app.core.json_utils import parse_json_object

    proposed: dict[str, list[str]] = {
        spec["section_id"]: [] for spec in section_specs
    }
    summary_id_by_index = {item["idx"]: item["paper_id"] for item in paper_summaries}
    section_by_id = {spec["section_id"]: spec for spec in section_specs}
    section_id_by_title = {spec["section"]: spec["section_id"] for spec in section_specs}

    prompt = f"""你是学术写作规划助手。给定以下 {len(paper_summaries)} 篇论文和写作章节，
请为每个章节分配与其研究问题直接相关的论文。
用户确认的研究重点：
{json.dumps(state.get("selected_scope") or {}, ensure_ascii=False)}

论文列表：
{json.dumps(paper_summaries, ensure_ascii=False, indent=2)}

写作章节：{json.dumps([
    {
        "section_id": item["section_id"],
        "section": item["section"],
        "purpose": item.get("purpose") or "",
    }
    for item in section_specs
], ensure_ascii=False)}

请返回 JSON：
{{"sections": [{{"section_id": "章节ID", "section": "章节名", "paper_ids": ["p1", "p2"]}}]}}

要求：
1. 只使用论文列表中的 paper_id
2. 每篇论文只分配给一个与其研究问题最匹配的章节，禁止重复分配
3. 优先匹配章节目的和用户研究重点；不得为均匀分配而将与当前主题无直接关系的论文硬塞进任何章节。相关性须依据用户语义框架和论文证据判断。
4. 允许低相关论文不分配；不得为了达到数量要求而强行塞入章节
5. 综述/调研类论文（标题含 review/survey/综述）优先分配到研究现状主题章节，作为领域格局与宏观背景的引用锚点
"""

    if llm is not None and paper_summaries and section_specs:
        try:
            from app.core.config import get_settings

            response = llm.complete(
                prompt,
                response_format="json_object",
                temperature=0.1,
                timeout=get_settings().llm_control_plane_timeout,
                operation="citation_allocation_planning",
            )
            result = parse_json_object(response)
            for raw_section in result.get("sections") or []:
                section_id = str(raw_section.get("section_id") or "")
                if section_id not in section_by_id:
                    section_id = section_id_by_title.get(
                        str(raw_section.get("section") or ""), ""
                    )
                if section_id not in section_by_id:
                    continue
                raw_ids = [
                    str(paper_id) for paper_id in raw_section.get("paper_ids") or []
                ]
                raw_ids.extend(
                    summary_id_by_index.get(index, "")
                    for index in raw_section.get("paper_indices") or []
                    if isinstance(index, int)
                )
                allowed = set(section_by_id[section_id]["allowed_ids"])
                proposed[section_id].extend(
                    paper_id
                    for paper_id in raw_ids
                    if paper_id in allowed and paper_id not in proposed[section_id]
                )
        except Exception as exc:
            from app.runtime_kernel import is_control_exception

            if is_control_exception(exc):
                raise
            logger.warning(
                "Citation allocation planning failed: %s; using deterministic allocation",
                exc,
            )

    preferred_sections: dict[str, list[str]] = {
        paper_id: [] for paper_id in selected_ids
    }
    for section_id, paper_ids in proposed.items():
        for paper_id in paper_ids:
            if (
                paper_id in preferred_sections
                and section_id not in preferred_sections[paper_id]
            ):
                preferred_sections[paper_id].append(section_id)
    return preferred_sections


def _compile_single_section_assignments(
    selected_ids: list[str],
    section_specs: list[dict[str, Any]],
    preferred_sections: dict[str, list[str]],
    cards_by_id: dict[str, Any],
    details_by_id: dict[str, Any],
    target: int,
) -> dict[str, list[str]]:
    """将语义偏好确定性编译为“单篇单节”分配计划。"""
    # 旧实现允许同一论文被分配到多节，且只按当前章节长度补齐，
    # 会把语义不相关的证据硬塞进短章节。
    proposed: dict[str, list[str]] = {spec["section_id"]: [] for spec in section_specs}
    capacity = max(
        3,
        (target + max(1, len(section_specs)) - 1) // max(1, len(section_specs)) + 2,
    )
    for paper_id in selected_ids:
        eligible = [spec for spec in section_specs if paper_id in spec["allowed_ids"]]
        if not eligible:
            continue
        under_capacity = [
            spec
            for spec in eligible
            if len(proposed[spec["section_id"]]) < capacity
        ]
        candidates = under_capacity or eligible
        card = cards_by_id.get(paper_id) or details_by_id.get(paper_id) or {}
        chosen = max(
            candidates,
            key=lambda spec: (
                _citation_section_fit_score(card, spec),
                2.0 if spec["section_id"] in preferred_sections[paper_id] else 0.0,
                -0.8 * len(proposed[spec["section_id"]]),
                1.0 if spec["section_id"].startswith("theme_") else 0.0,
                -section_specs.index(spec),
            ),
        )
        proposed[chosen["section_id"]].append(paper_id)
    return proposed


def _rebalance_section_floors(
    plan,
    proposed: dict[str, list[str]],
    section_specs: list[dict[str, Any]],
    cards_by_id: dict[str, Any],
    details_by_id: dict[str, Any],
    target: int,
) -> list[dict[str, Any]]:
    """按章节级最低引用契约在盈余小节间迁移授权论文，并返回仍不足的缺口诊断。"""
    from app.schemas.deliverable_schema import CoreDeliverableType

    # 章节级最低引用优先读写作计划的章节契约（WritingSection
    # .minimum_unique_references），计划未携带契约时沿用"高引用量研究现状
    # 每节至少两篇"的既有口径。无可移动证据时不再静默保留稀疏分配，而是把
    # 缺口写成确定性诊断，由交付物校验与最终门禁如实报告。
    section_floor_deficits: list[dict[str, Any]] = []
    if not plan:
        return section_floor_deficits

    section_by_id = {spec["section_id"]: spec for spec in section_specs}
    planned_floors = {
        str(section.id): int(section.minimum_unique_references or 0)
        for section in plan.sections
    }
    legacy_route_floor = (
        2
        if plan.deliverable_type == CoreDeliverableType.RESEARCH_STATUS
        and target >= 20
        else 0
    )
    minimum_by_section: dict[str, int] = {}
    for spec in section_specs:
        section_id = str(spec["section_id"])
        is_route_section = section_id.startswith("theme_") or section_id in {
            "cross_route_comparison",
            "research_gaps",
        }
        floor = planned_floors.get(section_id) or (
            legacy_route_floor if is_route_section else 0
        )
        if floor > 0:
            minimum_by_section[section_id] = floor
    for target_section_id, minimum in minimum_by_section.items():
        target_spec = section_by_id[target_section_id]
        while len(proposed[target_section_id]) < minimum:
            movable: list[tuple[float, str, str]] = []
            for donor_id, donor_ids in proposed.items():
                if donor_id == target_section_id or len(
                    donor_ids
                ) <= minimum_by_section.get(donor_id, 1):
                    continue
                donor_spec = section_by_id[donor_id]
                for paper_id in donor_ids:
                    if paper_id not in target_spec["allowed_ids"]:
                        continue
                    card = (
                        cards_by_id.get(paper_id) or details_by_id.get(paper_id) or {}
                    )
                    gain = _citation_section_fit_score(
                        card, target_spec
                    ) - _citation_section_fit_score(card, donor_spec)
                    movable.append((gain, donor_id, paper_id))
            if not movable:
                break
            _, donor_id, paper_id = max(movable, key=lambda item: item[0])
            proposed[donor_id].remove(paper_id)
            proposed[target_section_id].append(paper_id)
        if len(proposed[target_section_id]) < minimum:
            section_floor_deficits.append(
                {
                    "section_id": target_section_id,
                    "section": target_spec["section"],
                    "required_unique_references": minimum,
                    "assigned_unique_references": len(proposed[target_section_id]),
                    "authorized_paper_count": len(target_spec["allowed_ids"]),
                }
            )
    if section_floor_deficits:
        logger.warning(
            "Citation allocation left %d section(s) below the evidence floor: %s",
            len(section_floor_deficits),
            [item["section_id"] for item in section_floor_deficits],
        )
    return section_floor_deficits


def _plan_citation_allocation(
    state: "ResearchAgentState",
    llm,
    ranked_papers: list,
    required_count: int,
    writing_plan=None,
    excluded_ids: set[str] | None = None,
    selection_target: int = 0,
) -> dict:
    """生成可执行的逐章节引用计划，并拒绝用低相关论文补齐数量。

    LLM 只负责提供语义分配建议；最终输出统一使用 ``paper_id``，并由
    写作计划限定可分配证据。相关证据不足时由写作前门禁阻止生成。

    ``selection_target`` 是本交付物的引用分配预算（来自
    ``_citation_allocation_budget`` 的权重拆分）：高于 ``required_count``
    时按预算多分配证据，让写手能引用超过最低量的论文；验收仍以
    ``minimum_unique_references``（= 用户下限）为准。缺省 0 保持旧的
    精确按下限分配行为。
    """
    from app.schemas.deliverable_schema import WritingPlan

    plan = (
        writing_plan
        if isinstance(writing_plan, WritingPlan)
        else WritingPlan.model_validate(writing_plan)
        if writing_plan
        else None
    )
    (
        cards_by_id,
        authorized_claim_ids,
        ordered_ids,
        all_ordered_ids,
        normalized_excluded,
        target,
    ) = _resolve_allocation_pool(
        state, plan, ranked_papers, required_count, excluded_ids, selection_target
    )
    selected_ids = _select_round_robin_papers(
        state, plan, ordered_ids, all_ordered_ids, cards_by_id, normalized_excluded, target
    )

    details_by_id = {
        str(paper.get("paper_id") or ""): paper
        for paper in state.get("paper_details") or []
        if paper.get("paper_id")
    }
    summary_ids = [
        *selected_ids,
        *[paper_id for paper_id in ordered_ids if paper_id not in selected_ids][:10],
    ]
    paper_summaries = [
        {
            "idx": i + 1,
            "paper_id": paper_id,
            "title": (
                details_by_id.get(paper_id, {}).get("title")
                or cards_by_id.get(paper_id, {}).get("title")
                or ""
            ),
            "year": (
                details_by_id.get(paper_id, {}).get("year")
                or cards_by_id.get(paper_id, {}).get("year")
            ),
            "abstract": (details_by_id.get(paper_id, {}).get("abstract") or "")[:200],
        }
        for i, paper_id in enumerate(summary_ids)
    ]

    section_specs = _build_section_allocation_specs(
        plan, selected_ids, authorized_claim_ids
    )
    preferred_sections = _collect_llm_section_preferences(
        state, llm, selected_ids, paper_summaries, section_specs
    )
    proposed = _compile_single_section_assignments(
        selected_ids, section_specs, preferred_sections, cards_by_id, details_by_id, target
    )
    section_floor_deficits = _rebalance_section_floors(
        plan, proposed, section_specs, cards_by_id, details_by_id, target
    )

    already_assigned = {
        paper_id for paper_ids in proposed.values() for paper_id in paper_ids
    }
    normalized_sections = [
        {
            "section_id": spec["section_id"],
            "section": spec["section"],
            "paper_ids": proposed[spec["section_id"]],
        }
        for spec in section_specs
    ]
    logger.info(
        "Citation allocation plan normalized: target=%d assigned=%d sections=%d",
        target,
        len(already_assigned),
        len(normalized_sections),
    )
    return {
        "minimum_unique_references": target,
        "assigned_unique_references": len(already_assigned),
        "reused_paper_ids": sorted(
            paper_id for paper_id in already_assigned if paper_id in normalized_excluded
        ),
        "sections": normalized_sections,
        "section_floor_deficits": section_floor_deficits,
    }


def _citation_section_fit_score(
    card: dict[str, Any],
    section: dict[str, Any],
) -> float:
    """评估论文证据与章节功能的匹配度，仅用于约束引用分配。"""
    section_id = str(section.get("section_id") or "")
    section_text = " ".join([
        str(section.get("section") or ""),
        str(section.get("purpose") or ""),
    ]).lower()
    card_text = " ".join([
        str(card.get("title") or ""),
        str(card.get("research_problem") or ""),
        str(card.get("method") or ""),
        str(card.get("study_design") or ""),
        " ".join(str(value) for value in card.get("behavior_categories") or []),
    ]).lower()
    fields = {
        str(field)
        for field, claims in (card.get("field_claims") or {}).items()
        if claims
    }
    score = 0.0
    if section_id.startswith("theme_"):
        score += 8.0
    field_preferences = {
        "problem_context": {"research_problem": 3.0, "contributions": 1.0},
        "importance": {"contributions": 3.0, "results": 1.0, "research_problem": 1.0},
        "existing_approaches": {"method": 3.0, "dataset": 1.5, "results": 1.0},
        "research_need": {"limitations": 4.0, "research_problem": 1.0},
        "research_gaps": {"limitations": 4.0, "research_problem": 1.0},
        "cross_route_comparison": {"method": 2.0, "dataset": 1.5, "metrics": 1.5},
    }
    for field, weight in field_preferences.get(section_id, {}).items():
        if field in fields:
            score += weight
    keyword_groups = {
        "research_need": ["limitation", "challenge", "gap", "future", "局限", "挑战", "不足", "未来"],
        "research_gaps": ["limitation", "challenge", "gap", "future", "局限", "挑战", "不足", "空白"],
        "existing_approaches": ["model", "method", "network", "algorithm", "模型", "方法", "网络", "算法"],
        "importance": [
            "importance", "significance", "critical", "essential", "value", "demand",
            "drive", "application", "重要", "意义", "关键", "价值", "需求", "驱动", "应用", "前景",
        ],
    }
    score += 0.5 * sum(
        keyword in card_text
        for keyword in keyword_groups.get(section_id, [])
    )
    # 小量词项重合用于同分时的稳定排序，不作事实判定。
    section_tokens = set(re.findall(r"[a-z][a-z0-9_-]{2,}|[\u4e00-\u9fff]{2,4}", section_text))
    card_tokens = set(re.findall(r"[a-z][a-z0-9_-]{2,}|[\u4e00-\u9fff]{2,4}", card_text))
    score += min(2.0, 0.25 * len(section_tokens & card_tokens))
    return score
