"""交付物章节文本切分、清洗、引用规范化、兜底拼装与改写校验工具。

从 ``app/deliverables/renderers/base_renderer.py`` 拆分出的纯文本与无状态辅助模块，
不依赖 ``app.agent``、``app.services`` 或 ``app.tools``。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.core.citation_syntax import (
    extract_citation_ids as extract_normalized_citation_ids,
    normalize_citation_syntax,
    paper_id_from_evidence,
)
from app.core.text_quality import (
    AGENT_PROCESS_LANGUAGE_RE,
    EDITORIAL_LEAKAGE_RE,
    detect_english_sentences,
    detect_incomplete_fragments,
    detect_token_only_fragments,
    strip_evidence_meta_language,
)
from app.deliverables.few_shot_blueprints import (
    get_section_blueprint,
)
from app.schemas.deliverable_schema import CoreDeliverableType, WritingPlan

_AGENT_PROCESS_LANGUAGE_RE = AGENT_PROCESS_LANGUAGE_RE
_EDITORIAL_LEAKAGE_RE = EDITORIAL_LEAKAGE_RE
_english_sentences = detect_english_sentences
_incomplete_section_fragments = detect_incomplete_fragments
_strip_evidence_meta_language = strip_evidence_meta_language

logger = logging.getLogger(__name__)


def _survey_papers(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """提取写作候选中的综述/调研类论文（evidence_role=survey）。"""
    return [
        {
            "paper_id": card.get("paper_id"),
            "title": card.get("title"),
            "year": card.get("year"),
        }
        for card in cards
        if str(card.get("evidence_role") or "") == "survey"
    ]


def _claim_constraints_for_title(
    claim_plans: list[dict[str, Any]] | None, section_title: str
) -> str:
    """按路线名或背景段落标签匹配该章节的 claim 约束文本。

    章节检查点指纹复用本函数，保证失效判定与实际进入提示词的约束一致。
    """
    by_route = {
        str(item.get("route_name") or ""): item for item in (claim_plans or [])
    }
    cleaned_title = str(section_title or "").strip()
    # 精确匹配路线名
    for route_name, plan_item in by_route.items():
        if route_name in cleaned_title or cleaned_title in route_name:
            return _render_claim_constraints(plan_item)
    # 背景节：按标题关键词模糊匹配
    if not cleaned_title:
        return ""
    title_tokens = set(re.findall(r"[一-鿿]{2,}", cleaned_title.lower()))
    for route_name, plan_item in by_route.items():
        plan_tokens = set(re.findall(r"[一-鿿]{2,}", route_name.lower()))
        if title_tokens & plan_tokens:
            return _render_claim_constraints(plan_item)
    return ""


def _requires_cross_route_synthesis(plan: WritingPlan, section_id: str) -> bool:
    themes = [section.id for section in plan.sections if section.id.startswith("theme_")]
    return len(themes) > 1 and section_id == themes[-1]



# 各章节独立改写、互不可见，few-shot 蓝本里的免责句式会被逐节复制。实测
# "不宜仅凭单项指标作统一排序"在一篇综述的四个小节中重复出现。这里做跨章节
# 去重：只保留首次出现，后续删除。
#
# 尾部通配一律排除逗号与顿号：允许跨过它们会让一个模式吞掉相邻的下一个分句
# （实测 pattern1 的尾部吞掉了紧随其后的"，并不构成简单的优劣"，只剩"关系。"）。
_BOILERPLATE_CLAUSE_PATTERNS = (
    # 蓝本 example 中的"不能仅凭单项指标作统一排序"及其常见改写。
    r"[，；。]?\s*(?:因此|故|所以)?\s*不(?:宜|能|应)(?:仅|只)?(?:凭|依据|根据|按)"
    r"[^，、；。\n]{0,12}统一排序[^，、；。\n]{0,10}[。；]?",
    # "不构成简单的优劣关系""并非简单的优劣排序"一类同义免责。
    r"[，；。]?\s*(?:二者|两者|各路线|它们)?(?:并)?不(?:构成|存在|意味着)"
    r"[^，、；。\n]{0,12}优劣(?:关系|排序|之分)[^，、；。\n]{0,10}[。；]?",
)


def _section_authorized_paper_ids(
    section_id: str,
    plan: WritingPlan,
    state: dict[str, Any],
) -> set[str]:
    """返回 fallback 当前章节的授权论文集合。"""
    section = next((item for item in plan.sections if item.id == section_id), None)
    allowed = {str(item) for item in (section.supporting_paper_ids if section else []) if item}
    for item in (state.get("citation_allocation_plan") or {}).get("sections") or []:
        if str(item.get("section_id") or "") == section_id:
            allowed.update(str(value) for value in item.get("paper_ids") or [] if value)
    return allowed


def _normalize_fallback_claim(text: str) -> str:
    """生成仅用于去重的规范文本，不改变实际交付物措辞。"""
    text = _neutralize_evidence_self_reference(text)
    text = re.sub(r"\[[^\]]+\]", "", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，,。；;、！？!?：:（）()“”\"'「」]", "", text)
    return text.casefold()


def _deduplicate_fallback_claims(
    sections: list[tuple[str, str]],
    plan: WritingPlan,
    state: dict[str, Any],
) -> list[tuple[str, str]]:
    """按规范文本、引用集合和章节授权集去重 fallback 的重复句。

    只在同节且授权集一致时合并；跨节或授权集不同即使文本相同也保留，
    因而不会把一个章节的合法引用迁移到另一个章节。不同引用集合的同一
    主张会在原章节内合并引用并集，保证授权引用不丢失。
    """
    sentence_re = re.compile(r"[^。！？!?\n]*\[[^\]]+\][^。！？!?\n]*[。！？!?]?")
    result: list[tuple[str, str]] = []
    for section_id, text in sections:
        authorized = frozenset(_section_authorized_paper_ids(section_id, plan, state))
        matches = list(sentence_re.finditer(text))
        if not matches:
            result.append((section_id, text))
            continue
        # WHY: 分组键包含授权集合，确保相同措辞只在同一章节授权边界内合并。
        groups: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
        for match in matches:
            sentence = match.group(0)
            citation_ids = set(_citation_ids(sentence))
            if not citation_ids:
                continue
            key = (_normalize_fallback_claim(sentence), authorized)
            group = groups.setdefault(key, {
                "first": match,
                "citation_ids": set(),
            })
            group["citation_ids"].update(citation_ids)

        output_parts: list[str] = []
        cursor = 0
        emitted: set[tuple[str, frozenset[str]]] = set()
        for match in matches:
            output_parts.append(text[cursor:match.start()])
            sentence = match.group(0)
            citation_ids = set(_citation_ids(sentence))
            key = (_normalize_fallback_claim(sentence), authorized)
            if not citation_ids or key not in groups:
                output_parts.append(sentence)
            elif key in emitted:
                # 同节同授权的重复主张只删除正文重复项；引用已并入首次句。
                pass
            else:
                merged = re.sub(r"\[[^\]]+\]", "", sentence).rstrip()
                merged = merged.rstrip("。！？!? ") + "[" + "; ".join(sorted(groups[key]["citation_ids"])) + "]"
                if not merged.endswith(("。", "！", "？", "!", "?")):
                    merged += "。"
                output_parts.append(merged)
                emitted.add(key)
            cursor = match.end()
        output_parts.append(text[cursor:])
        output = re.sub(r"\n{3,}", "\n\n", "".join(output_parts)).strip()
        if output:
            result.append((section_id, output))
    return result



def _split_fallback_sections(text: str, plan: WritingPlan) -> list[tuple[str, str]]:
    """按 WritingPlan 标题恢复 fallback 的 section 记录。"""
    matches = list(re.finditer(r"^(#{2,4})\s+(.+?)\s*$", text or "", re.M))
    by_title: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        by_title[match.group(2).strip()] = text[match.start():end].strip()
    return [
        (section.id, by_title[section.title])
        for section in plan.sections
        if section.title in by_title
    ]


def _deduplicate_boilerplate_clauses(
    sections: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """跨章节删除重复的免责套话，只保留首次出现。

    逐节并发改写时每个章节都看不到其他章节，蓝本里的免责句式因此被反复复制。
    这类句子本身没错，但在同一篇综述里出现四次会暴露模板痕迹。删除后若句子
    所在段落变空，段落一并移除，避免留下空行。
    """
    compiled = [re.compile(pattern) for pattern in _BOILERPLATE_CLAUSE_PATTERNS]
    seen: set[int] = set()
    result: list[tuple[str, str]] = []
    for section_id, text in sections:
        cleaned = text
        for index, pattern in enumerate(compiled):
            if not pattern.search(cleaned):
                continue
            if index in seen:
                cleaned = pattern.sub("", cleaned)
            else:
                # 首次出现保留，仅记录，后续章节再遇到才删。
                seen.add(index)
        cleaned = _tidy_after_clause_removal(cleaned)
        if not _has_body_text(cleaned):
            # 整节正文只有这句套话：删掉会留下裸标题。保留原文，让门禁去报告
            # 该节证据不足，而不是在正文里留一个空章节。
            result.append((section_id, text))
            continue
        result.append((section_id, cleaned))
    return result


def _has_body_text(text: str) -> bool:
    """判断章节除标题外是否还有正文。"""
    return any(
        line.strip() and not line.lstrip().startswith("#")
        for line in text.split("\n")
    )


def _tidy_after_clause_removal(text: str) -> str:
    """删除套话后收拾标点与空行，避免出现"……，。"或缺失句末标点。"""
    lines = []
    for line in text.split("\n"):
        line = line.rstrip()
        # 悬空的分句标点：删掉句尾子句后原本的逗号会紧贴句末标点。
        line = re.sub(r"[，、；]\s*(?=[。；])", "", line)
        line = re.sub(r"[，、]{2,}", "，", line)
        if line and not line.startswith("#"):
            # 模式的前导标点会被一并删除，行尾可能只剩正文或悬空逗号；
            # 两种情况都补回句号，保持正文由完整句子构成。
            line = re.sub(r"[，、；]$", "。", line)
            if not re.search(r"[。；！？：)）”\"']$", line):
                line = f"{line}。"
        lines.append(line)
    # 折叠因整句删除而产生的空行，但保留标题与正文之间的单个换行结构。
    collapsed: list[str] = []
    for line in lines:
        if not line.strip() and (not collapsed or not collapsed[-1].strip()):
            continue
        collapsed.append(line)
    return "\n".join(collapsed).strip()


def _conservative_evidence_section(section, cards: list[dict[str, Any]]) -> str:
    """失败章节的保守证据段：只罗列分配给该节的文献事实，不做任何综合推断。

    此前只输出"《标题》（年份）"的清单，读者拿到的是书目而非综述文字。改为
    在同样不做推断的前提下，把卡片里已有的研究问题与方法逐篇如实陈述——这些
    都是各文献自身报告的内容，不构成跨文献综合，但足以让本节成为可读段落。
    """
    heading = _section_heading(section)
    pid_set = {str(p) for p in section.supporting_paper_ids or []}
    section_cards = (
        [card for card in cards if str(card.get("paper_id") or "") in pid_set]
        if pid_set
        else cards[:6]
    )
    entries: list[str] = []
    for card in section_cards[:60]:
        pid = str(card.get("paper_id") or "")
        title = _safe_title_for_body(card.get("title"))
        if not pid or not title:
            continue
        year = card.get("year") or "年份未知"
        venue = str(card.get("venue") or "").strip()
        source_note = f"{year}，{venue}" if venue else str(year)
        # 只引用卡片中已有的原文级陈述，不做任何跨文献推断或补写。
        problem = _first_sentence(card.get("research_problem"))
        method = _first_sentence(card.get("method"))
        detail = ""
        if problem and method:
            detail = f"针对{problem}，采用{method}"
        elif problem:
            detail = f"针对{problem}展开研究"
        elif method:
            detail = f"采用{method}"
        if detail:
            entries.append(f"《{title}》（{source_note}）{detail}[{pid}]。")

    if not entries:
        return "\n".join([heading, "当前证据池中没有分配给本节的论文。"])

    lead = "已有文献分别从以下问题设定与方法路径展开研究："
    return "\n".join([heading, lead, *entries])


def _first_sentence(value: Any, limit: int = 80) -> str:
    """取字段首句并去掉句末标点，用于拼接为可读短语。"""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text:
        return ""
    text = re.split(r"[。；;！!？?\n]", text)[0].strip()
    text = text.rstrip("，,、").strip()
    return text[:limit]


def _safe_title_for_body(value: Any) -> str:
    """返回可放入中文正文的书目标签，避免英文题名被当成正文句子。"""
    title = re.sub(r"\s+", " ", str(value or "")).strip()
    if not title:
        return ""
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", title))
    latin_count = len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)?", title))
    # 纯英文题名来自检索元数据，不能未经转述直接写入正文；混合题名在
    # 英文词较多时同样可能触发“完整英文句子”门禁，统一使用中性标签。
    if latin_count and (cjk_count == 0 or (latin_count >= 7 and cjk_count <= 3)):
        return "该研究"
    return title


def _safe_claim_for_body(value: Any) -> str:
    """返回可直接放入中文兜底正文的授权主张；英文整句留给可用模型转述。"""
    text = _neutralize_evidence_self_reference(str(value or "")).strip()
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    # 部分抽取器会把英文空格去掉，导致 detect_english_sentences 只看到
    # 一个超长拉丁词；按字符量补一层保守识别，避免英文原句泄漏正文。
    if (
        not text
        or _english_sentences(text)
        or (latin_chars >= 24 and cjk_chars <= 3)
        # 指标名、模型名或数据集名不是可独立成句的学术主张。抽取器把
        # "accuracy/F1" 等字段粘连时，必须留在证据层等待重新转述。
        or cjk_chars < 6
    ):
        return ""
    return text.rstrip("。，；、,.; ")


def _claim_plan_claims_by_paper(state: dict[str, Any]) -> dict[str, list[str]]:
    """按论文索引当前 Claim Plan 中已授权的可写主张。"""
    result: dict[str, list[str]] = {}
    for plan in state.get("claim_plans") or []:
        for claim in plan.get("claims") or []:
            text = _neutralize_evidence_self_reference(
                claim.get("claim_text") or claim.get("claim") or ""
            ).strip()
            if not text:
                continue
            for evidence_id in claim.get("evidence_ids") or []:
                paper_id = paper_id_from_evidence(evidence_id)
                if paper_id and text not in result.setdefault(paper_id, []):
                    result[paper_id].append(text)
    return result


def _allocated_paper_ids_for_section(state: dict[str, Any], section_id: str) -> list[str]:
    """读取当前交付物为章节分配的额外论文，兼容旧版 section/title 字段。"""
    ids: list[str] = []
    for item in (state.get("citation_allocation_plan") or {}).get("sections") or []:
        if str(item.get("section_id") or "") != str(section_id):
            continue
        for paper_id in item.get("paper_ids") or []:
            value = str(paper_id or "")
            if value and value not in ids:
                ids.append(value)
    return ids


def _heading(title: str, heading_level: int | None = 2) -> str:
    return f"{'#' * int(heading_level or 2)} {title}"


def _section_heading(section) -> str:
    return _heading(section.title, section.heading_level)


def _clean_route_title(title: str) -> str:
    return re.sub(
        r"^[（(][一二三四五六七八九十0-9]+[）)]\s*", "", str(title or "")
    ).strip()


def _route_titles(plan: WritingPlan) -> list[str]:
    return [
        title
        for section in plan.sections
        if section.id.startswith("theme_")
        and (title := _clean_route_title(section.title))
    ]


def _synthesis_aspects(items: list[dict[str, Any]]) -> list[str]:
    aspect_fields = (
        ("研究问题", ("reported_problems", "common_problems")),
        ("研究方法", ("reported_methods", "common_methods")),
        ("研究发现", ("reported_findings",)),
        ("适用边界与局限", ("synthesized_gaps", "author_stated_limitations")),
    )
    return [
        label
        for label, fields in aspect_fields
        if any(item.get(field) for item in items for field in fields)
    ]


def _status_overview_lead(topic: str, route_titles: list[str]) -> str:
    if route_titles:
        return f"围绕{topic}，现有研究主要从{'、'.join(route_titles)}等方向展开。"
    return f"围绕{topic}，现有文献从不同研究对象、分析视角与实践问题展开讨论。"


def _cross_route_summary(
    topic: str,
    route_titles: list[str],
    synthesis_items: list[dict[str, Any]],
) -> str:
    routes = "、".join(route_titles) if route_titles else "现有研究方向"
    aspects = "、".join(_synthesis_aspects(synthesis_items)) or "关注重点与主要结论"
    return f"综合来看，围绕{topic}的{routes}在{aspects}上呈现出各自的侧重与相互补充的认识。"


def _evidence_limited_section(
    section_id: str,
    title: str,
    heading_level: int = 2,
) -> str:
    """兼容旧调用：失败章节不再生成代理语言占位正文。"""
    del section_id, title, heading_level
    return ""


def _merge_failed_or_missing_sections(
    *,
    plan: WritingPlan,
    state: dict[str, Any],
    cards: list[dict[str, Any]],
    sections: dict[str, str],
    completed: dict[str, str],
    diagnostics: list[dict[str, Any]],
    rewrite,
) -> None:
    """将失败路线或漏引论文迁移到可写路线并仅重写受影响章节。"""
    diagnostic_by_id = {str(item.get("section_id") or ""): item for item in diagnostics}
    section_by_id = {section.id: section for section in plan.sections}
    surviving_routes = [
        section for section in plan.sections
        if section.id.startswith("theme_")
        and diagnostic_by_id.get(section.id, {}).get("status") not in {"evidence_limited", "fallback"}
        and completed.get(section.id, "").strip()
    ]
    if not surviving_routes:
        # 无主题路线幸存时，尝试回退到任意非主题幸存章节
        surviving_routes = [
            section for section in plan.sections
            if not section.id.startswith("theme_")
            and diagnostic_by_id.get(section.id, {}).get("status") not in {"evidence_limited", "fallback"}
            and completed.get(section.id, "").strip()
        ]
    if not surviving_routes:
        # 全线路失败兜底：若原始草稿经门禁剥离后仍可过基础校验则保留，
        # 否则沿用旧 quarantine 行为放空，避免英文碎片/零引用泄漏。
        for section in list(plan.sections):
            if section.id not in completed or not completed.get(section.id, "").strip():
                original = sections.get(section.id, "")
                if not original.strip():
                    continue
                rescued = _strip_agent_process_clauses(
                    _strip_evidence_meta_language(
                        _strip_stray_numeric_citations(original)
                    )
                )
                rescued_errors = _validate_rewritten_section(
                    rescued,
                    section.title,
                    _citation_ids(original) or [],
                    section.heading_level or 2,
                )
                # 只保留结构完整、非纯英文、至少有部分引用的草案
                fatal = [
                    err for err in rescued_errors
                    if "英文句子" in err or "缺少引用编号" in err or "章节标题" in err or "过短" in err
                ]
                if fatal:
                    continue
                completed[section.id] = rescued
                diagnostics.append({
                    "section_id": section.id,
                    "status": "original_draft_retained",
                    "attempts": diagnostic_by_id.get(section.id, {}).get("attempts", 0),
                    "retained_errors": rescued_errors,
                    "note": "所有改写均失败，原始草稿经门禁剥离后仍可过基础校验",
                })
        return

    allocation_sections = (state.get("citation_allocation_plan") or {}).get("sections") or []
    allocation_by_id = {
        str(item.get("section_id") or ""): item for item in allocation_sections
    }
    removed_ids: set[str] = set()

    for donor in list(plan.sections):
        diagnostic = diagnostic_by_id.get(donor.id, {})
        planned_ids = set(_citation_ids(sections.get(donor.id, "")))
        actual_ids = set(_citation_ids(completed.get(donor.id, "")))
        failed = diagnostic.get("status") in {"evidence_limited", "fallback"}
        missing_ids = sorted(planned_ids - actual_ids)
        if not failed and not missing_ids:
            continue
        target = max(
            surviving_routes,
            key=lambda section: _section_merge_score(donor, section),
        )
        moved_ids = sorted(planned_ids if failed else set(missing_ids))
        if not moved_ids:
            if failed:
                removed_ids.add(donor.id)
            continue

        target.supporting_paper_ids = list(dict.fromkeys([
            *target.supporting_paper_ids,
            *moved_ids,
        ]))
        recovery = _citation_recovery_paragraph(moved_ids, cards)
        if not recovery:
            continue
        base = completed.get(target.id) or sections.get(target.id, "")
        sections[target.id] = base.rstrip() + "\n\n" + recovery

        donor_allocation = allocation_by_id.get(donor.id)
        target_allocation = allocation_by_id.get(target.id)
        if donor_allocation is not None:
            donor_allocation["paper_ids"] = [
                item for item in donor_allocation.get("paper_ids") or []
                if str(item) not in set(moved_ids)
            ]
        if target_allocation is not None:
            target_allocation["paper_ids"] = list(dict.fromkeys([
                *[str(item) for item in target_allocation.get("paper_ids") or []],
                *moved_ids,
            ]))

        _, rewritten, target_diagnostic = rewrite(target)
        if rewritten.strip() and target_diagnostic.get("status") not in {"evidence_limited", "fallback"}:
            completed[target.id] = rewritten
            diagnostics.append({
                **target_diagnostic,
                "status": "success_after_route_merge",
                "merged_from": donor.id,
                "reassigned_paper_ids": moved_ids,
            })
            if failed:
                removed_ids.add(donor.id)
                completed.pop(donor.id, None)

    if removed_ids:
        plan.sections = [section for section in plan.sections if section.id not in removed_ids]
        if allocation_sections:
            state["citation_allocation_plan"]["sections"] = [
                item for item in allocation_sections
                if str(item.get("section_id") or "") not in removed_ids
            ]


def _section_merge_score(donor, target) -> int:
    def tokens(value: str) -> set[str]:
        value = str(value or "").lower()
        return set(re.findall(r"[a-z][a-z0-9_-]{2,}|[\u4e00-\u9fff]{2}", value))

    donor_tokens = tokens(f"{donor.title} {donor.purpose}")
    target_tokens = tokens(f"{target.title} {target.purpose}")
    return len(donor_tokens & target_tokens) - len(target.supporting_paper_ids) // 10


def _citation_recovery_paragraph(
    paper_ids: list[str],
    cards: list[dict[str, Any]],
) -> str:
    cards_by_id = {str(card.get("paper_id") or ""): card for card in cards}
    sentences: list[str] = []
    for paper_id in paper_ids:
        card = cards_by_id.get(paper_id) or {}
        claim = next((
            str(item.get("claim") or item.get("text") or "").strip()
            for field in ("research_problem", "method", "results", "contributions")
            for item in (card.get("field_claims") or {}).get(field) or []
            if isinstance(item, dict)
            and item.get("explicitly_reported", True)
            and str(item.get("claim") or item.get("text") or "").strip()
        ), "")
        if claim:
            claim = _neutralize_evidence_self_reference(claim)
            sentences.append(f"{claim.rstrip('。！？.!?')}[{paper_id}]。")
    return "".join(sentences)


def _neutralize_evidence_self_reference(text: str) -> str:
    """把从论文证据字段复制的作者自称改为有归属的第三人称。"""
    return str(text or "").replace("本研究", "该研究").replace("本文", "该研究")


def _render_claim_constraints(plan_item: dict[str, Any] | None) -> str:
    """将 claim plan 渲染为 writer 不可绕过的约束文本。"""
    if not plan_item:
        return ""
    claims = plan_item.get("claims") or []
    if not claims:
        return ""

    lines = ["【授权主张清单——只能写以下主张，不能创造新的事实性主张】"]
    abstract_only_papers: set[str] = set()
    for i, claim in enumerate(claims, 1):
        level = claim.get("support_level", "single")
        lang = claim.get("allowed_language", "")
        eids = ", ".join(claim.get("evidence_ids", [])[:5])
        entry = (
            f"  C{i}. [{level.upper()}] {claim['claim_text']}\n"
            f"      证据ID: {eids}\n"
            f"      允许措辞强度: {lang}"
        )
        if claim.get("evidence_access_limit") == "abstract_only":
            entry += "\n      ⚠ 摘要级证据：只能泛泛提及，禁止提取具体事实、数值或结论"
            # evidence_id 格式为 {paper_id}:eNNN，paper_id 自身含冒号，
            # 必须从最后一个冒号切分才能还原真实 paper_id。
            abstract_only_papers.update(
                str(eid).rsplit(":", 1)[0]
                for eid in claim.get("evidence_ids", [])
                if ":" in str(eid)
            )
        lines.append(entry)
    if abstract_only_papers:
        lines.append(
            "  【摘要级证据引用限制】论文 "
            + "、".join(sorted(abstract_only_papers))
            + " 仅有摘要级证据：引用它们时只能作背景性泛泛提及，"
            "不得从其提取具体方法细节、实验结果或性能数值。"
        )
    lines.append("  --- 以上清单外的任何事实性主张将被视为未经授权 ---")
    return "\n".join(lines)


def _section_rewrite_prompt(**kwargs) -> str:
    from app.prompt.writing.section import _section_rewrite_prompt as build_prompt
    return build_prompt(**kwargs)


def _english_residue_repair_prompt(
    *,
    text: str,
    title: str,
    heading_level: int,
    required_ids: list[str],
    english_sentences: list[str],
) -> str:
    return f"""你是中文学术正文的局部校订器。下面章节的结构、事实和引用已经通过，
现在只处理机器检测到的英文残留。

必须处理的英文片段：
{json.dumps(english_sentences[:10], ensure_ascii=False)}

硬性要求：
1. 完整输出修复后的章节，第一行必须是“{_heading(title, heading_level)}”。
2. 把上述完整英文句子忠实改写为中文；模型名、缩写、数据集名可以保留英文。
3. 不改动其他中文事实，不增加、删除或重新解释主张。
4. 以下引用编号必须全部原样保留，不能新增、删除或替换：
{json.dumps(required_ids, ensure_ascii=False)}
5. 不输出解释、修改说明、代码块或参考文献表。

待修复章节：
{text}
"""


def _split_planned_sections(
    text: str,
    plan: WritingPlan,
) -> dict[str, str]:
    matches = list(re.finditer(r"^(#{2,4})\s+(.+?)\s*$", text or "", re.M))
    by_title: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        by_title[match.group(2).strip()] = text[match.start():end].strip()
    return {
        section.id: by_title[section.title]
        for section in plan.sections
        if section.title in by_title
    }


def _citation_ids(text: str) -> list[str]:
    return extract_normalized_citation_ids(text)


def _clean_section_response(
    text: str,
    title: str,
    heading_level: int = 2,
) -> str:
    rendered = str(text or "").strip()
    rendered = re.sub(r"^```(?:markdown)?\s*", "", rendered, flags=re.I)
    rendered = re.sub(r"\s*```$", "", rendered)
    expected = _heading(title, heading_level)
    if expected in rendered and not rendered.startswith(expected):
        rendered = rendered[rendered.index(expected):]
    # 确定性拆散引用堆砌后再进入校验：模型输出的连续小组引用
    # （如 [p1, p2, p3][p4, p5]）直接修复，不再消耗重写轮次。
    from app.core.citation_density import break_citation_dumps

    rendered = break_citation_dumps(rendered)
    return rendered.strip()


def _validate_rewritten_section(
    text: str,
    title: str,
    required_ids: list[str],
    heading_level: int = 2,
) -> list[str]:
    from app.core.citation_density import detect_citation_dumps
    from app.deliverables.few_shot_blueprints import detect_blueprint_leakage

    errors: list[str] = []
    headings = re.findall(r"^(#{2,4})\s+(.+?)\s*$", text or "", re.M)
    if headings != [("#" * heading_level, title)]:
        errors.append("章节标题不唯一或不匹配")
    actual_ids = _citation_ids(text)
    missing_ids = [
        paper_id for paper_id in required_ids if paper_id not in set(actual_ids)
    ]
    extra_ids = [
        paper_id for paper_id in actual_ids if paper_id not in set(required_ids)
    ]
    if missing_ids:
        errors.append(
            "缺少引用编号：" + json.dumps(missing_ids, ensure_ascii=False)
        )
    if extra_ids:
        errors.append(
            "出现未授权引用编号：" + json.dumps(extra_ids, ensure_ascii=False)
        )
    dumps = detect_citation_dumps(text, max_per_group=3)
    if dumps:
        errors.append(f"单处引用堆砌超过3篇（检测到 {len(dumps)} 处）")
    english_sentences = _english_sentences(text)
    if english_sentences:
        errors.append(
            "仍含完整英文句子："
            + json.dumps(english_sentences[:3], ensure_ascii=False)
        )
    if re.search(r"论文明确报告|从其他纳入证据看", text or ""):
        errors.append("仍含机械证据罗列句式")
    if detect_blueprint_leakage(text):
        errors.append("泄漏了少样本占位内容或示例引用")
    if _EDITORIAL_LEAKAGE_RE.search(text or ""):
        errors.append("泄漏了编辑提示或修改说明")
    if _AGENT_PROCESS_LANGUAGE_RE.search(text or ""):
        errors.append("泄漏了检索、证据可用性或代理运行语言")
    if _incomplete_section_fragments(text):
        errors.append("章节末尾存在疑似截断句")
    token_fragments = detect_token_only_fragments(text)
    if token_fragments:
        errors.append(
            "包含缺少主体或谓词的词元碎片："
            + json.dumps(token_fragments[:3], ensure_ascii=False)
        )
    if len(re.sub(r"^#{2,4}[^\n]*", "", text or "").strip()) < 20:
        errors.append("章节正文过短")
    return errors


def _section_candidate_score(
    text: str,
    title: str,
    required_ids: list[str],
    heading_level: int = 2,
) -> float:
    from app.core.citation_density import detect_citation_dumps
    from app.deliverables.few_shot_blueprints import detect_blueprint_leakage

    score = min(len(str(text or "")), 1200) / 1200
    headings = re.findall(r"^(#{2,4})\s+(.+?)\s*$", text or "", re.M)
    score += 10 if headings == [("#" * heading_level, title)] else -20
    actual = set(_citation_ids(text))
    required = set(required_ids)
    score += 2 * len(actual & required)
    score -= 4 * len(required - actual)
    score -= 8 * len(actual - required)
    dumps = detect_citation_dumps(text, max_per_group=3)
    score -= 10 * len(dumps)
    score -= 20 * len(_english_sentences(text))
    score -= 30 * len(detect_blueprint_leakage(text))
    score -= 30 if _EDITORIAL_LEAKAGE_RE.search(text or "") else 0
    score -= 30 if _AGENT_PROCESS_LANGUAGE_RE.search(text or "") else 0
    score -= 30 * len(_incomplete_section_fragments(text))
    score -= 30 * len(detect_token_only_fragments(text))
    if re.search(r"论文明确报告|从其他纳入证据看", text or ""):
        score -= 10
    return score


def _is_safe_partial_section(
    text: str,
    title: str,
    required_ids: list[str],
    heading_level: int = 2,
    allow_english: bool = False,
) -> bool:
    from app.deliverables.few_shot_blueprints import detect_blueprint_leakage

    if (
        not text
        or (_english_sentences(text) and not allow_english)
        or detect_blueprint_leakage(text)
        or _EDITORIAL_LEAKAGE_RE.search(text)
        or _AGENT_PROCESS_LANGUAGE_RE.search(text)
        or _incomplete_section_fragments(text)
        or detect_token_only_fragments(text)
    ):
        return False
    if re.findall(r"^(#{2,4})\s+(.+?)\s*$", text, re.M) != [
        ("#" * heading_level, title)
    ]:
        return False
    actual_ids = set(_citation_ids(text))
    required = set(required_ids)
    if actual_ids - required:
        return False
    if required:
        # 旧逻辑只检查“没有额外引用”，即便 required_ids 全部缺失也会放行。
        # 安全部分章节至少保留 80% 的计划引用，避免一节看似可读却把引用
        # 覆盖量从 40 篇静默压缩到个位数。
        from math import ceil

        minimum_coverage = max(1, ceil(len(required) * 0.8))
        if len(actual_ids & required) < minimum_coverage:
            return False
    if re.search(r"论文明确报告|从其他纳入证据看", text):
        return False
    return len(re.sub(r"^#{2,4}[^\n]*", "", text).strip()) >= 20


def _only_english_residue(errors: list[str]) -> bool:
    relevant = [
        error for error in errors
        if not error.startswith("英文残留局部修复失败：")
    ]
    return bool(relevant) and all(
        error.startswith("仍含完整英文句子") for error in relevant
    )


def _record_writer_diagnostic(
    state: dict[str, Any],
    plan: WritingPlan,
    *,
    strategy: str,
    validation: dict[str, Any],
) -> None:
    state.setdefault("writer_diagnostics", []).append({
        "deliverable_type": plan.deliverable_type.value,
        "strategy": strategy,
        "valid": bool(validation.get("valid")),
        "errors": list(validation.get("errors") or []),
        "metrics": dict(validation.get("metrics") or {}),
    })


_NUMERIC_CITATION_GROUP_RE = re.compile(
    r"\[(?:\s*\d+\s*[,，、;；\s]*)+\]"
    r"|〔(?:\s*\d+\s*[,，、;；\s]*)+\〕"
)


def _strip_stray_numeric_citations(text: str) -> str:
    """删除模型误写的纯数字引用。

    内部写作协议只接受 paper_id（如 ``[arxiv:2407.14744]``）；纯数字
    引用无法映射到任何论文，只会被总门禁判为“未授权的论文ID”。模型
    在逐节改写时偶尔把证据列表顺序误写成编号，这里在门禁前统一清除。
    """
    if not text:
        return text
    return _NUMERIC_CITATION_GROUP_RE.sub("", str(text))


_SENTENCE_BOUNDARY_RE = re.compile(r"[。！？!?；;\n]")


def _strip_agent_process_clauses(text: str) -> str:
    """删除章节候选中的门禁语言小句（“证据不足”等套话）。

    总门禁要求全文零出现 ``_AGENT_PROCESS_LANGUAGE_RE``。逐节改写时模型
    常以“现有证据尚不足以说明哪种建模策略普遍占优”这类自然措辞结尾，
    重试反馈也压不掉。这里在校验前确定性清除整句并清理残留标点——
    只删命中片段会留下无主语的残句，因此把匹配位置扩展到前后句界。
    """
    if not text:
        return text
    rendered = str(text)
    parts: list[str] = []
    last = 0
    for m in _AGENT_PROCESS_LANGUAGE_RE.finditer(rendered):
        # 从匹配点向前找上一句界（含“，然而，”这类引导语一起切掉）
        start = m.start()
        for pos in range(m.start() - 1, last - 1, -1):
            if rendered[pos] in "。！？!?；;\n":
                start = pos + 1
                break
        # 向后切到本句结束
        tail = _SENTENCE_BOUNDARY_RE.search(rendered, m.end())
        end = tail.end() if tail else len(rendered)
        parts.append(rendered[last:start])
        last = end
    parts.append(rendered[last:])
    cleaned = "".join(parts)
    cleaned = re.sub(r"[，,]{2,}", "，", cleaned)
    cleaned = re.sub(r"[。]{2,}", "。", cleaned)
    cleaned = re.sub(r"[，,]\s*[。]|[。]\s*[，,]", "。", cleaned)
    cleaned = re.sub(r"[^\S\n]{2,}", " ", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned


def _normalize_evidence_citations(text: str, cards: list[dict[str, Any]]) -> str:
    """把模型误用的 evidence_id 引用确定性还原为所属 paper_id。"""
    evidence_to_paper: dict[str, str] = {}
    for card in cards:
        paper_id = str(card.get("paper_id") or "")
        # 证据卡片可能来自 PDF/摘要抽取，只有 evidence_spans 而没有
        # 结构化 claims。两者都是同一篇论文的证据授权，不能因为缺少
        # claims 镜像就把模型正确引用的 ``paper_id:eNNN`` 判成越权引用。
        for span in card.get("evidence_spans") or []:
            if isinstance(span, dict):
                evidence_id = str(span.get("evidence_id") or "")
                if paper_id and evidence_id:
                    evidence_to_paper[evidence_id] = paper_id
        for claim in card.get("claims") or []:
            evidence_id = str(claim.get("evidence_id") or "")
            if paper_id and evidence_id:
                evidence_to_paper[evidence_id] = paper_id
    rendered = str(text or "")
    for evidence_id, paper_id in sorted(
        evidence_to_paper.items(), key=lambda item: len(item[0]), reverse=True
    ):
        rendered = rendered.replace(f"[{evidence_id}]", f"[{paper_id}]")
    return normalize_citation_syntax(
        rendered,
        [str(card.get("paper_id") or "") for card in cards],
    )


def _citation_target_met(text: str, plan: WritingPlan) -> bool:
    target = int(plan.citation_policy.get("minimum_unique_references") or 0)
    if target <= 0:
        return True
    return len(set(_citation_ids(text))) >= target


def _style_guidance(plan: WritingPlan) -> str:
    style = plan.style_constraints or {}
    conservative = bool(style.get("conservative_evidence_mode"))
    reason = str(style.get("conservative_evidence_reason") or "").strip()
    guidance = [
        f"- conservative_evidence_mode: {str(conservative).lower()}",
    ]
    if reason:
        guidance.append(f"- conservative_evidence_reason: {reason}")
    if conservative:
        guidance.append(
            "- 仅使用收缩性表述：部分研究、已有证据显示、代表性研究、尚可支持的趋势。"
        )
        guidance.append(
            "- 禁止把单篇或少数论文扩写为领域整体结论；路线不足时优先压缩为更少的综合段。"
        )
    return "\n".join(guidance)


def _allocated_paper_ids(state: dict[str, Any]) -> list[str]:
    """按计划顺序返回去重后的 paper_id，兼容旧版 paper_indices。"""
    result: list[str] = []
    ranked = state.get("ranked_papers") or state.get("paper_cards") or []
    index_to_id = {
        index: str(paper.get("paper_id") or "")
        for index, paper in enumerate(ranked, start=1)
    }
    for section in (state.get("citation_allocation_plan") or {}).get("sections") or []:
        paper_ids = [str(item) for item in section.get("paper_ids") or []]
        paper_ids.extend(
            index_to_id.get(index, "")
            for index in section.get("paper_indices") or []
            if isinstance(index, int)
        )
        for paper_id in paper_ids:
            if paper_id and paper_id not in result:
                result.append(paper_id)
    return result


def _allocation_by_section(
    plan: WritingPlan,
    state: dict[str, Any],
    cards: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """把引用计划解析为 WritingSection.id -> paper_ids。"""
    available_ids = {str(card.get("paper_id") or "") for card in cards}
    ranked = state.get("ranked_papers") or state.get("paper_cards") or []
    index_to_id = {
        index: str(paper.get("paper_id") or "")
        for index, paper in enumerate(ranked, start=1)
    }
    section_by_title = {section.title: section for section in plan.sections}
    section_by_id = {section.id: section for section in plan.sections}
    allocations: dict[str, list[str]] = {section.id: [] for section in plan.sections}
    for raw in (state.get("citation_allocation_plan") or {}).get("sections") or []:
        section = section_by_id.get(str(raw.get("section_id") or ""))
        if section is None:
            section = section_by_title.get(str(raw.get("section") or ""))
        if section is None:
            continue
        allowed = set(section.supporting_paper_ids) & available_ids
        raw_ids = [str(item) for item in raw.get("paper_ids") or []]
        raw_ids.extend(
            index_to_id.get(index, "")
            for index in raw.get("paper_indices") or []
            if isinstance(index, int)
        )
        for paper_id in raw_ids:
            if (
                paper_id
                and paper_id in allowed
                and paper_id not in allocations[section.id]
            ):
                allocations[section.id].append(paper_id)
    return allocations


def _ensure_citation_coverage(
    text: str,
    plan: WritingPlan,
    cards: list[dict[str, Any]],
) -> str:
    """不为满足数量要求追加脱离章节语境的引用填充句。

    引用覆盖不足交给引用验证和最终质量门禁处理，避免用机械句式把
    未综合的论文伪装成正文证据。
    """
    return text
