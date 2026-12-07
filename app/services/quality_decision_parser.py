"""质量决策选项词表、澄清问句构造与用户回复解析（同源定义）。

从 ``app/services/research_conversation_service.py`` 提取出来，使问句措辞与
回复解析判据集中在同一高内聚模块，不依赖会话数据库或 LLM 服务。
"""

from __future__ import annotations

import re
from typing import Any

from app.agent.quality_recovery_policy import (
    concrete_quality_input,
    forbidden_quality_actions,
)

# 质量决策问句的选项词表：问句措辞与解析判据同源。
# WHY: 问句曾提供"基于现有证据保守重写"，但解析器里 force_generate 的宽口径
# 正则 基于(?:当前|现有).{0,12}(?:…|写) 排在前面先命中，系统等于提供了一个自己
# 解析不了的选项——保守重写实际跑了完整 LLM 重写，支持率反而从 47.1% 掉到
# 36.1%。词表的遍历顺序即解析优先级，保守重写必须排在 force_generate 之前。
QUALITY_DECISION_OPTIONS: dict[str, tuple[str, str, str]] = {
    # option_id: (action, 问句中的选项原文, 命中该选项的判据)
    "stop": ("stop", "结束本次任务", r"结束本次任务|结束任务"),
    "conservative_rewrite": (
        "regenerate_existing",
        "基于现有证据保守重写",
        r"保守重写|重新保守生成|保守生成",
    ),
    "accept_available": ("accept_available", "接受当前篇数", r"接受当前篇数"),
    "expand_time_range": ("expand_time_range", "扩大时间范围", r"扩大时间范围"),
    # WHY: 只兼容旧会话已展示的选项；检索并无“排除预印本”的开关，
    # 新问句不再声称此选项能扩大可用文献类型。
    "include_more_types": (
        "include_more_types",
        "纳入更多文献类型",
        r"纳入更多文献类型",
    ),
    "broaden_scope": ("broaden_scope", "放宽主题范围", r"放宽主题范围"),
    "retry_search": ("retry_search", "补充检索", r"补充检索"),
    "keep_searching": ("retry_search", "保持条件继续检索", r"保持条件继续检索"),
    "repair_taxonomy": ("repair_taxonomy", "自动重新分类", r"自动重新分类"),
    "best_effort_draft": (
        "force_generate",
        "直接基于现有证据生成最佳可用草稿",
        r"直接基于现有证据生成最佳可用草稿",
    ),
}

# WHY: 遍历顺序直接决定匹配优先级；调整顺序会导致保守重写被宽口径草稿正则吞掉。
QUALITY_DECISION_ORDER: tuple[str, ...] = (
    "stop",
    "conservative_rewrite",
    "accept_available",
    "expand_time_range",
    "include_more_types",
    "repair_taxonomy",
    "broaden_scope",
    "retry_search",
    "keep_searching",
    "best_effort_draft",
)

_CHINESE_YEAR_DIGITS: dict[str, int] = {
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def quality_option_label(option_id: str) -> str:
    """取问句中使用的选项原文，使问句与解析器不可能各说各话。"""
    return QUALITY_DECISION_OPTIONS[option_id][1]


def extract_years(text: str) -> int:
    """从答复中抽取期望的时间跨度；未给出时沿用既有默认 5 年。"""
    number = re.search(r"近\s*(\d{1,2})\s*年", text)
    if number:
        return int(number.group(1))
    char = re.search(r"近\s*([四五六七八九十])\s*年", text)
    if char:
        return _CHINESE_YEAR_DIGITS.get(char.group(1), 5)
    return 5


def extract_paper_count(text: str) -> int | None:
    """从答复中抽取用户明确写出的篇数。"""
    number = re.search(r"(\d{1,3})\s*篇", text)
    return int(number.group(1)) if number else None


def parse_quality_decision(
    answer: str,
    clarification: dict[str, Any],
) -> dict[str, Any] | None:
    """将用户对质量决策问句的回复解析为可执行动作字典，无法映射返回 ``None``。"""
    text = str(answer or "").strip().lower()
    # 先剔除否定式表达（“不要取消”“别停止”），避免被误判为停止指令；
    # “不想做”“不做了”等独立停止短语不受影响。
    text = re.sub(
        r"(?:不要|不想|先别|别|不能|不可|无需|不用)(?:取消任务|取消|停止|结束|终止)",
        "",
        text,
    )
    post_generation = clarification.get("phase") == "post_generation"
    has_count_issue = any(
        issue.get("code")
        in {
            "minimum_references_not_met",
            "minimum_cited_references_not_met",
        }
        for issue in clarification.get("blocking_issues") or []
    )
    # 问句原样选项优先于自由文本模式：系统提供的每个选项都必须能被解析，
    # 否则会反复追问，或落到语义相反的分支（保守重写 → 强制重新生成）。
    for option_id in QUALITY_DECISION_ORDER:
        action, _label, pattern = QUALITY_DECISION_OPTIONS[option_id]
        if not re.search(pattern, text):
            continue
        if option_id == "stop":
            return {"action": "stop"}
        if option_id == "conservative_rewrite":
            if not post_generation:
                continue
            return {
                "action": action,
                "available": clarification.get("available"),
            }
        if option_id == "accept_available":
            # 无篇数类阻断时"接受当前篇数"就是"照现状生成"，沿用既有语义。
            if not has_count_issue:
                return {"action": "force_generate"}
            return {
                "action": action,
                "available": (
                    extract_paper_count(text) or clarification.get("available")
                ),
            }
        if option_id == "expand_time_range":
            return {"action": action, "years": extract_years(text)}
        return {"action": action}
    if re.search(r"结束|停止|不做了|取消任务|取消|不想做", text):
        return {"action": "stop"}
    # 保守重写必须排在 force_generate 之前：后者的宽口径正则
    # 基于(?:当前|现有).{0,12}(?:…|写) 会吞掉"基于现有证据保守重写"。
    if post_generation and re.search(
        r"保守重写|重新保守生成|保守生成|重新生成|重新写|重写", text
    ):
        return {
            "action": "regenerate_existing",
            "available": clarification.get("available"),
        }
    if re.search(
        r"直接生成|立即生成|就此生成|按(?:当前|现有).{0,8}生成|生成(?:当前|现有).{0,8}(?:正文|草稿|结果)"
        # 宽口径的"直接…"句式：用户常答"直接基于现有证据生成最佳可用草稿"，
        # "直接"与"生成/草稿"之间隔了其他词，逐字模式匹配不上导致反复追问。
        r"|直接.{0,12}(?:生成|草稿|输出|写)"
        r"|基于(?:当前|现有).{0,12}(?:生成|草稿|输出|写)"
        r"|(?:当前|现有).{0,6}最佳.{0,6}(?:草稿|版本|结果)"
        r"|最佳(?:可用)?草稿"
        # blocked 会话提供的短动作也必须被当作交付策略。限定“草稿”可避免
        # 把普通的“生成研究现状”误识别为绕过门禁。
        r"|(?:强制)?生成.{0,6}(?:可用)?草稿",
        text,
    ):
        return {"action": "force_generate"}
    # 特异性高的意图优先匹配，避免 "接受/继续生成" 等宽泛模式覆盖具体意图
    if re.search(
        r"近\s*[四五六七八九十\d]+\s*年|扩大.*年|扩大.*时间|放宽.*时间|更长.*时间",
        text,
    ):
        return {"action": "expand_time_range", "years": extract_years(text)}
    if re.search(r"预印本|会议论文|更多文献类型|更多类型", text):
        return {"action": "include_more_types"}
    if re.search(r"重新分类|修复分类|排除.*低相关|删除.*兜底|处理.*其他", text):
        return {"action": "repair_taxonomy"}
    if re.search(r"放宽.*(?:主题|范围)|扩大.*(?:主题|范围)|相邻领域|交叉领域", text):
        return {"action": "broaden_scope"}
    if re.search(
        r"补充检索|补充搜索|继续检索|继续搜索|保持.*条件|不要改变.*范围|再找", text
    ):
        return {"action": "retry_search"}
    if re.search(r"接受|就按|按当前|当前篇数|少于|降低.*篇|继续生成", text):
        if not has_count_issue:
            return {"action": "force_generate"}
        return {
            "action": "accept_available",
            "available": (
                extract_paper_count(text) or clarification.get("available")
            ),
        }
    return None


def build_quality_clarification(
    result: dict[str, Any],
    original_query: str = "",
    state: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """依据质量门禁阻断信息生成结构化质量决策追问；无需追问时返回 ``None``。"""
    gate = result.get("quality_gate") or {}
    if gate.get("passed") is not False:
        return None
    # 只有明确获准发布的 best-effort 草稿才进入 partial 终态；普通失败
    # 草稿仍处于隔离区，必须进入质量决策流程，不能被当作可展示结果。
    if gate.get("draft_released") is True:
        return None
    issues = gate.get("blocking_issues") or []
    issue_codes = {str(issue.get("code") or "") for issue in issues}
    if "deliverable_generation_failed" in issue_codes:
        # WHY: 运行时编程错误无法通过检索、重写或重验改善。让它进入质量
        # 恢复会重复执行同一故障并耗尽任务预算；保留原始技术错误终态，
        # 修复部署后由下一次研究请求使用全新的任务预算重新执行。
        return None
    phase = str(gate.get("phase") or "post_generation")
    count_issue = next(
        (
            issue
            for issue in issues
            if issue.get("code")
            in {
                "minimum_references_not_met",
                "minimum_planned_references_not_met",
                "minimum_cited_references_not_met",
            }
        ),
        None,
    )
    requested = int(
        (count_issue or {}).get("requested")
        # WHY: 阻断列表缺少数量项时不得显示 requested=0；回退到权威需求
        # （readiness/研究状态/结果保留的 required_reference_count），确保
        # 用户始终看到真实的篇数要求（如 40），而不是被清空的 0。
        or (result.get("generation_readiness") or {}).get(
            "requested_minimum_references"
        )
        or (result.get("research_state") or {}).get("required_reference_count")
        or result.get("required_reference_count")
        or 0
    )
    # WHY: 0 是已核验的有效计数，不能用 or 回退成原始卡片数。
    available = next(
        (
            int(value)
            for value in (
                (count_issue or {}).get("available"),
                (count_issue or {}).get("actual"),
                (result.get("generation_readiness") or {}).get(
                    "usable_reference_count"
                ),
                len(result.get("paper_cards") or []),
            )
            if value is not None
        ),
        0,
    )
    evidence_pool_available = len(result.get("paper_cards") or [])
    if (
        count_issue
        and phase == "post_generation"
        and evidence_pool_available >= requested
    ):
        question = (
            f"现有证据池包含 {evidence_pool_available} 篇论文，但正文当前只有效引用了 {available} 篇，"
            f"未达到至少 {requested} 篇的要求。你希望{quality_option_label('conservative_rewrite')}、"
            f"{quality_option_label('retry_search')}，还是{quality_option_label('stop')}？"
        )
    elif count_issue:
        question = (
            f"当前只核验到 {available} 篇可用论文，未达到至少 {requested} 篇的要求。"
            f"你希望{quality_option_label('accept_available')}、"
            f"{quality_option_label('expand_time_range')}、"
            f"{quality_option_label('broaden_scope')}，"
            f"还是{quality_option_label('keep_searching')}？"
        )
    elif issue_codes & {"fallback_theme_present", "taxonomy_not_ready"}:
        question = (
            "当前论文数量已经足够，但动态分类仍包含兜底或单篇碎片主题。"
            f"你可以{quality_option_label('best_effort_draft')}，也可以"
            f"{quality_option_label('repair_taxonomy')}、"
            f"{quality_option_label('retry_search')}、"
            f"{quality_option_label('broaden_scope')}或{quality_option_label('stop')}。"
        )
    elif phase == "pre_generation":
        # WHY: 写作前被阻断（授权/重点缺口等）不等于检查点缺失。只有
        # _resume_checkpoint 的真实读取/还原失败才报告检查点不可恢复；这里
        # 只陈述当前证据未达写作前提，并给出能推进任务的真实选项。
        question = (
            "当前证据尚未满足写作前的硬性要求，未通过核验的内容不会交付。"
            f"你可以{quality_option_label('best_effort_draft')}、"
            f"{quality_option_label('retry_search')}，"
            f"或{quality_option_label('stop')}。"
        )
    else:
        # WHY: 普通门禁失败不得推断检查点缺失。草稿确已隔离（未发布），
        # 如实说明并给出修复/最佳努力/停止的真实选项。
        question = (
            "未通过验证的草稿已被隔离，不会作为正式结果交付。"
            f"你可以{quality_option_label('conservative_rewrite')}、"
            f"{quality_option_label('best_effort_draft')}，"
            f"或{quality_option_label('stop')}。"
        )
    policy_state = {
        **(state or {}),
        **((state or {}).get("editable_research_state") or {}),
        **(result.get("research_state") or {}),
    }
    denied = forbidden_quality_actions(policy_state, original_query)
    options = None
    if denied:
        # 展示与执行共用授权判断；旧 gate 的自由文本选项不能绕过过滤。
        options = [
            label
            for action, label, _ in QUALITY_DECISION_OPTIONS.values()
            if action not in denied
            and action
            in {"accept_available", "expand_time_range", "broaden_scope", "stop"}
        ]
        options = list(dict.fromkeys(options))
        missing = concrete_quality_input(issues)
        question = (
            f"当前可用证据 {available}/{requested}，未满足交付要求。"
            + (f"继续需要：{missing}。" if missing else "当前要求保持不变。")
        )
        if not missing:
            question += "可执行的恢复将先在原约束和预算内进行。"
    return {
        "kind": "quality_decision",
        "slot": "quality_decision",
        "phase": phase,
        "question": question,
        "requested": requested,
        "available": available,
        "evidence_pool_available": evidence_pool_available,
        "blocking_issues": issues,
        "recovery_options": (
            options if options is not None else gate.get("recovery_options") or []
        ),
        "turn_count": 1,
        "recovery_attempts": 0,
        "resume_from": (
            "generation_readiness"
            if phase == "pre_generation"
            else "post_generation_repair"
        ),
    }


__all__ = [
    "QUALITY_DECISION_OPTIONS",
    "QUALITY_DECISION_ORDER",
    "build_quality_clarification",
    "extract_paper_count",
    "extract_years",
    "parse_quality_decision",
    "quality_option_label",
]
