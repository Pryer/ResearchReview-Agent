"""LLM 语义重排阶段。

规则粗排之后的批量语义打分：候选配额（含中文来源保底）、分批调用、
高置信语义排除、reserve 回填、全局排序与路线配额选择。
与纯词法打分（rank_papers / paper_matching）分离，便于独立测试与
未来替换重排策略。
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

from app.core.config import get_settings
from app.core.logger import get_logger
from app.prompt.paper_screening import build_paper_screening_prompt
from app.schemas.retrieval_schema import fingerprint
from app.tools.paper_matching import term_matches_haystack
from app.tools.screening_context import SCREENING_CONTEXT_VERSION, select_abstract_context

logger = get_logger(__name__)

# WHY: 这个决策值同时被生产端（下方 reserve 回填）与消费端（证据角色映射、
# 交付物引用要求门禁）比较。字面量分散时任何一处改动都会让门禁静默失效——
# 未经 LLM 语义确认的论文会重新冒充达标证据，因此固定为单一常量。
RULE_SCREENED_RESERVE = "rule_screened_reserve"


def _safe_int(value: Any, default: int = 0) -> int:
    """安全的整数转换 helper，防止 TypeError/ValueError 导致的运行时异常。"""
    if value is None:
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    """安全的浮点转换 helper；LLM 返回 null/非数值时退回默认值。

    dict.get(key, default) 只在键缺失时给默认值，键存在但值为 null 仍会
    返回 None，float(None) 会 TypeError 并炸掉整个重排阶段。
    """
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def concept_coverage(
    criteria: Sequence[Dict[str, Any]],
    haystack: str,
    title: str,
    language: str = "",
) -> float:
    """计算协议条件的覆盖率；仅用于软评分。"""
    matched = 0
    total = 0
    for criterion in criteria or []:
        if not isinstance(criterion, dict):
            continue
        language_terms = criterion.get(f"terms_{language}") if language in {"zh", "en"} else None
        terms = language_terms or criterion.get("terms") or []
        terms = [str(term) for term in terms if str(term).strip()]
        if not terms:
            continue
        total += 1
        if any(term_matches_haystack(term, haystack) for term in terms):
            matched += 1
    return matched / total if total else 0.0


def best_protocol_route(
    paper: Dict[str, Any],
    screening_protocol: Dict[str, Any] | None,
) -> tuple[str | None, float]:
    haystack = " ".join([
        str(paper.get("title") or ""), str(paper.get("abstract") or ""),
        str(paper.get("venue") or ""),
    ]).lower()
    best_id: str | None = None
    best_score = 0.0
    for route in (screening_protocol or {}).get("routes") or []:
        if not isinstance(route, dict):
            continue
        terms = [str(term) for term in route.get("terms") or [] if str(term).strip()]
        if not terms:
            terms = [
                str(term)
                for key in ("terms_zh", "terms_en")
                for term in route.get(key) or []
                if str(term).strip()
            ]
        coverage = sum(term_matches_haystack(term, haystack) for term in terms) / max(1, len(terms))
        score = coverage * float(route.get("weight") or 1.0)
        if score > best_score:
            best_id = str(route.get("route_id") or route.get("label") or "") or None
            best_score = score
    return best_id, best_score


def _screening_paper_key(paper: Dict[str, Any]) -> str:
    """加深筛选时判定"已送 LLM"的稳定键。

    ``candidates`` 与 ``papers`` 共享同一批 dict 对象（切片不复制），因此
    缺 ``paper_id`` 时用对象标识兜底同样可靠。
    """
    return str(paper.get("paper_id") or "") or f"obj:{id(paper)}"


def _next_unscreened_papers(
    papers: Sequence[Dict[str, Any]],
    screened_keys: set[str],
    limit: int,
) -> list[Dict[str, Any]]:
    """按规则分顺序取出尚未送 LLM 打分的下一批论文。"""
    picked: list[Dict[str, Any]] = []
    for paper in papers:
        if len(picked) >= limit:
            break
        key = _screening_paper_key(paper)
        if key in screened_keys:
            continue
        picked.append(paper)
    return picked


def llm_rerank_papers(
    papers,
    topic: str,
    scope: Dict[str, Any] | None = None,
    llm: Any = None,
    top_k: int = 20,
    research_mode: str = "",
    screening_protocol: Dict[str, Any] | None = None,
    rerank_diagnostics: Dict[str, Any] | None = None,
    minimum_required: int = 0,
    cnki_quota: int | None = None,
    candidate_min: int | None = None,
    candidate_max: int | None = None,
    batch_size: int | None = None,
    required_conditions: Sequence[Dict[str, Any]] | None = None,
    screening_cache: Dict[str, Dict[str, Any]] | None = None,
    cache_namespace: str = "",
    should_cancel=None,
    strict_provider_errors: bool = False,
    stop_when_sufficient: bool = False,
):
    """两段式 LLM 语义重排：对规则粗排后的候选集进行全局 LLM 打分后排序。

    修复：每批不做批内 Top-K 截断，每篇都打分后做全局排序再取 top_k。
    """
    if not llm or not papers:
        return papers[:top_k]

    settings = get_settings()
    cnki_quota = max(0, int(
        settings.rerank_cnki_quota if cnki_quota is None else cnki_quota
    ))
    candidate_min = max(1, int(
        settings.rerank_candidate_min if candidate_min is None else candidate_min
    ))
    candidate_max = max(candidate_min, int(
        settings.rerank_candidate_max if candidate_max is None else candidate_max
    ))
    batch_size = min(settings.paper_screening_batch_abstract_chars, max(1, int(
        settings.rerank_batch_size if batch_size is None else batch_size
    )))

    # 有明确最低引用数时，LLM 只筛选其两倍安全池；规则合格的尾部论文
    # 保留为证据不足时的备用，避免无条件筛选整个候选集。
    if minimum_required > 0:
        max_candidates = min(
            len(papers),
            min(max(minimum_required * 2, candidate_min), candidate_max),
        )
    else:
        max_candidates = min(max(top_k * 2, candidate_min), candidate_max)
    # 保证配置数量的 CNKI 论文进入 LLM 打分，避免来源元数据差异挤压中文证据。
    top_default = papers[:max_candidates]
    chinese_in_top = [p for p in top_default if str(p.get("source") or "").lower() == "cnki"]
    chinese_deficit = max(0, cnki_quota - len(chinese_in_top))
    if chinese_deficit > 0:
        extra_chinese = [
            p for p in papers[max_candidates:]
            if str(p.get("source") or "").lower() == "cnki"
        ][:chinese_deficit]
        candidates = top_default + extra_chinese
    else:
        candidates = top_default

    # 达标线：低于它就说明证据池不够，需要继续向尾部加深筛选或回填。
    reserve_target = (
        min(top_k, max(minimum_required, int(minimum_required * 1.5 + 0.5)))
        if minimum_required > 0
        else 0
    )
    screened_keys = {_screening_paper_key(paper) for paper in candidates}
    deepened_batch_count = 0

    # 每篇都打分，收集到全局列表，最后统一排序
    all_scored: list[dict[str, Any]] = []
    hard_excluded_ids: set[str] = set()
    excluded_count = 0
    uncertain_count = 0
    screening_degraded_count = 0
    llm_call_count = 0
    screening_cache_hits = 0

    batch_start = 0
    while batch_start < len(candidates):
        if should_cancel and should_cancel():
            from app.runtime_kernel import AgentCancelledError

            raise AgentCancelledError("论文语义筛选已取消")
        i = batch_start
        batch = candidates[i : i + batch_size]
        batch_start = i + len(batch)
        batch_retained_before = len(all_scored)
        scores_map, batch_llm_call_count, batch_screening_cache_hits = _screen_batch(
            batch=batch,
            batch_start=i,
            topic=topic,
            scope=scope,
            required_conditions=required_conditions,
            screening_protocol=screening_protocol,
            settings=settings,
            llm=llm,
            screening_cache=screening_cache,
            cache_namespace=cache_namespace,
            strict_provider_errors=strict_provider_errors,
        )
        llm_call_count += batch_llm_call_count
        screening_cache_hits += batch_screening_cache_hits

        batch_excluded_count, batch_uncertain_count, batch_screening_degraded_count = _score_screened_batch(
            batch=batch,
            scores_map=scores_map,
            required_conditions=required_conditions,
            screening_protocol=screening_protocol,
            all_scored=all_scored,
            hard_excluded_ids=hard_excluded_ids,
        )
        excluded_count += batch_excluded_count
        uncertain_count += batch_uncertain_count
        screening_degraded_count += batch_screening_degraded_count

        # WHY: Small tasks stop once semantically confirmed material reaches the reserve.
        confirmed=sum(1 for p in all_scored if p.get("_screening_decision") == "include"
                      and p.get("_topic_relation") in {"direct","near"})
        if stop_when_sufficient and reserve_target and confirmed >= reserve_target:
            break
        # --- 自适应加深筛选 ---
        # WHY: 规则粗排的输出被 top_k 截断后，尾部论文再也不会被 LLM 看过；
        # 排除率一高（实测 64 篇排除 34 篇）候选池就补不回引用缺口，只能靠
        # 未经语义确认的论文回填。这里改为继续向尾部取批送 LLM，用真实筛选
        # 而不是凑数来补池。
        if (
            reserve_target
            and len(all_scored) < reserve_target
            and batch_start >= len(candidates)
            and len(candidates) < candidate_max
            # papers 已按规则分降序：整批一篇都没留下，说明更深的尾部只会更差，
            # 继续送 LLM 纯粹是烧时间，直接停下交给回填安全网。
            and len(all_scored) > batch_retained_before
        ):
            extra = _next_unscreened_papers(
                papers,
                screened_keys,
                min(batch_size, candidate_max - len(candidates)),
            )
            if extra:
                candidates.extend(extra)
                screened_keys.update(_screening_paper_key(paper) for paper in extra)
                deepened_batch_count += 1
                logger.info(
                    "llm_rerank_papers 加深筛选：retained=%d < reserve_target=%d，"
                    "候选池 %d → %d",
                    len(all_scored), reserve_target,
                    len(candidates) - len(extra), len(candidates),
                )

    reserve_backfilled_count = 0
    if minimum_required > 0:
        selected_ids = {
            str(paper.get("paper_id") or "") for paper in all_scored
        }
        if len(all_scored) < reserve_target:
            # 候选池之外、未被高置信排除的规则合格论文按规则分回填。
            # 此前这里要求 _topic_relation ∈ {direct, near}，但该字段只在
            # 上方 LLM 打分循环内赋值，候选池外的论文永远没有，导致这条
            # minimum_required 安全网从未生效过。
            reserve_pool = [
                paper for paper in papers
                if str(paper.get("paper_id") or "") not in selected_ids
                and str(paper.get("paper_id") or "") not in hard_excluded_ids
            ]
            reserve_pool.sort(
                key=lambda p: -(float(p.get("_quality_score") or 0.0))
            )
            for paper in reserve_pool:
                if len(all_scored) >= reserve_target:
                    break
                paper_id = str(paper.get("paper_id") or "")
                if not paper_id or paper_id in selected_ids:
                    continue
                backup = dict(paper)
                backup["_screening_decision"] = RULE_SCREENED_RESERVE
                backup["_screening_confidence"] = 0.0
                # 未经 LLM 确认，与 uncertain 同级参与排序，不冒充 include。
                backup["_decision_priority"] = 1
                all_scored.append(backup)
                selected_ids.add(paper_id)
                reserve_backfilled_count += 1

    # 全局排序：include 优先于 uncertain，同级别按分数排序
    all_scored.sort(
        key=lambda p: (
            p.get("_decision_priority", 0),        # include=0 before uncertain=1
            -(p.get("_rank_score", 0)),             # 分数降序
            -(p.get("_llm_semantic_score", 0)),
            -(p.get("_quality_score", 0)),
            -(_safe_int(p.get("year")) or 0),
        ),
    )
    selected = _select_reranked_with_route_quota(
        all_scored,
        top_k=top_k,
        research_mode=research_mode or str((scope or {}).get("research_mode") or ""),
        screening_protocol=screening_protocol,
    )
    if rerank_diagnostics is not None:
        rerank_diagnostics.clear()
        rerank_diagnostics.update({
            "candidate_count": len(candidates),
            "retained_count": len(all_scored),
            "selected_count": len(selected),
            "excluded_count": excluded_count,
            "hard_excluded_paper_ids": sorted(hard_excluded_ids),
            "uncertain_retained_count": uncertain_count,
            "screening_degraded_count": screening_degraded_count,
            "reserve_backfilled_count": reserve_backfilled_count,
            "reserve_target": reserve_target,
            "deepened_batch_count": deepened_batch_count,
            "llm_call_count": llm_call_count,
            "screening_cache_hits": screening_cache_hits,
            "mode": "context_protocol" if screening_protocol else "legacy",
        })
    logger.info(
        "llm_rerank_papers: candidates=%d scored=%d selected=%d top_k=%d "
        "reserve_target=%d deepened_batches=%d",
        len(candidates), len(all_scored), len(selected), top_k,
        reserve_target, deepened_batch_count,
    )
    return selected


def _select_reranked_with_route_quota(
    scored: list[dict[str, Any]],
    *,
    top_k: int,
    research_mode: str,
    screening_protocol: Dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """交叉综述为领域观察/解释路线保留最低席位，防止技术论文淹没证据池。"""
    protocol_routes = [
        route for route in (screening_protocol or {}).get("routes") or []
        if isinstance(route, dict) and str(route.get("route_id") or "")
    ]
    if protocol_routes:
        selected: list[dict[str, Any]] = []
        selected_ids: set[str] = set()
        total_weight = sum(max(0.0, float(route.get("weight") or 0.0)) for route in protocol_routes)
        for route in protocol_routes:
            route_id = str(route.get("route_id"))
            weight = (
                max(0.0, float(route.get("weight") or 0.0)) / total_weight
                if total_weight > 0
                else 1.0 / len(protocol_routes)
            )
            quota = max(1, int(top_k * weight + 0.5))
            route_papers = [
                paper for paper in scored
                if str(paper.get("_screening_route") or "") == route_id
            ]
            for paper in route_papers[:quota]:
                paper_id = str(paper.get("paper_id") or "")
                if paper_id not in selected_ids:
                    selected.append(paper)
                    selected_ids.add(paper_id)
        for paper in scored:
            if len(selected) >= top_k:
                break
            paper_id = str(paper.get("paper_id") or "")
            if paper_id not in selected_ids:
                selected.append(paper)
                selected_ids.add(paper_id)
        selected.sort(
            key=lambda paper: (
                paper.get("_decision_priority", 0),  # include=0 before uncertain=1
                -(paper.get("_rank_score", 0)),
                -(paper.get("_llm_semantic_score", 0)),
                -(paper.get("_quality_score", 0)),
            ),
        )
        return selected[:top_k]

    # 协议没有预设路线时，使用 LLM 为当前论文动态归纳的 route_id 做轻量
    # 多样性选择。没有可靠动态路线就保持语义得分顺序，不再识别特定领域词。
    route_order = list(dict.fromkeys(
        str(paper.get("_screening_route") or "")
        for paper in scored
        if str(paper.get("_screening_route") or "")
    ))
    if len(route_order) < 2:
        return scored[:top_k]
    buckets = {
        route_id: [
            paper for paper in scored
            if str(paper.get("_screening_route") or "") == route_id
        ]
        for route_id in route_order
    }
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    offsets = {route_id: 0 for route_id in route_order}
    while len(selected) < top_k:
        added = False
        for route_id in route_order:
            bucket = buckets[route_id]
            offset = offsets[route_id]
            if offset >= len(bucket):
                continue
            paper = bucket[offset]
            offsets[route_id] += 1
            paper_id = str(paper.get("paper_id") or "")
            if paper_id not in selected_ids:
                selected.append(paper)
                selected_ids.add(paper_id)
                added = True
            if len(selected) >= top_k:
                break
        if not added:
            break
    for paper in scored:
        if len(selected) >= top_k:
            break
        paper_id = str(paper.get("paper_id") or "")
        if paper_id not in selected_ids:
            selected.append(paper)
            selected_ids.add(paper_id)
    return selected


def _screen_batch(
    *, batch, batch_start, topic, scope, required_conditions, screening_protocol, settings, llm, screening_cache, cache_namespace, strict_provider_errors
):
    llm_call_count = 0
    screening_cache_hits = 0

    items_payload = []
    abstract_budget = min(settings.paper_screening_abstract_chars,
                          settings.paper_screening_batch_abstract_chars // len(batch))
    for idx, p in enumerate(batch):
        paper_id = str(p.get("paper_id") or f"p_{batch_start + idx}")
        p["_rerank_id"] = paper_id
        abstract, context = select_abstract_context(str(p.get("abstract") or ""), abstract_budget)
        item = {
            "paper_id": paper_id,
            "title": str(p.get("title") or ""),
            "abstract": abstract,
            "abstract_context": context,
        }
        if p.get("_anchor_low_confidence"):
            item["relevance_hint"] = (
                "该论文仅通过词法宽松匹配或语言护栏放行，未经主题锚点硬确认，"
                "可能偏题；请严格核验其核心研究问题与主题的契合度，"
                "若只有场景或方法邻接关系，应判为 indirect 或 exclude。"
            )
        items_payload.append(item)

    screening_spec = screening_protocol or {
        "legacy_selected_scope": scope or {},
    }
    cache_keys = {
        item["paper_id"]: fingerprint((SCREENING_CONTEXT_VERSION,
            settings.paper_screening_abstract_chars, settings.paper_screening_batch_abstract_chars,
            cache_namespace, item["paper_id"], item["abstract"], item["abstract_context"],
            item["title"], str(batch[index].get("abstract") or ""),
            item.get("relevance_hint")))
        for index, item in enumerate(items_payload)
    } if screening_cache is not None and cache_namespace else {}
    scores_map = {
        item["paper_id"]: screening_cache[cache_keys[item["paper_id"]]]
        for item in items_payload
        if cache_keys and cache_keys[item["paper_id"]] in screening_cache
    }
    screening_cache_hits += len(scores_map)
    if screening_cache is not None:
        for paper_id in scores_map:
            key = cache_keys[paper_id]
            # WHY: 命中刷新访问顺序，热点准入不应被FIFO驱逐后重复付费判定。
            screening_cache[key] = screening_cache.pop(key)
    pending_items = [item for item in items_payload if item["paper_id"] not in scores_map]
    if pending_items:
        prompt = build_paper_screening_prompt(
            topic, screening_spec, pending_items, required_conditions
        )
        try:
            response = llm.complete(
                prompt,
                response_format="json_object",
                temperature=0.0,
                operation="llm_rerank_papers",
            )
            llm_call_count += 1
            raw = response if isinstance(response, str) else str(response)
            from app.core.json_utils import parse_json_object
            data = parse_json_object(raw)
            fresh = {
                item.get("paper_id"): item
                for item in data.get("results", [])
                if isinstance(item, dict)
            }
            scores_map.update(fresh)
            if cache_keys:
                for item in pending_items:
                    info = fresh.get(item["paper_id"])
                    condition_results = {
                        str(result.get("condition_id") or ""): str(result.get("verdict") or "")
                        for result in (info or {}).get("required_condition_results") or []
                        if isinstance(result, dict)
                    } if isinstance(info, dict) else {}
                    complete_conditions = all(
                        condition_results.get(str(condition.get("condition_id") or ""))
                        in {"satisfied", "violated", "uncertain"}
                        for condition in required_conditions or []
                    )
                    if (isinstance(info, dict)
                            and info.get("decision") in {"include", "exclude", "uncertain"}
                            and all(key in info for key in (
                                "confidence", "topic_relevance", "scope_alignment",
                                "method_alignment", "relation_type", "eligible_deliverables",
                                "required_condition_results",
                            ))
                            and complete_conditions):
                        screening_cache[cache_keys[item["paper_id"]]] = {
                            key: value for key, value in info.items()
                            if key in {"paper_id", "topic_relevance", "scope_alignment",
                                "method_alignment", "decision", "confidence", "route_id",
                                "relation_type", "eligible_deliverables", "required_condition_results"}
                        }
                        if len(screening_cache) > 1024:
                            screening_cache.pop(next(iter(screening_cache)))
        except Exception as exc:
            from app.runtime_kernel import is_control_exception

            if is_control_exception(exc) or isinstance(exc, InterruptedError):
                raise
            if strict_provider_errors:
                # WHY: 付费评测必须在首次调用/解析失败时停止，不能反复请求后把降级结果计为准确率。
                raise
            logger.warning("LLM rerank batch failed, falling back to rule scores: %s", exc)
    return scores_map, llm_call_count, screening_cache_hits


def _score_screened_batch(
    *, batch, scores_map, required_conditions, screening_protocol, all_scored, hard_excluded_ids
):
    excluded_count = 0
    uncertain_count = 0
    screening_degraded_count = 0

    for p in batch:
        pid = p.get("_rerank_id")
        llm_info = scores_map.get(pid, {})
        semantic_contract_complete = all(
            key in llm_info for key in (
                "decision", "confidence", "topic_relevance", "scope_alignment",
                "method_alignment", "relation_type", "eligible_deliverables",
                "required_condition_results",
            )
        ) if required_conditions is not None else True
        # 模型漏项返回 null 或非数值字符串时按缺省分处理，不允许
        # 单篇脏数据炸掉整批重排。
        t_rel = _safe_float(llm_info.get("topic_relevance"), 5.0) / 10.0
        s_align = _safe_float(llm_info.get("scope_alignment"), 5.0) / 10.0
        m_align = _safe_float(llm_info.get("method_alignment"), 5.0) / 10.0
        decision = str(llm_info.get("decision") or "").strip().lower()
        confidence = max(0.0, min(_safe_float(llm_info.get("confidence"), 0.0), 1.0))

        relation_type = str(llm_info.get("relation_type") or "").strip().lower()
        relation_type = {
            "method_related": "near",
            "topic_related": "near",
            "background": "indirect",
            "analogy": "indirect",
        }.get(relation_type, relation_type)
        if relation_type not in {"direct", "near", "indirect", "unrelated"}:
            if decision == "exclude":
                relation_type = "unrelated"
            elif t_rel >= 0.65 and s_align >= 0.50:
                relation_type = "direct"
            elif t_rel >= 0.40:
                relation_type = "near"
            else:
                relation_type = "indirect"

        allowed_deliverables = {
            "research_background", "research_status",
            "related_work", "narrative_review",
        }
        eligible_deliverables = [
            str(value) for value in llm_info.get("eligible_deliverables") or []
            if str(value) in allowed_deliverables
        ]
        if relation_type in {"indirect", "unrelated"}:
            eligible_deliverables = []
        required_verdicts = {
            str(item.get("condition_id") or ""): str(item.get("verdict") or "").lower()
            for item in llm_info.get("required_condition_results") or []
            if isinstance(item, dict)
        }
        conditions_confirmed = all(
            required_verdicts.get(str(item.get("condition_id") or "")) == "satisfied"
            for item in required_conditions or []
        )
        if not conditions_confirmed:
            eligible_deliverables = []

        # 语义排除对单轮、多轮和旧协议模式统一生效。模型漏项或调用
        # 失败的论文只保留为检索诊断，不能获得正式写作资格。
        if llm_info:
            high_confidence_exclusion = (
                decision == "exclude" and confidence >= 0.80
            )
            clearly_unrelated = (
                confidence >= 0.80
                and (
                    relation_type == "unrelated"
                    or (t_rel < 0.20 and s_align < 0.20)
                )
            )
            if high_confidence_exclusion or clearly_unrelated:
                p["_filtered_reason"] = (
                    "LLM高置信语义排除 "
                    f"(decision={decision or 'unknown'}, confidence={confidence:.2f}, "
                    f"topic={t_rel:.2f}, scope={s_align:.2f}, relation={relation_type})"
                )
                hard_excluded_ids.add(str(pid or ""))
                excluded_count += 1
                continue
            if decision == "uncertain" or confidence < 0.80:
                uncertain_count += 1
        else:
            screening_degraded_count += 1
            relation_type = "indirect"
            eligible_deliverables = []

        # 低置信放行论文（宽松匹配/语言护栏）若 LLM 也仅判为间接相关，
        # 则正式取消其写作资格：只保留为检索诊断，不能进入 claim 取证。
        if p.get("_anchor_low_confidence") and relation_type not in {"direct", "near"}:
            eligible_deliverables = []

        llm_semantic_score = 0.55 * t_rel + 0.25 * s_align + 0.20 * m_align
        rule_qual = float(p.get("_quality_score", 0.5))

        final_score = round(0.75 * llm_semantic_score + 0.25 * rule_qual, 3)
        p["_llm_semantic_score"] = round(llm_semantic_score, 3)
        p["_rank_score"] = final_score
        # uncertain 论文参与排序但不参与 quota 竞争：
        # 排在所有 include 论文之后，但仍保留在候选池中
        p["_decision_priority"] = 0 if decision == "include" else 1
        route_id = str(llm_info.get("route_id") or "").strip()
        valid_route_ids = {
            str(route.get("route_id") or "")
            for route in (screening_protocol or {}).get("routes") or []
        }
        if route_id and (not valid_route_ids or route_id in valid_route_ids):
            p["_screening_route"] = route_id
        elif screening_protocol:
            fallback_route, _ = best_protocol_route(p, screening_protocol)
            if fallback_route:
                p["_screening_route"] = fallback_route
        p["_screening_decision"] = decision or "retained_without_decision"
        p["_screening_confidence"] = confidence
        p["_topic_relation"] = relation_type
        p["_eligible_deliverables"] = eligible_deliverables
        if required_conditions is not None:
            p["_semantic_conditions_confirmed"] = conditions_confirmed
            p["_semantic_contract_complete"] = semantic_contract_complete
        all_scored.append(p)
    return excluded_count, uncertain_count, screening_degraded_count
