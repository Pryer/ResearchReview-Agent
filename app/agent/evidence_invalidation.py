"""证据变更与旧授权失效必须在同一次 Controller 提交内完成。"""
import json


def _detail_signature(paper):
    # WHY: 排序分数不改变证据；缺省来源集合与单一主来源等价。保留全部正文、
    # 元数据与准入字段（含置信度/交付资格），未知字段变化仍按失效处理。
    value = {key: item for key, item in paper.items()
             if key not in {"_rank_score", "_llm_semantic_score", "_sources", "_retrieval_features",
                            "_retrieval_stage", "_search_branches", "_fusion_rank", "_rerank_id",
                            "_decision_priority", "_relevance_score", "_quality_score"}}
    sources = paper.get("_sources") or ([paper["source"]] if paper.get("source") else [])
    value["_sources"] = sorted(set(sources))
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def evidence_snapshot(state, operation):
    if operation not in {"fetch_metadata", "extract_paper_cards"}:
        return None
    from app.agent.nodes.base import _paper_identity_key
    details = {_paper_identity_key(p): _detail_signature(p)
               for p in state.get("paper_details") or []}
    return {
        "details": details,
        "fields": {
            "paper_details": json.dumps(details, ensure_ascii=False, sort_keys=True),
            "paper_cards": json.dumps(state.get("paper_cards") or [], ensure_ascii=False,
                                      sort_keys=True, default=str),
        },
    }


def invalidate_changed_evidence(state, operation, before, *, paper_scope=()):
    if operation == "extract_paper_cards":
        # WHY: 子集重建不能因其他旧卡仍存在，就清掉它们尚未完成的重建标记。
        current = {str(card.get("paper_id") or "") for card in state.get("paper_cards") or []
                   if not paper_scope or card.get('paper_id') in paper_scope}
        state["pending_card_rebuild_ids"] = [pid for pid in state.get("pending_card_rebuild_ids") or []
                                              if pid not in current]
    if before is None or before["fields"] == evidence_snapshot(state, operation)["fields"]:
        return
    from app.agent.nodes.base import _paper_identity_key
    if operation == "fetch_metadata":
        details = {_paper_identity_key(p): _detail_signature(p)
                   for p in state.get("paper_details") or []}
        state["paper_cards"] = [card for card in state.get("paper_cards") or []
                                if (key := _paper_identity_key(card)) in details
                                and before["details"].get(key) == details[key]]
        if before["fields"]["paper_cards"] != "[]" or state.get("pending_card_rebuild_ids"):
            # WHY: 已提取的证据失效后先重建，再允许新的检索/详情循环；标记与
            # 元数据同次提交、随检查点恢复，不能恢复旧卡或旧主张授权。
            retained = {str(card.get("paper_id") or "") for card in state["paper_cards"]}
            state["pending_card_rebuild_ids"] = [str(p.get("paper_id"))
                for p in state.get("paper_details") or []
                if p.get("paper_id") and str(p["paper_id"]) not in retained]
    _invalidate_evidence_products(state)


def _stale_checkpoint_card_ids(state, settings):
    from app.agent.extraction_reuse import (
        card_extraction_fingerprints,
        refresh_card_eligibility,
        reusable_card,
    )
    from app.agent.nodes.base import _paper_identity_key

    if state.get("intent") == "search_papers" or not state.get("paper_cards"):
        return []
    cards = {_paper_identity_key(card): card for card in state["paper_cards"]}
    cards_by_id = {str(card["paper_id"]): card for card in state["paper_cards"] if card.get("paper_id")}
    fingerprints = card_extraction_fingerprints(state, settings)
    cache = state.get("extraction_cache") or {}
    stale = []
    for paper in state.get("paper_details") or []:
        key = _paper_identity_key(paper)
        paper_id = str(paper.get("paper_id") or "")
        # WHY: 后补 DOI 会改变去重键，同一论文的旧卡仍可用 paper_id 找到。
        card = cards_by_id.get(paper_id) or cards.get(key)
        if not card or not paper_id:
            continue
        cached = reusable_card(cache, fingerprints[key])
        if cached is None or refresh_card_eligibility(cached, paper) != refresh_card_eligibility(card, paper):
            stale.append(paper_id)
    return stale


def _invalidate_checkpoint_cards(state, stale_ids):
    from app.agent.nodes.base import _paper_identity_key

    stale_paper_ids = set(stale_ids)
    stale_keys = {_paper_identity_key(paper) for paper in state["paper_details"]
                  if str(paper.get("paper_id") or "") in stale_paper_ids}
    state["paper_cards"] = [card for card in state["paper_cards"]
                            if str(card.get("paper_id") or "") not in stale_paper_ids
                            and _paper_identity_key(card) not in stale_keys]
    state["pending_card_rebuild_ids"] = list(dict.fromkeys([
        *(state.get("pending_card_rebuild_ids") or []), *stale_ids,
    ]))
    _invalidate_evidence_products(state)
    for key in ("global_evidence_gate", "evidence_gap_report"):
        state.pop(key, None)
    if state.get("pending_evidence_recovery"):
        pending = dict(state["pending_evidence_recovery"])
        pending.pop("cards_extracted", None)
        state["pending_evidence_recovery"] = pending
    # WHY: 挂起的写作/核验动作绑定旧产物；先履行已排队的备料，再提取并重新规划。
    preparation = {"search_and_rank", "targeted_search", "fetch_metadata"}
    state["agent_mandatory_actions"] = [
        *(item for item in state.get("agent_mandatory_actions") or []
          if item.get("action") in preparation),
        {"action": "extract_paper_cards"},
    ]


def prepare_resumed_card_rebuild(state):
    """在继续检索或恢复检查点前，按当前证据策略撤掉失效卡片。"""
    from app.core.config import get_settings

    stale_ids = _stale_checkpoint_card_ids(state, get_settings())
    if not stale_ids:
        return
    from app.agent.react_context import observe_terminal
    from app.database.delegation_repository import DelegationRepository
    from app.schemas.delegation_schema import DelegationResult
    from app.services.durable_execution_service import active_runtime
    from app.services.legacy_checkpoint_migration import migrate_active

    runtime = active_runtime()
    retired = None
    if runtime:
        # WHY: 先用原检查点核对历史授权，再让依赖旧证据的未完成委派退出。
        migrate_active(state)
        repo = DelegationRepository(runtime)
        recorded = state.pop("active_delegation_id", None)
        active = repo.read(recorded)[0] if recorded else repo.active()
        if active and active.status == "running":
            retired = DelegationResult(
                delegation_id=active.delegation_id, status="stale", outcome="needs_help",
                unresolved=("extraction_fingerprint_changed",),
            )
    _invalidate_checkpoint_cards(state, stale_ids)
    if (state.get("main_agent_trajectory") or {}).get("pending"):
        observe_terminal(state, {"status": "stale", "error": "extraction_fingerprint_changed"})
    if runtime:
        # WHY: 检查点和委派终态同次提交，恢复不会先看见旧写作动作或丢失重抽标记。
        runtime.snapshot(state, ledger=state.get("agent_execution_budget"), retired_delegation=retired)


def _invalidate_evidence_products(state):
    from app.agent.graph import _GENERATION_PRODUCT_KEYS

    if "candidate_routes" in state:
        # WHY: 路线定义存活，旧证据矩阵和恢复决策必须随证据变更同时失效。
        for key in ("route_validation_report", "evidence_gap_report", "recovery_decision",
                    "dynamic_taxonomy", "taxonomy_validation"):
            state.pop(key, None)
    # WHY: 子循环可能马上选择下一个动作；不能等返回主控后才失效旧证据授权。
    for key in (*_GENERATION_PRODUCT_KEYS, "validated_routes", "route_decisions",
                "autonomous_verified_fingerprint", "pending_generation_previous", "pending_result_validation"):
        state.pop(key, None)
