"""Controller-owned graded delivery; immutable publication survives later failures."""
from __future__ import annotations

import copy
import hashlib
import re
import time
from pathlib import PurePosixPath

from app.agent.runtime_config import delivery_mode


def draft_first(state):
    return delivery_mode(state) == "draft_first"

def draft_materials(state):
    from app.agent.deliverable_router import unconfirmed_reference_ids
    from app.agent.evidence_roles import citation_eligible_paper_ids
    from app.services.evidence_support import independent_spans
    cards=state.get("paper_cards") or []
    eligible=citation_eligible_paper_ids(state.get("research_semantic_frame") or {}, cards)
    rejected=unconfirmed_reference_ids(state)
    details={str(p.get("paper_id") or ""):p for p in state.get("paper_details") or []}
    request=state.get("research_request") or {}
    explicit=bool(state.get("year_range_explicit") or state.get("strict_year_range") or request.get("year_range_explicit"))
    from app.utils.search_constraints import exact_search_title
    title=exact_search_title(state)
    def scope_ok(card):
        paper=details.get(str(card.get("paper_id") or ""),card)
        if title and " ".join(str(paper.get("title") or "").split()).casefold() != " ".join(title.split()).casefold():
            return False
        if explicit:
            year=paper.get("year")
            if isinstance(year,bool) or not isinstance(year,int):
                return False
            if state.get("start_year") is not None and year<int(state["start_year"]):
                return False
            if state.get("end_year") is not None and year>int(state["end_year"]):
                return False
        return True
    return {str(c["paper_id"]): independent_spans(c) for c in cards
            if c.get("paper_id") in eligible and c.get("paper_id") not in rejected
            and c.get("quality_status") != "invalid" and scope_ok(c) and independent_spans(c)}

def supplement_draft_plans(state):
    if not draft_first(state):
        return
    materials=draft_materials(state)
    existing=state.get("claim_plans") or []
    from app.agent.claim_plan import claim_authorized_paper_ids
    known=claim_authorized_paper_ids(existing)
    claims=[]
    for pid,spans in materials.items():
        if pid in known:
            continue
        span=spans[0]
        claims.append({"claim_id":"draft_"+hashlib.sha256(span["evidence_id"].encode()).hexdigest()[:16],
            "claim_text":span["text"],"claim_type":"background_fact", "evidence_ids":[span["evidence_id"]],
            "evidence_count":1,"support_level":"single", "verification_status":"unverified",
            "authorization_kind":"draft_only", "allowed_language":"原文报告／研究涉及",
            "allowed_verbs":["报告","提出","讨论"], "evidence_access_limit":
                "abstract_only" if span.get("source_type")=="abstract" else "source_bound"})
    if claims:
        state["claim_plans"]=[*existing,{"route_id":"draft_source_bound","route_name":"已有证据概述",
            "claims":claims,"total_claims":len(claims),"total_evidence_papers":len(claims),
            "strong_plus_claims":0,"single_evidence_claims":len(claims)}]

_INTERNAL_OR_PLACEHOLDER_LEAK_RE = re.compile(
    r"正式正文已被|正文生成已阻止"
    r"|(?<![A-Za-z0-9_-])localhost(?![A-Za-z0-9_-])"
    r"|(?<![\d.])(?:127\.0\.0\.1|0\.0\.0\.0)(?![\d.])"
    r"|(?<![A-Za-z0-9_\]\)])\[::1\](?::\d+)?"
    r"|(?:https?|wss?)://\[::\](?::\d+)?"
    r"|(?<![A-Za-z0-9_+.-])(?:state|artifact|file)://"
    r"|<svg"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:\\"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:/(?!/)[A-Za-z0-9._-]+/"
    r"|Traceback\s*\(\s*most recent call last\s*\)"
    r'|File\s+"[^"\r\n]+",\s+line\s+\d+'
    r"|(?:During handling of the above exception,\s+another exception occurred"
    r"|The above exception was the direct cause of the following exception):"
    r"|<[^<>\r\n]*\bat\s+0x[0-9a-f]{6,}>",
    re.I,
)
# WHY: /Users 和 /tmp 等目录可直接判断，/home 也用于 Web 路由，需要文件路径特征。
_PATH_COMPONENT = r"[^\s\"'`<>()\[\]{}（）【】，。；,;?&#]"
_PATH_START = r"(?<![A-Za-z0-9_./:-])/"
_POSIX_LOCAL_PATH_RE = re.compile(
    _PATH_START + r"(?:"
    r"(?:private/)?(?:tmp|var/folders|var/tmp|dev/shm)(?![\w.-])"
    rf"|(?:Users|root)/{_PATH_COMPONENT}+"
    r")"
)
_HOME_PATH_RE = re.compile(_PATH_START + rf"home/{_PATH_COMPONENT}+")
_WEB_ROUTE_CONTEXT_RE = re.compile(
    r"(?:(?i:\b(?:route|endpoint|URL)\b)|\b(?:GET|POST|PUT|PATCH|DELETE)\b|路由|网址|接口|访问路径|网页)"
    r"[^\r\n。！？!?]{0,56}$"
)
_BRACKET_GROUP_RE = re.compile(r"\[([^\]\r\n]+)\]|〔([^〕\r\n]+)〕")
_INTERNAL_UNDERSCORE_ID_RE = re.compile(
    r"^(?:openalex|s2|arxiv|crossref|cnki|doi|pubmed|pmid|pmcid|paper_id|evidence_id)_[^\s\[\]〔〕,，;；]+$",
    re.I,
)
_INTERNAL_COLON_ID_RE = re.compile(
    r"^(?:openalex|s2|arxiv|crossref|cnki|doi|pubmed|pmid|pmcid|paper_id|evidence_id):[^\s\[\]〔〕,，;；]+$",
    re.I,
)
_INTERNAL_EVIDENCE_ID_RE = re.compile(
    r"^(?!https?://)[^\s\[\]〔〕,，;；]+:(?:e\d+|chunk:\d+)$",
    re.I,
)
_PUBLIC_CITATION_LABEL_RE = re.compile(
    r"(?:arxiv:(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?"
    r"|doi:10\.\d{4,9}/\S+|(?:pmid|pubmed):\d+|pmcid:PMC\d+)",
    re.I,
)
_PUBLIC_CITATION_LINK_PREFIXES = {
    "arxiv": "arxiv.org/abs/",
    "doi": "doi.org/",
    "pmid": "pubmed.ncbi.nlm.nih.gov/",
    "pubmed": "pubmed.ncbi.nlm.nih.gov/",
    "pmcid": "pmc.ncbi.nlm.nih.gov/articles/",
}


def _known_internal_citation_ids(state) -> set[str]:
    """收集当前状态中已登记的非数字内部 paper_id 与 evidence_id。"""
    known: set[str] = {"paper_id", "evidence_id"}

    def _add(raw) -> None:
        val = str(raw or "").strip()
        if val and not val.isdigit() and not re.search(r"\s", val):
            known.add(val.casefold())

    for coll in (state.get("paper_cards") or (), state.get("paper_details") or ()):
        for item in coll:
            if not isinstance(item, dict):
                continue
            _add(item.get("paper_id"))
            for span in item.get("evidence_spans") or ():
                if isinstance(span, dict):
                    _add(span.get("evidence_id"))
            for claim in item.get("claims") or ():
                if isinstance(claim, dict):
                    _add(claim.get("evidence_id"))
    for plan in state.get("claim_plans") or ():
        if isinstance(plan, dict):
            for claim in plan.get("claims") or ():
                if isinstance(claim, dict):
                    for eid in claim.get("evidence_ids") or ():
                        _add(eid)
    for pid in (state.get("citation_map") or {}).keys():
        _add(pid)
    for pid in (state.get("citation_validation") or {}).get("cited_ids") or ():
        _add(pid)
    return known


def _has_unrendered_internal_citations(text: str, known_ids: set[str]) -> bool:
    """检查公开文本中的内部引用标记。"""
    from app.core.citation_syntax import split_citation_group

    for match in _BRACKET_GROUP_RE.finditer(text):
        raw_group = match.group(1) if match.group(1) is not None else match.group(2)
        for token in split_citation_group(raw_group):
            if token.isdigit() or token.casefold().startswith(("http://", "https://")):
                continue
            if _INTERNAL_EVIDENCE_ID_RE.fullmatch(token) or _INTERNAL_UNDERSCORE_ID_RE.fullmatch(token):
                return True
            if _PUBLIC_CITATION_LABEL_RE.fullmatch(token):
                if token.casefold() not in known_ids:
                    continue
                # WHY: 有些公开编号也是内部键。只有链接确实指向该公开编号才保留同名标签。
                prefix, identifier = token.split(":", 1)
                destination = _PUBLIC_CITATION_LINK_PREFIXES[prefix.casefold()] + identifier
                if match.group(1) == token and re.match(
                    rf"\(https?://{re.escape(destination)}/?(?=[)\s?#])", text[match.end():], re.I
                ):
                    continue
            if token.casefold() in known_ids or _INTERNAL_COLON_ID_RE.fullmatch(token):
                return True
    return False


def _has_local_or_debug_text(text: str) -> bool:
    if _INTERNAL_OR_PLACEHOLDER_LEAK_RE.search(text) or _POSIX_LOCAL_PATH_RE.search(text):
        return True
    for match in _HOME_PATH_RE.finditer(text):
        path = PurePosixPath(match.group().rstrip("."))
        if len(path.parts) <= 3:
            continue
        prefix = text[max(0, match.start() - 64):match.start()]
        # WHY: 只放行有网页上下文且不像文件的路径。没有扩展名的路径也可能是本地目录。
        if path.suffix or any(part.startswith(".") for part in path.parts[3:]) or not _WEB_ROUTE_CONTEXT_RE.search(prefix):
            return True
    return False


def _publication_has_internal_content(state, *texts: str) -> bool:
    known_ids = _known_internal_citation_ids(state)
    return any(
        _has_local_or_debug_text(text) or _has_unrendered_internal_citations(text, known_ids)
        for text in (*texts, *(str(ref) for ref in state.get("references") or ()))
    ) or any(
        _has_local_or_debug_text(str(claim.get("sentence") or ""))
        for claim in (state.get("claim_verification") or {}).get("claims") or ()
    )


def publication_content_is_safe(record):
    texts = dict.fromkeys(str(record[key]) for key in ("body", "answer", "related_work", "introduction")
                         if record.get(key))
    return not _publication_has_internal_content(record, *texts)


def public_draft_result(result):
    """旧结果只投影可公开文本，原始持久化快照继续用于诊断和恢复。"""
    if not result or result.get("delivery_status") not in {"draft", "final"} or publication_content_is_safe(result):
        return result
    public = dict(result)
    public.pop("research_state", None)
    if public.get("status") in {"completed", "partial", "success"}:
        public["status"] = "blocked"
    public.update(
        answer="这份草稿未通过公开内容检查，请重新核验后发布。",
        body="", related_work=None, introduction=None, related_work_data=None, introduction_data=None,
        references=[], claim_verification={}, published_quality_report={}, verification_status="not_started",
        published_draft_version=None, published_artifact_ref=None, delivery_status="none",
        requirements_satisfied=False, draft_available=False, draft_released=False, draft_disposition="quarantined",
        quality_gate={**(result.get("quality_gate") or {}), "passed": False,
                      "draft_released": False, "draft_disposition": "quarantined", "published_version": None},
    )
    return public


def draft_preflight(state):
    return _inspect_draft(state)[0]


def draft_publication_leaks(state, *, preflight=None):
    """检查草稿预检以及旧完成路径可能使用的正文、答案和章节。"""
    preflight = preflight if preflight is not None else draft_preflight(state)
    return "internal_or_placeholder_content" in preflight["errors"] or not publication_content_is_safe(state)


def _inspect_draft(state):
    from app.core.citation_syntax import extract_citation_ids
    from app.services.writer_support import substantive
    raw_text = str(state.get("review") or "")
    text = raw_text.strip()
    errors=[]
    if not substantive(text) or len(re.sub(r"\s", "", text))<100:
        errors.append("no_substantive_body")
    source=str(state.get("citation_source_text") or text)
    # WHY: 数字编号必须绑定同版渲染前正文，不能按当前卡片顺序猜测。
    if state.get("citation_source_text") and state.get("citation_rendered_text") != text:
        errors.append("citation_source_version_mismatch")
    ids=set(extract_citation_ids(source))
    materials=draft_materials(state)
    if not ids or ids-set(materials):
        errors.append("citation_source_unresolved")
    validation=state.get("citation_validation") or {}
    if not validation or set(validation.get("cited_ids") or []) != ids or any(validation.get(key) for key in
            ("missing_citations", "unverified_metadata", "retracted_references", "duplicate_dois")):
        errors.append("citation_validation_failed")
    report=state.get("check_report") or {}
    from app.agent.checking import check_is_current
    current_check=check_is_current(state)
    if report and not current_check:
        errors.append("stale_check_report")
    issues=(report.get("issues") or []) if current_check else []
    if any(i.get("blocks_draft",True) for i in issues):
        errors.append("draft_blocking_issue")
    actual=len(ids & set(materials))
    preflight = {"errors":errors,"cited_paper_ids":sorted(ids & set(materials)),
        "metadata_warnings":validation.get("incomplete_metadata") or validation.get("unknown_publication_status") or [],
        "actual_reference_count":actual,"requested_reference_count":int(state.get("required_reference_count") or 0),
        "verification_status":"complete" if current_check and report.get("verdict")=="passed" else "partial" if report else "not_started"}
    final = _publication_is_final(state, preflight, current_check)
    public_text = _public_draft_text(state, preflight, raw_text, final)
    if _publication_has_internal_content(state, public_text):
        errors.append("internal_or_placeholder_content")
    preflight["ready"] = not errors
    return preflight, public_text


def _publication_is_final(state, preflight, current_check):
    return bool((state.get("quality_gate") or {}).get("passed") is True and current_check
        and (state.get("check_report") or {}).get("verdict") == "passed"
        and (not preflight["requested_reference_count"] or
             preflight["actual_reference_count"] >= preflight["requested_reference_count"]))

def publication_identity(state):
    from app.agent.delegation_memory import task_identity
    return task_identity(state)


def _published_artifact_ref(version):
    return f"state://published-draft/{version}"


def published_delivery(state):
    # WHY: 同会话可以有不同研究任务；旧任务草稿不能冒充当前任务产物。
    versions = state.get("published_versions") or ()
    if not versions:
        return None
    reviews=state.get("publication_reviews") or {}
    identity = publication_identity(state)
    for version in reversed(versions):
        if version.get("task_identity") != identity or (reviews.get(str(version.get("version"))) or {}).get("withdrawn"):
            continue
        # WHY: 历史发布可能早于正文和附加字段共用的预检。按该版本的证据检查，不借用当前候选。
        if publication_content_is_safe(version):
            return copy.deepcopy(version)
    return None

def publication_fingerprint(state, preflight=None):
    """绑定公开内容及核验语义，供准入与发布共用；随机报告ID不产生新版本。"""
    import json

    from app.agent.checking import check_input_fingerprint, check_is_current
    preflight = preflight or draft_preflight(state)
    final = _publication_is_final(state, preflight, check_is_current(state))
    report = state.get("check_report") or {}
    payload = {"grade": "final" if final else "draft", "input": check_input_fingerprint(state),
        "references": state.get("references") or [], "citation_map": state.get("citation_map") or {},
        "verification": state.get("claim_verification") or {},
        "verdict": report.get("verdict"), "execution_status": report.get("execution_status"),
        "issues": [{k: v for k, v in issue.items() if k != "issue_id"}
                   for issue in report.get("issues") or []], "preflight": preflight}
    return payload["grade"], hashlib.sha256(json.dumps(payload, ensure_ascii=False,
        sort_keys=True, default=str).encode()).hexdigest()


def has_unpublished_draft(state):
    if not draft_first(state):
        return False
    preflight = draft_preflight(state)
    if not preflight["ready"]:
        return False
    previous = published_delivery(state)
    return not previous or previous.get("fingerprint") != publication_fingerprint(state, preflight)[1]


def _public_draft_text(state, preflight, text, final):
    notes=[]
    if not final:
        notes.append("草稿")
        notes.append(f"已引用{preflight['actual_reference_count']}篇；最终目标{preflight['requested_reference_count']}篇" if preflight['requested_reference_count'] else f"已引用{preflight['actual_reference_count']}篇")
        if preflight["verification_status"]!="complete":
            notes.append("语义核验尚未全部通过，待完善项见质量报告")
    public_text=("> "+"；".join(notes)+"。\n\n" if notes else "")+text
    if not final:
        pending=[]
        for claim in (state.get("claim_verification") or {}).get("claims") or []:
            if claim.get("support_status") in {"unsupported","partially_supported"} or claim.get("verification_status") in {"not_completed","unverified"}:
                sentence=re.sub(r"\[[^\]]*\]", "",str(claim.get("sentence") or "")).strip()
                if sentence and sentence not in pending:
                    pending.append(sentence)
        if pending:
            public_text+="\n\n## 待完善内容\n\n以下论述仍需收窄或补充直接证据，暂不作为已确认结论：\n\n"+"\n".join("- “"+x[:240]+"”" for x in pending[:12])
        if preflight.get("metadata_warnings"):
            public_text+="\n\n部分书目信息或出版状态尚待补全。"
    refs=state.get("references") or []
    if refs and not re.search(r"^#{1,6}\s*参考文献",public_text,re.M):
        public_text+="\n\n## 参考文献\n\n"+"\n".join(str(x) for x in refs)
    return public_text


def publish_draft(state):
    from app.agent.execution_budget import check_execution
    check_execution()
    if not draft_first(state):
        raise ValueError("draft publication is not authorized by task policy")
    preflight, public_text = _inspect_draft(state)
    if not preflight["ready"]:
        raise ValueError("draft preflight failed: "+",".join(preflight["errors"]))
    from app.agent.checking import check_input_fingerprint
    grade,digest=publication_fingerprint(state, preflight)
    final=grade == "final"
    versions=state.setdefault("published_versions",[])
    previous=published_delivery(state)
    if previous and previous["fingerprint"]==digest:
        return previous
    version=len(versions)+1
    refs=copy.deepcopy(state.get("references") or [])
    record={"version":version,"fingerprint":digest,"task_identity":publication_identity(state),
        "body":public_text,"answer":public_text,"references":refs,"grade":grade,
        "verification_status":preflight["verification_status"],"requirements_satisfied":final,
        "quality_report":copy.deepcopy(state.get("check_report") or {}),
        "quality_gate":copy.deepcopy(state.get("quality_gate") or {}),
        # WHY: 后续私有候选会改写核验与证据；公开正文必须携带同一发布时刻的审查材料。
        "claim_verification":copy.deepcopy(state.get("claim_verification") or {}),
        "paper_cards":copy.deepcopy(state.get("paper_cards") or []),
        "citation_validation":copy.deepcopy(state.get("citation_validation") or {}),
        "citation_map":copy.deepcopy(state.get("citation_map") or {}),
        "citation_registry":copy.deepcopy(state.get("citation_registry") or {}),
        "public_related_work":bool(state.get("related_work")), "public_introduction":bool(state.get("introduction")),
        "preflight":preflight,
        "writing_version":int(state.get("writing_version") or 0),"published_at":time.time(),
        "source_fingerprint":check_input_fingerprint(state),
        "source_artifact_manifest":copy.deepcopy({k:v for k,v in (state.get("artifact_manifest") or {}).items()
            if k in {"paper_details","paper_cards","claim_plans","parsed_papers","check_report"}})}
    versions.append(record)
    state.update(delivery_status=grade,published_draft_version=version,
        published_artifact_ref=_published_artifact_ref(version),verification_status=record["verification_status"],
        requirements_satisfied=final)
    metrics=state.setdefault("delivery_metrics",{})
    metrics.setdefault("first_draft_at",record["published_at"])
    started=(state.get("agent_execution_budget") or {}).get("started_at")
    if started:
        metrics.setdefault("first_draft_seconds",round(record["published_at"]-float(started),3))
    return copy.deepcopy(record)

def delivery_output(state, output):
    status=str(state.get("result_status") or output.get("status") or "completed")
    record=published_delivery(state)
    execution=("cancelled" if status=="cancelled" else "failed" if status=="failed" else
               "stopped" if status in {"blocked","waiting_user"} else "running" if status in {"running","queued","cancel_requested"} else "completed")
    errors=state.get("errors") or []
    reason=next((e.get("code") for e in reversed(errors) if isinstance(e,dict)),"")
    output.update(delivery_metrics=copy.deepcopy(state.get("delivery_metrics") or {}),execution_status=execution,stop_reason=reason,delivery_status=record["grade"] if record else "none",
        verification_status=record["verification_status"] if record else "not_started",
        requirements_satisfied=record["requirements_satisfied"] if record else False,
        published_draft_version=record["version"] if record else None,
        # WHY: 撤回后可能回退到较早发布版本，产物引用须与交付正文使用同一版本。
        published_artifact_ref=_published_artifact_ref(record["version"]) if record else None)
    if record:
        output.update(answer=record["answer"],body=record["body"],references=record["references"],
            draft_available=True,draft_released=True,draft_disposition="approved" if record["grade"]=="final" else "released_best_effort")
        output["citation_map"]=copy.deepcopy(record.get("citation_map") or {})
        output["citation_registry"]=copy.deepcopy(record.get("citation_registry") or {})
        # WHY: 历史版本未冻结的材料保持未知，不能借用当前候选的核验结果补齐。
        for key, empty in (("claim_verification", {}), ("paper_cards", []), ("citation_validation", {})):
            output[key]=copy.deepcopy(record.get(key, empty))
        output["published_quality_report"]=copy.deepcopy(record.get("quality_report") or {})
        output["related_work"]=record["body"] if record.get("public_related_work") else None
        output["introduction"]=record["body"] if record.get("public_introduction") else None
        output["related_work_data"]=None
        output["introduction_data"]=None
        output["quality_gate"]={**(record.get("quality_gate") or {}),"passed":record["grade"]=="final","draft_released":True,
            "published_version":record["version"],"published_verification_status":record["verification_status"]}
        # Keep cancellation/failure visible; a stopped optimization with a draft is partial delivery.
        if status not in {"cancelled","waiting_user"}:
            output["status"]="completed" if record["grade"]=="final" else "partial"
    return output


def review_published_delivery(state):
    """A later Check can withdraw the same bad version, never a different earlier candidate."""
    from app.agent.checking import check_input_fingerprint, check_is_current
    report=state.get("check_report") or {}
    if not check_is_current(state):
        return
    if not any(i.get("blocks_draft",True) for i in report.get("issues") or []):
        return
    fingerprint=check_input_fingerprint(state)
    for version in state.get("published_versions") or []:
        if version.get("source_fingerprint")==fingerprint:
            state.setdefault("publication_reviews",{})[str(version["version"])]= {
                "withdrawn":True,"report_id":report.get("report_id"),"reason":"独立核验发现必须修正的来源或事实错误"}
