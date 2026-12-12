"""将原本散落在 AGENTS.md / ARCHITECTURE.md / docs/ 中的可机械校验规则转为静态与行为守卫。"""

from __future__ import annotations

import ast
import json
import re
import typing
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, inspect

from app.agent.action_contracts import CONTRACTS, schema_for
from app.agent.policy.authorization import AuthorizationPolicy, DelegationAuthorizationError
from app.agent.state import ResearchAgentState
from app.core.pdf_transport import PDFDownloadError, request_public_pdf
from app.database.models import Base
from app.prompt.writing.deliverable import WRITER_PROMPT
from app.runtime_kernel.exceptions import (
    AgentBudgetExceeded,
    AgentExecutionCancelled,
    AgentExecutionStale,
)
from app.schemas.agent_schema import AgentRequest
from app.schemas.delegation_schema import DelegationRequest
from app.schemas.paper_schema import PaperCard, PaperMetadata
from app.tools.validate_deliverable import validate_deliverable

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"

# 仅允许不调用外部模型/工具、纯局部数据解析或监控记录的宽泛 except。
# WHY: 节点与门禁中包裹模型/检索/控制流的 except Exception 必须经 is_control_exception 透传停止信号，
# 禁止在取消/预算耗尽/租约失权后继续降级空转。
PURE_LOCAL_BROAD_EXCEPT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("app/agent/nodes/base.py", "append_step"),
        ("app/agent/nodes/retrieval.py", "_collect_and_deduplicate_candidates"),
        ("app/tools/verify_claims.py", "verify_review_claims"),
    }
)


def _enclosing_func_map(tree: ast.AST) -> dict[int, str]:
    result: dict[int, str] = {}

    def walk(node: ast.AST, func_name: str = "<module>") -> None:
        current = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else func_name
        if isinstance(node, ast.ExceptHandler):
            result[node.lineno] = current
        for child in ast.iter_child_nodes(node):
            walk(child, current)

    walk(tree)
    return result


def _reraises_control_exceptions(handler: ast.ExceptHandler) -> bool:
    def reraises(stmt: ast.stmt) -> bool:
        return isinstance(stmt, ast.Raise) and (
            stmt.exc is None or isinstance(stmt.exc, ast.Name) and stmt.exc.id == handler.name
        )

    for stmt in handler.body:
        if reraises(stmt):
            return True
        if isinstance(stmt, ast.If) and reraises(stmt.body[0]):
            condition = stmt.test
            checks = condition.values if isinstance(condition, ast.BoolOp) and isinstance(condition.op, ast.Or) else (condition,)
            if any(
                isinstance(check, ast.Call)
                and isinstance(check.func, ast.Name) and check.func.id == "is_control_exception"
                and len(check.args) == 1 and isinstance(check.args[0], ast.Name) and check.args[0].id == handler.name
                and not check.keywords
                for check in checks
            ):
                return True
        if any(isinstance(child, (ast.Return, ast.Break, ast.Continue, ast.Raise)) for child in ast.walk(stmt)):
            return False
    return False


def test_no_unguarded_broad_except_swallowing_control_exceptions():
    """核心节点、门禁、核验与聚类工具中的宽泛 except 必须显式透传控制异常。"""
    targets = [
        *sorted((APP_DIR / "agent" / "nodes").rglob("*.py")),
        *sorted((APP_DIR / "agent" / "action_handlers").rglob("*.py")),
        APP_DIR / "agent/planner.py",
        APP_DIR / "agent/intent.py",
        APP_DIR / "agent/slot_extractor.py",
        APP_DIR / "agent/topic_disambiguation.py",
        APP_DIR / "agent/provisional_routes.py",
        APP_DIR / "agent/query_rewrite.py",
        APP_DIR / "agent/research_semantic_parser.py",
        APP_DIR / "agent/recovery/evidence_recovery.py",
        APP_DIR / "agent/recovery/recovery_loop.py",
        APP_DIR / "agent/recovery/delegation_recovery.py",
        APP_DIR / "tools/download_pdf.py",
        APP_DIR / "tools/generate_search_keywords.py",
        APP_DIR / "tools/generate_citation.py",
        APP_DIR / "tools/paper_rerank.py",
        APP_DIR / "services/research_memory_retrieval.py",
        APP_DIR / "storage/pgvector_store.py",
        APP_DIR / "agent" / "global_evidence_gate.py",
        APP_DIR / "agent" / "route_validator.py",
        APP_DIR / "agent" / "claim_plan.py",
        APP_DIR / "tools" / "verify_claims.py",
        APP_DIR / "tools" / "cluster_papers.py",
        APP_DIR / "tools" / "validate_deliverable.py",
        APP_DIR / "tools" / "extract_paper_card.py",
    ]
    violations: list[str] = []
    seen_allowlisted: set[tuple[str, str]] = set()
    for path in targets:
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        func_by_line = _enclosing_func_map(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            caught = node.type.elts if isinstance(node.type, ast.Tuple) else (node.type,)
            is_broad = node.type is None or any(
                ast.unparse(item) in {"Exception", "BaseException", "builtins.Exception", "builtins.BaseException"}
                for item in caught
            )
            if not is_broad:
                continue
            if _reraises_control_exceptions(node):
                continue
            key = (rel, func_by_line.get(node.lineno, "<module>"))
            if key in PURE_LOCAL_BROAD_EXCEPT_ALLOWLIST and key not in seen_allowlisted:
                seen_allowlisted.add(key)
                continue
            violations.append(f"{rel}:{node.lineno} in {key[1]}()")

    assert not violations, (
        "检测到未检查 is_control_exception 的宽泛 except Exception，可能吞掉取消/预算/租约停止信号：\n"
        + "\n".join(f"  {item}" for item in violations)
    )
    stale = sorted(PURE_LOCAL_BROAD_EXCEPT_ALLOWLIST - seen_allowlisted)
    assert not stale, f"白名单条目已不存在，请清理：{stale}"


@pytest.mark.parametrize(("handler_body", "expected"), [
    ("if is_control_exception(exc): raise", True),
    ("if is_control_exception(exc): pass", False),
    ("if is_control_exception(exc) and False: raise", False),
    ("return None\nraise", False),
])
def test_control_exception_guard_requires_a_reachable_rethrow(handler_body, expected):
    from textwrap import indent

    code = "def run():\n    try: work()\n    except Exception as exc:\n" + indent(handler_body, "        ")
    handler = next(node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.ExceptHandler))
    assert _reraises_control_exceptions(handler) is expected


@pytest.mark.parametrize("signal", [AgentExecutionCancelled, AgentBudgetExceeded, AgentExecutionStale])
def test_control_exceptions_escape_cluster_papers_and_route_validator(signal):
    """回归验证：cluster_papers 与 route_validator 不吞掉控制异常。"""
    from app.agent.route_validator import _llm_anchor_expansions
    from app.tools.cluster_papers import generate_cluster_summary

    class StoppedLLM:
        def complete(self, *args, **kwargs):
            raise signal("stop")

    with pytest.raises(signal):
        generate_cluster_summary([{"cluster_name": "A", "paper_ids": ["P1"]}], llm=StoppedLLM(), topic="t")

    with pytest.raises(signal):
        _llm_anchor_expansions(
            [{"route_id": "R1", "name": "Route A", "anchor_keywords": ["a"]}],
            llm=StoppedLLM(),
        )


def test_openai_sdk_imported_only_by_llm_service():
    """所有 OpenAI SDK 导入必须收口在 app/services/llm_service.py。"""
    importers: set[str] = set()
    for path in sorted(APP_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(a.name == "openai" or a.name.startswith("openai.") for a in node.names):
                    importers.add(path.relative_to(ROOT).as_posix())
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "openai" or mod.startswith("openai."):
                    importers.add(path.relative_to(ROOT).as_posix())
    assert importers == {"app/services/llm_service.py"}, (
        f"禁止在 llm_service 之外直接导入 openai SDK：{sorted(importers)}"
    )


def test_subagents_are_isolated_from_peers_main_and_threads():
    """各专业子 Agent 不得互调、不得导入 TaskMainLoop，也不得自启后台线程写共享状态。"""
    subagents_dir = APP_DIR / "agent" / "subagents"
    role_modules = {p.stem for p in subagents_dir.glob("*_agent.py")}
    assert role_modules == {"search_agent", "analysis_agent", "writing_agent", "check_agent"}

    violations: list[str] = []
    for path in sorted(subagents_dir.glob("*.py")):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        peer_names = role_modules - {path.stem}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "task_main" in alias.name or any(
                        alias.name.endswith(f".{peer}") for peer in peer_names
                    ):
                        violations.append(f"{path.name}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                imported = {a.name for a in node.names}
                if "task_main" in mod or any(peer in mod or peer in imported for peer in peer_names):
                    violations.append(f"{path.name}:{node.lineno} imports from {mod}: {sorted(imported)}")
            elif isinstance(node, ast.Call):
                callee = ast.unparse(node.func)
                if re.search(r"\b(Thread|ThreadPoolExecutor)\b", callee):
                    violations.append(f"{path.name}:{node.lineno} spawns thread via {callee}")
    assert not violations, "子 Agent 隔离边界违例：\n" + "\n".join(violations)


def test_node_requires_and_provides_keys_exist_in_state():
    """所有节点装饰器 @requires/@provides/@optional 声明的字段必须存在于 ResearchAgentState。"""
    state_keys = set(ResearchAgentState.__annotations__)
    missing: list[str] = []
    for path in sorted((APP_DIR / "agent" / "nodes").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                func_name = dec.func.id if isinstance(dec.func, ast.Name) else (
                    dec.func.attr if isinstance(dec.func, ast.Attribute) else ""
                )
                if func_name not in {"requires", "provides", "optional"}:
                    continue
                for arg in dec.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value not in state_keys:
                            missing.append(f"{path.name}:{node.name} @{func_name}({arg.value!r})")
    assert not missing, f"节点契约引用了未在 ResearchAgentState 声明的字段：{missing}"


def test_literal_agent_state_mutations_use_declared_fields():
    fields = ResearchAgentState.__annotations__
    missing = []
    for path in sorted((APP_DIR / "agent").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        seen: set[tuple[int, str]] = set()
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            state_vars = {"state"}
            for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
                if arg.annotation is not None:
                    ann = ast.unparse(arg.annotation).strip("\"'")
                    if "ResearchAgentState" in ann:
                        state_vars.add(arg.arg)
            for node in ast.walk(fn):
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    target, key = node.value, node.slice
                elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr in {"pop", "setdefault"} and node.args):
                    target, key = node.func.value, node.args[0]
                else:
                    continue
                if not isinstance(target, ast.Name) or target.id not in state_vars:
                    continue
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value not in fields:
                    entry = (node.lineno, key.value)
                    if entry not in seen:
                        seen.add(entry)
                        missing.append(f"{path.relative_to(APP_DIR)}:{node.lineno} {key.value}")
    assert not missing, missing


def test_action_contracts_fields_are_explicitly_typed_in_state():
    """action_contracts.CONTRACTS 的输入输出字段必须在 ResearchAgentState 中显式定型且非 Any。"""
    hints = typing.get_type_hints(ResearchAgentState)
    untyped: list[str] = []
    for op, spec in CONTRACTS.items():
        for field in sorted(set(spec.inputs) | set(spec.outputs)):
            if field not in hints or hints[field] is typing.Any:
                untyped.append(f"{op}.{field}")
        schema_for(op, False)
        schema_for(op, True)
    assert not untyped, f"CONTRACTS 包含未在 ResearchAgentState 显式声明或退化为 Any 的字段：{untyped}"


def test_unknown_metadata_defaults_to_none_and_source_citations_never_summed():
    """未知书目元数据默认必须为 None（不得用 0 或空串代替），且严禁对各源引用量求和。"""
    meta = PaperMetadata(paper_id="P1", title="Sample Study")
    assert meta.year is None
    assert meta.doi is None
    assert meta.citation_count is None
    assert meta.citation_count_by_source is None
    assert meta.publication_status.value == "unknown"

    card = PaperCard(paper_id="P1", title="Sample Study")
    assert card.year is None
    assert card.doi is None
    assert card.publication_status in {None, "unknown"} or getattr(card.publication_status, "value", None) == "unknown"

    sum_violations: list[str] = []
    for path in sorted(APP_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sum":
                call_text = ast.unparse(node)
                if "citation_count_by_source" in call_text:
                    sum_violations.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}: {call_text}")
    assert not sum_violations, f"禁止将多源 citation_count_by_source 直接相加：{sum_violations}"


def test_section_revision_grant_rejects_more_than_three_sections():
    """单次 section_revision 授权最多允许 3 个章节，超过 3 个必须拒绝。"""
    state = {
        "session_id": "s-guard",
        "topic": "t",
        "writing_plans": [
            {"sections": [{"id": f"s{i}"} for i in range(1, 5)]}
        ],
        "target_section_ids": ["s1", "s2", "s3", "s4"],
    }
    policy = AuthorizationPolicy()
    grant = policy.issue(
        DelegationRequest(
            agent="writing",
            profile="section_revision",
            goal="revise 3 sections",
            scope={"section_ids": ["s1", "s2", "s3"]},
        ),
        state,
    )
    assert set(grant.scope["section_ids"]) == {"s1", "s2", "s3"}

    with pytest.raises(DelegationAuthorizationError):
        policy.issue(
            DelegationRequest(
                agent="writing",
                profile="section_revision",
                goal="revise 4 sections",
                scope={"section_ids": ["s1", "s2", "s3", "s4"]},
            ),
            state,
        )


@pytest.mark.parametrize(
    ("paragraph_count", "expect_error"),
    [(2, True), (3, False), (5, False), (6, True)],
)
def test_research_background_requires_three_to_five_natural_paragraphs(paragraph_count, expect_error):
    """research_background 交付物必须包含 3–5 个自然段，少于 3 或多于 5 均产生校验错误。"""
    topics = [
        "研究问题在多学科场景下的演进脉络",
        "现有分析框架在跨来源整合时的关键瓶颈",
        "已有实证在边界条件与样本覆盖上的分歧",
        "证据可验证性与方法透明度的现实需求",
        "动态主题归纳对文献综合价值的推动作用",
        "面向未来应用场景的制度与方法衔接挑战",
    ]
    paragraphs = [
        f"{topics[i]}已经引起持续关注 [P1][P2]，不同研究在适用条件和解释边界上形成了互补视角。"
        for i in range(paragraph_count)
    ]
    text = "## 研究背景\n\n" + "\n\n".join(paragraphs)
    plan = {
        "deliverable_type": "research_background",
        "purpose": "概述研究背景与关键脉络",
        "organizing_strategy": "按主题逻辑分层展开",
        "sections": [{"id": "bg", "title": "研究背景", "purpose": "概述研究背景"}],
        "required_elements": [],
    }
    state = {
        "paper_cards": [
            {"paper_id": "P1", "title": "Study One"},
            {"paper_id": "P2", "title": "Study Two"},
        ],
        "selected_papers": [
            {"paper_id": "P1", "title": "Study One"},
            {"paper_id": "P2", "title": "Study Two"},
        ],
    }
    result = validate_deliverable(text, plan, state)
    para_errors = [err for err in result["errors"] if "自然段" in err]
    assert bool(para_errors) is expect_error, f"paragraph_count={paragraph_count}, errors={result['errors']}"


def test_pdf_download_enforces_five_redirect_cap_and_uses_public_transport(monkeypatch):
    """PDF 下载最多允许 5 次重定向（第 6 次拒绝），且 download_pdf.py 不得绕过 request_public_pdf。"""
    import app.core.pdf_transport as transport

    monkeypatch.setattr(transport, "public_target", lambda url: SimpleNamespace(url=url, host="example.com", ip="93.184.216.34", scheme="https", port=443))
    monkeypatch.setattr(transport, "PinnedAdapter", lambda target: object())

    def make_session(redirect_count: int):
        state = {"hops": 0}

        class FakeResponse:
            def __init__(self, status_code: int, location: str | None = None):
                self.status_code = status_code
                self.headers = {"Location": location} if location else {}

            def close(self):
                pass

        class FakeSession:
            def __init__(self):
                self.trust_env = True

            def mount(self, prefix, adapter):
                pass

            def get(self, url, **kwargs):
                if state["hops"] < redirect_count:
                    state["hops"] += 1
                    return FakeResponse(302, f"https://example.com/hop-{state['hops']}.pdf")
                return FakeResponse(200)

            def close(self):
                pass

        return FakeSession

    monkeypatch.setattr(transport.requests, "Session", make_session(5))
    resp = request_public_pdf("https://example.com/start.pdf", timeout=(1, 1), headers={})
    assert resp.status_code == 200
    resp.close()

    monkeypatch.setattr(transport.requests, "Session", make_session(6))
    with pytest.raises(PDFDownloadError, match="redirect limit"):
        request_public_pdf("https://example.com/start.pdf", timeout=(1, 1), headers={})

    # AST 校验：download_pdf.py 不得直接调用 requests.get / requests.Session
    dl_path = APP_DIR / "tools" / "download_pdf.py"
    tree = ast.parse(dl_path.read_text(encoding="utf-8-sig"), filename=str(dl_path))
    direct_calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            if re.search(r"\brequests\.(get|post|head|request|Session)\b", callee):
                direct_calls.append(f"{dl_path.name}:{node.lineno}: {callee}")
    assert not direct_calls, f"download_pdf.py 不得绕过 request_public_pdf 直接调用 requests：{direct_calls}"


def test_pgvector_has_no_ann_indexes_and_no_import_time_db_calls():
    """向量迁移 DDL 禁止创建近似索引（ivfflat/hnsw），pgvector_store 禁止在导入期连接数据库。"""
    sql_dir = ROOT / "migrations" / "vectorstore"
    ann_hits: list[str] = []
    for sql_file in sorted(sql_dir.glob("*.sql")):
        text = sql_file.read_text(encoding="utf-8-sig")
        if re.search(r"USING\s+(ivfflat|hnsw)\b", text, re.I):
            ann_hits.append(sql_file.name)
    assert not ann_hits, f"pgvector 迁移禁止引入近似索引（须保持精确余弦排序）：{ann_hits}"

    store_path = APP_DIR / "storage" / "pgvector_store.py"
    tree = ast.parse(store_path.read_text(encoding="utf-8-sig"), filename=str(store_path))
    top_level_db_calls: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                callee = ast.unparse(node.func)
                if re.search(r"\b(create_engine|connect|migrate|psycopg)\b", callee):
                    top_level_db_calls.append(f"line {node.lineno}: {callee}")
    assert not top_level_db_calls, f"pgvector_store 不得在模块导入期执行 DB 连接或迁移：{top_level_db_calls}"


def test_full_writing_prompt_places_static_rules_before_dynamic_inputs():
    """主写作 Prompt（WRITER_PROMPT）必须先放稳定规则再放动态研究材料，以保持前缀缓存友好。"""
    first_dynamic = min(
        WRITER_PROMPT.index("{spec_json}"),
        WRITER_PROMPT.index("{plan_json}"),
        WRITER_PROMPT.index("{claims_json}"),
    )
    assert first_dynamic > len(WRITER_PROMPT) // 2, (
        "WRITER_PROMPT 的动态研究材料占位符前移到了规则前半段，破坏前缀缓存边界"
    )


def test_canonical_example_requests_match_public_schema_and_contain_no_secrets():
    """examples/*.json 公开请求示例必须通过 AgentRequest 校验且不含真实密钥。"""
    secret_re = re.compile(r"(sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,})")
    validated_requests = 0
    for path in sorted((ROOT / "examples").glob("*.json")):
        raw = path.read_text(encoding="utf-8-sig")
        assert not secret_re.search(raw), f"示例文件疑似包含密钥：{path.name}"
        payload = json.loads(raw)
        if isinstance(payload, dict) and "request" in payload:
            AgentRequest.model_validate(payload["request"])
            assert "expected" in payload, f"示例请求缺少 expected 校验说明：{path.name}"
            validated_requests += 1
    assert validated_requests >= 4


def test_migrate_agent_runtime_creates_all_runtime_tables():
    """scripts/migrate_agent_runtime.py 必须创建 models.py 中声明的全部执行运行时表。"""
    from scripts.migrate_agent_runtime import migrate

    engine = create_engine("sqlite:///:memory:")
    migrate(engine)
    created = set(inspect(engine).get_table_names())
    # research_sessions / research_artifacts / research_jobs 属于既有会话业务表，
    # 其余全部 research_* 表由 migrate_agent_runtime 负责幂等建表。
    non_runtime_research_tables = {"research_sessions", "research_artifacts", "research_jobs"}
    expected_runtime_tables = {
        name for name in Base.metadata.tables if name.startswith("research_")
    } - non_runtime_research_tables
    missing = sorted(expected_runtime_tables - created)
    assert not missing, f"scripts/migrate_agent_runtime.py 遗漏运行时表：{missing}"


def test_no_unused_top_level_imports_in_guarded_core_modules():
    """静态检查核心工具模块与 react_context 不残留未使用的 typing/stdlib 顶层导入。"""
    # WHY: 将评估中复现的未使用导入（如重构后残留 from typing import Any）固化为可执行静态检查。
    guarded_files = [
        APP_DIR / "core" / "token_estimation.py",
        APP_DIR / "agent" / "react_context.py",
        APP_DIR / "agent" / "delivery.py",
    ]
    # 允许作为显式重导出 API 对外暴露的符号
    reexport_allowlist = {
        "app/agent/react_context.py": {"encode", "estimate_tokens"},
    }
    unused: list[str] = []
    for path in guarded_files:
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        used_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used_names.add(node.id)
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    local = alias.asname or alias.name.split(".")[0]
                    if local not in used_names and local not in reexport_allowlist.get(rel, set()):
                        unused.append(f"{rel}:{stmt.lineno}: unused import {local!r}")
    assert not unused, "检测到未使用的顶层导入：\n" + "\n".join(unused)


def test_tracked_markdown_links_and_paths_are_valid():
    """所有保留的公开 Markdown 文档中的相对链接必须指向存在文件，且不得指向本地忽略目录。"""
    import subprocess

    out = subprocess.check_output(["git", "ls-files", "*.md"], cwd=str(ROOT), text=True)
    # 过滤已被删除但尚未暂存的文档
    md_files = [ROOT / line.strip() for line in out.splitlines() if line.strip() and (ROOT / line.strip()).exists()]
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    forbidden_local_prefixes = ("data/", ".local-docs/", "docs/local/")
    broken: list[str] = []
    for md in md_files:
        rel_md = md.relative_to(ROOT).as_posix()
        # 历史归档 docs/validation/2026-*.md 为不可变时间点记录，仅校验活跃入口文档与指南
        if rel_md.startswith("docs/validation/") and md.name != "README.md":
            continue
        text = md.read_text(encoding="utf-8-sig")
        for m in link_re.finditer(text):
            raw = m.group(1).strip()
            if not raw or raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_part = raw.split("#", 1)[0].strip()
            if not target_part:
                continue
            resolved = (md.parent / target_part).resolve()
            try:
                rel_target = resolved.relative_to(ROOT.resolve()).as_posix()
            except ValueError:
                broken.append(f"{rel_md} -> {raw} (escapes repo)")
                continue
            if rel_target.startswith(forbidden_local_prefixes):
                broken.append(f"{rel_md} -> {raw} (points to gitignored local dir)")
            elif not resolved.exists():
                broken.append(f"{rel_md} -> {raw} (missing target)")
    assert not broken, "检测到失效或指向本地忽略目录的 Markdown 链接：\n" + "\n".join(broken)

def test_core_validators_are_not_replaced_with_synthetic_results():
    validators = {
        "_verify_generated_draft", "final_answer_node", "global_evidence_gate_node",
        "handle_validate_result", "build_check_report", "check_is_current", "diagnose_evidence_gaps_node",
        "recovery_controller_node", "decide_recovery", "decide_generation_recovery",
        "claim_evidence_gate_node", "evaluate_global_sufficiency", "enforce_claim_evidence_gate",
        "verify_review_claims", "validate_deliverable", "validate_final_review_integrity",
        "_apply_final_quality_gate", "_check_claim_citation_consistency", "_claim_alignment_check",
        "_validate_rewritten_section", "validate_research_state_invariants", "validate_claim_support",
        "validate_claim_citation_consistency", "check_generation_readiness", "check_deliverable_readiness",
    }
    violations = []
    for path in sorted((ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for test in ast.walk(tree):
            if not isinstance(test, ast.FunctionDef):
                continue
            failures = {
                fn.name for fn in test.body if isinstance(fn, ast.FunctionDef)
                and len(fn.body) == 1 and isinstance(fn.body[0], ast.Raise)
            }
            for call in ast.walk(test):
                if not isinstance(call, ast.Call) or not call.args:
                    continue
                target = ast.unparse(call.func)
                if not target.endswith(("setattr", "patch", "patch.object")):
                    continue
                index = 0 if isinstance(call.args[0], ast.Constant) else 1
                if len(call.args) <= index:
                    continue
                attr = call.args[index]
                if not isinstance(attr, ast.Constant) or not isinstance(attr.value, str):
                    continue
                name = attr.value.split(".")[-1]
                if name not in validators:
                    continue
                replacement = call.args[index + 1] if len(call.args) > index + 1 else None
                if isinstance(replacement, ast.Name) and replacement.id in failures:
                    continue
                violations.append(f"{path.relative_to(ROOT)}:{call.lineno} {name}")
    assert not violations, violations
