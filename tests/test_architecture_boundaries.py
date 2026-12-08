"""架构分层边界与导入期无环的静态回归守卫（棘轮基线，只许缩减、不许新增）。

与 ``tests/test_runtime_retirement.py``（退役运行时边界）及
``tests/test_tool_execution.py``（副作用工具边界）互补，使用 AST 静态扫描
``app/`` 的内部导入关系，区分两种口径：

1. **导入期依赖（import-time）**：模块顶层导入（不含 ``if TYPE_CHECKING:``）。
   决定模块加载顺序；全仓保持 0 导入期循环依赖。
2. **逻辑依赖（lazy-only）**：仅出现在函数/方法体内的延迟导入（不含已在顶层
   出现的边）。反映实际耦合面。

重构（如执行内核下沉、仓储层瘦身、大模块拆分）消除历史违例后，测试会提示
从下方基线白名单中删除已消除的条目，防止反向依赖回流。
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"

# 源层 -> 禁止依赖的 app.<layer> 目标层集合。
# WHY: 只约束方向明确的低层与中低层边界；services 内部同时包含应用编排与
# 运行支撑，在未拆分前不强制 services 与 agent/tools 的单向约束。
FORBIDDEN_LAYER_TARGETS: dict[str, frozenset[str]] = {
    "core": frozenset(
        {
            "runtime_kernel",
            "schemas",
            "utils",
            "prompt",
            "database",
            "clients",
            "storage",
            "deliverables",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "runtime_kernel": frozenset(
        {
            "schemas",
            "utils",
            "prompt",
            "database",
            "clients",
            "storage",
            "deliverables",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "schemas": frozenset(
        {
            "utils",
            "prompt",
            "database",
            "clients",
            "storage",
            "deliverables",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "utils": frozenset(
        {
            "prompt",
            "database",
            "clients",
            "storage",
            "deliverables",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "prompt": frozenset(
        {
            "database",
            "clients",
            "storage",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "database": frozenset(
        {
            "prompt",
            "deliverables",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "clients": frozenset(
        {
            "prompt",
            "database",
            "deliverables",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "storage": frozenset(
        {
            "prompt",
            "database",
            "deliverables",
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "deliverables": frozenset(
        {
            "tools",
            "services",
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
    "tools": frozenset(
        {
            "agent",
            "api",
            "frontend",
            "main",
        }
    ),
}

# R1 基线：导入期（顶层 import）分层违例已清零（R0 基线 13 条 → 0 条）。
# 棘轮规则：只允许保持为 0，禁止新增任何低层→高层顶层依赖。
IMPORT_TIME_LAYER_VIOLATION_BASELINE: frozenset[tuple[str, str]] = frozenset()

# R3-3 基线：仅出现在函数/方法体内的逻辑分层违例（R0 30 → R1 20 → R2 8 → R3-3 7 → 6；deliverables→agent 与 tools→agent 已清零）。
# 棘轮规则：只允许删减，不允许新增。
LAZY_ONLY_LAYER_VIOLATION_BASELINE: frozenset[tuple[str, str]] = frozenset(
    {
        ("app.clients.diagnostics", "app.tools.search_papers"),
        ("app.core.retry_policy", "app.runtime_kernel"),
        ("app.deliverables.renderers.base_renderer", "app.services.section_recovery_cache"),
        ("app.deliverables.renderers.base_renderer", "app.services.writer_support"),
        ("app.deliverables.renderers.base_renderer", "app.tools.validate_deliverable"),
        ("app.schemas.check_schema", "app.agent.action_registry"),
    }
)


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer_of(module: str) -> str:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[0] == "app" else parts[0]


def _resolve_module(target: str, known_modules: set[str]) -> str:
    current = target
    while current and current not in known_modules:
        current = ".".join(current.split(".")[:-1])
    return current


def _extract_module_imports(
    source_text: str,
    module: str,
    *,
    is_init: bool,
    known_modules: set[str],
    filename: str = "<string>",
) -> tuple[set[str], set[str]]:
    """返回单个模块的 (导入期目标集合, 仅函数内延迟导入目标集合)。"""
    tree = ast.parse(source_text, filename=filename)
    top_targets: set[str] = set()
    lazy_targets: set[str] = set()

    def walk(node: ast.AST, *, in_func: bool = False, in_type_checking: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.iter_child_nodes(node):
                walk(child, in_func=True, in_type_checking=in_type_checking)
            return
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            for child in node.body:
                walk(child, in_func=in_func, in_type_checking=True)
            for child in node.orelse:
                walk(child, in_func=in_func, in_type_checking=in_type_checking)
            return

        raw_targets: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "app" or alias.name.startswith("app."):
                    raw_targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                pkg = module.split(".") if is_init else module.split(".")[:-1]
                pkg = pkg[: max(0, len(pkg) - (node.level - 1))]
                base = ".".join(pkg + ([node.module] if node.module else []))
            if base == "app" or base.startswith("app."):
                for alias in node.names:
                    candidate = f"{base}.{alias.name}"
                    # WHY: `from app.agent import graph` 指向子模块 app.agent.graph，
                    # 不能归并到包 __init__，否则会扭曲依赖边和环路统计。
                    raw_targets.append(candidate if candidate in known_modules else base)

        if not in_type_checking:
            for raw in raw_targets:
                resolved = _resolve_module(raw, known_modules)
                if not resolved or resolved == module:
                    continue
                if in_func:
                    lazy_targets.add(resolved)
                else:
                    top_targets.add(resolved)

        for child in ast.iter_child_nodes(node):
            walk(child, in_func=in_func, in_type_checking=in_type_checking)

    walk(tree)
    return top_targets, lazy_targets - top_targets


def _scan_app_import_graph(
    root: Path = ROOT,
    app_dir: Path = APP_DIR,
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    files = sorted(app_dir.rglob("*.py"))
    known_modules = {_module_name(path, root) for path in files}
    top_graph: dict[str, set[str]] = {mod: set() for mod in known_modules}
    lazy_only_graph: dict[str, set[str]] = {mod: set() for mod in known_modules}

    for path in files:
        mod = _module_name(path, root)
        top_targets, lazy_only = _extract_module_imports(
            path.read_text(encoding="utf-8-sig"),
            mod,
            is_init=path.name == "__init__.py",
            known_modules=known_modules,
            filename=str(path),
        )
        top_graph[mod] = top_targets
        lazy_only_graph[mod] = lazy_only

    return top_graph, lazy_only_graph


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """使用 Tarjan 算法查找大小 > 1 的强连通分量。"""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)

        for target in sorted(graph.get(node, ())):
            if target not in indices:
                strongconnect(target)
                lowlink[node] = min(lowlink[node], lowlink[target])
            elif target in on_stack:
                lowlink[node] = min(lowlink[node], indices[target])

        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                cycles.append(sorted(component))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return cycles


def _collect_forbidden_edges(graph: dict[str, set[str]]) -> set[tuple[str, str]]:
    violations: set[tuple[str, str]] = set()
    for src, targets in graph.items():
        forbidden = FORBIDDEN_LAYER_TARGETS.get(_layer_of(src))
        if not forbidden:
            continue
        for dst in targets:
            if _layer_of(dst) in forbidden:
                violations.add((src, dst))
    return violations


def test_no_import_time_module_cycles():
    """全仓导入期依赖必须保持 0 循环依赖。"""
    top_graph, _ = _scan_app_import_graph()
    cycles = _find_cycles(top_graph)
    assert not cycles, f"发现导入期循环依赖（允许值为 0）：{cycles}"


def test_import_time_layer_boundaries_ratchet():
    """导入期跨层反向依赖只许减少，禁止新增；消除后须同步缩减基线白名单。"""
    top_graph, _ = _scan_app_import_graph()
    actual = _collect_forbidden_edges(top_graph)

    added = sorted(actual - IMPORT_TIME_LAYER_VIOLATION_BASELINE)
    stale = sorted(IMPORT_TIME_LAYER_VIOLATION_BASELINE - actual)

    assert not added, (
        "检测到新增的导入期分层违例，请勿引入低层→高层顶层依赖：\n"
        + "\n".join(f"  {src} -> {dst}" for src, dst in added)
    )
    assert not stale, (
        "以下导入期分层违例已消除，请从 IMPORT_TIME_LAYER_VIOLATION_BASELINE 删除以锁定进展：\n"
        + "\n".join(f"  {src} -> {dst}" for src, dst in stale)
    )


def test_lazy_only_layer_boundaries_ratchet():
    """函数内延迟导入的跨层反向依赖只许减少，禁止新增；消除后须同步缩减基线白名单。"""
    _, lazy_only_graph = _scan_app_import_graph()
    actual = _collect_forbidden_edges(lazy_only_graph)

    added = sorted(actual - LAZY_ONLY_LAYER_VIOLATION_BASELINE)
    stale = sorted(LAZY_ONLY_LAYER_VIOLATION_BASELINE - actual)

    assert not added, (
        "检测到新增的函数内分层违例，请勿通过延迟 import 绕过分层边界：\n"
        + "\n".join(f"  {src} -> {dst}" for src, dst in added)
    )
    assert not stale, (
        "以下函数内分层违例已消除，请从 LAZY_ONLY_LAYER_VIOLATION_BASELINE 删除以锁定进展：\n"
        + "\n".join(f"  {src} -> {dst}" for src, dst in stale)
    )


def test_layer_boundary_scanner_detects_violations_cycles_and_ignores_type_checking():
    """验证静态扫描器能准确区分顶层/延迟导入、相对导入、TYPE_CHECKING 与循环依赖。"""
    known = {
        "app.core.alpha",
        "app.database.repo",
        "app.services.svc",
        "app.agent",
        "app.agent.graph",
    }
    sample_core = """
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from app.services.svc import SomeType
from app.agent import graph

def helper():
    from ..database import repo
    return repo
"""
    top_targets, lazy_only = _extract_module_imports(
        sample_core,
        "app.core.alpha",
        is_init=False,
        known_modules=known,
    )
    assert top_targets == {"app.agent.graph"}
    assert lazy_only == {"app.database.repo"}

    top_violations = _collect_forbidden_edges({"app.core.alpha": top_targets})
    lazy_violations = _collect_forbidden_edges({"app.core.alpha": lazy_only})
    assert top_violations == {("app.core.alpha", "app.agent.graph")}
    assert lazy_violations == {("app.core.alpha", "app.database.repo")}

    cycles = _find_cycles(
        defaultdict(
            set,
            {
                "app.core.alpha": {"app.database.repo"},
                "app.database.repo": {"app.core.alpha"},
                "app.services.svc": set(),
            },
        )
    )
    assert cycles == [["app.core.alpha", "app.database.repo"]]


def test_api_layer_does_not_import_database_internals():
    """API 路由层只能经 app.database.db 获取 Session 依赖，不得直接导入 ORM 或仓储。"""
    top_graph, lazy_only_graph = _scan_app_import_graph()
    allowed_db_modules = {"app.database.db"}
    violations: list[tuple[str, str]] = []
    for graph in (top_graph, lazy_only_graph):
        for src, targets in graph.items():
            if _layer_of(src) != "api":
                continue
            for dst in targets:
                if _layer_of(dst) == "database" and dst not in allowed_db_modules:
                    violations.append((src, dst))
    assert not violations, (
        "API 层禁止直接依赖 app.database 内部模型或仓储（请改经 app.services）：\n"
        + "\n".join(f"  {src} -> {dst}" for src, dst in sorted(violations))
    )
