"""路线验证、聚类、综述与交付物生成节点包。

WHY: 原文件 app/agent/nodes/synthesis.py（2316 行）按职责拆分为本包下的 5 个子模块
（taxonomy / citation_allocation / deliverable_generation / quality_gate / final_answer），
见 docs/ISSUES.md 和 workspace里的 refactor_plan_graph_controller_synthesis.md 方案。本文件
显式重新导出全部公共符号，保证 ``from app.agent.nodes.synthesis import X`` 这类现有导入
语句完全不受影响；同时 ``get_settings`` / ``get_review_threshold_policy`` /
``_apply_final_quality_gate`` 三个符号在本包命名空间里保持可被
``monkeypatch.setattr("app.agent.nodes.synthesis.xxx", ...)`` 正常打补（对应
tests/test_generation_quality_gate.py 和 tests/test_writing_action_boundaries.py 里已有的
测试写法）——具体实现见 quality_gate.py / final_answer.py 内部的局部导入注释。
"""

from __future__ import annotations

from app.core.config import get_review_threshold_policy, get_settings

from app.agent.nodes.synthesis.taxonomy import (
    validate_routes_node,
    cluster_node,
    _remediate_invalid_taxonomy,
)
from app.agent.nodes.synthesis.citation_allocation import (
    _global_deliverable_citation_quotas,
    _citation_allocation_budget,
    _claim_authorized_paper_ids,
    _is_two_part_background_status_request,
    _backfill_global_citation_union,
    _plan_citation_allocation,
    _citation_section_fit_score,
)
from app.agent.nodes.synthesis.deliverable_generation import (
    _with_display_number,
    generate_deliverables_node,
)
from app.agent.nodes.synthesis.quality_gate import (
    _apply_final_quality_gate,
    _global_gate_warning_banner,
)
from app.agent.nodes.synthesis.final_answer import (
    final_answer_node,
    _assemble_answer,
)

__all__ = [
    "get_review_threshold_policy",
    "get_settings",
    "validate_routes_node",
    "cluster_node",
    "_remediate_invalid_taxonomy",
    "_global_deliverable_citation_quotas",
    "_citation_allocation_budget",
    "_claim_authorized_paper_ids",
    "_is_two_part_background_status_request",
    "_backfill_global_citation_union",
    "_plan_citation_allocation",
    "_citation_section_fit_score",
    "_with_display_number",
    "generate_deliverables_node",
    "_apply_final_quality_gate",
    "_global_gate_warning_banner",
    "final_answer_node",
    "_assemble_answer",
]
