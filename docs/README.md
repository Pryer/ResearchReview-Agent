# 文档导航

从安装、配置和第一个研究请求开始，见 [项目 README](../README.md)。一次请求如何在 Main、专业 Agent 和质量门禁之间流转，见 [委派流程图](core/assets/research-review-flow.svg)；架构分层与核心不变量由 `tests/test_architecture_boundaries.py`、`tests/test_runtime_retirement.py` 和 `tests/test_doc_invariants_guard.py` 直接以可执行代码守卫。

## 使用指南与验证记录

| 目录 | 文档 |
| --- | --- |
| `guides/` 界面与会话 | [前端操作](guides/CHAT_FRONTEND_GUIDE.md) · [多轮会话和中断恢复](guides/multi_turn_research.md) |
| `guides/` 环境和配置 | [分层检索配置](guides/hierarchical-rag-migration.md) · [Windows Conda 与 pgvector](guides/windows-conda-pgvector.md) |
| `guides/` 诊断和审查 | [HTML 运行报告](guides/execution-reports.md) · [原文字段审查](guides/field-review-workflow.md) · [真实任务验收流程](guides/real-e2e-audit.md) |
| `validation/` 历史验证记录 | [验证索引](validation/README.md) · [公开变更摘要](../CHANGELOG.md) |

## 当前已知局限

- 正式综述质量与 Check 的结论仍需系统性的独立人工评估，验收方法见 [真实任务验收流程](guides/real-e2e-audit.md)。
- Search 与 Analysis 的局部运行策略已有 [离线发布链路回归](../tests/test_v2_frozen_business.py)。不同策略的质量、成本和延迟还缺少同条件对比。
- SQLite 运行时按同一会话同一时刻只有一个执行者设计。多机部署所需的分布式预算协调尚未验证。

## GitHub 收录范围

上表中的目录随仓库发布。`.local-docs/`、`docs/local/` 和 `docs/change-log.md` 仅保存在本地并由 `.gitignore` 排除。
