# 文档导航

从安装、配置和第一个研究请求开始，见[项目 README](../README.md)。一次请求如何在 Main、专业 Agent 和质量门禁之间流转，见[架构总览](../ARCHITECTURE.md)和[委派流程图](core/assets/research-review-flow.svg)。

## 核心文档

| 想了解 | 文档 |
| --- | --- |
| 模块职责、一次请求的执行路径 | [分层架构](core/architecture.md) · [研究工作流](core/research-workflow.md) |
| Main 与专业 Agent 的角色、上下文和委派 | [上下文与委派](core/agent-context-architecture.md) |
| 执行状态、事务、恢复与缓存 | [运行机制](core/agent-runtime-and-cache.md) |
| 原文证据、来源身份与主张支持 | [证据模型](core/evidence-model.md) · [证据正确性](core/evidence-correctness.md) |
| 写作前门禁、草稿交付与独立核验 | [质量门禁](core/quality-gates.md) · [草稿与增量检索](core/draft-delivery-and-incremental-retrieval.md) · [Check Agent](core/check-agent-and-feedback.md) |
| 核验失败后的补证、修订和复验 | [Main 质量恢复](core/main-quality-feedback-loop.md) |
| 已知局限与尚未完成的验证 | [已知开放问题](ISSUES.md) |

## 使用指南与参考

| 目录 | 文档 |
| --- | --- |
| `guides/` 界面与会话 | [前端操作](guides/CHAT_FRONTEND_GUIDE.md) · [多轮会话和中断恢复](guides/multi_turn_research.md) |
| `guides/` 环境和配置 | [分层检索配置](guides/hierarchical-rag-migration.md) · [Windows Conda 与 pgvector](guides/windows-conda-pgvector.md) |
| `guides/` 诊断和审查 | [HTML 运行报告](guides/execution-reports.md) · [原文字段审查](guides/field-review-workflow.md) · [真实任务验收流程](guides/real-e2e-audit.md) |
| `reference/` 检索和运行机制 | [来源故障策略](reference/retrieval-failure-policy.md) · [全文抽取](reference/full-text-extraction.md) · [向量索引与运维](reference/vector-index.md) · [下载、核验与报告边界](reference/runtime-boundaries.md) |
| `reference/` 评测和数据 | [评测报告](reference/benchmarks.md) · [主张核验样本导出](reference/claim-verifier-datasets.md) |
| `validation/` 验证记录 | [验证索引](validation/README.md) · [公开变更摘要](../CHANGELOG.md) |

## GitHub 收录范围

上表中的目录随仓库发布。`docs/local/` 保存退役文档、阶段性计划、私人材料和本地预览，`docs/change-log.md` 是本地开发流水。这两处由 `.gitignore` 排除。
