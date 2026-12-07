# 已知开放问题（Known Open Issues）

> 本文件集中索引当前代码里"已知但尚未关闭"的局限与未完成项，供只读代码的
> 贡献者快速定位，而不必先翻完 `docs/validation/*.md` 才能发现它们存在。
> 遵循 `AGENTS.md` 的文档职责划分：本文件解释"现在还有什么已知缺口"，
> 不是变更记录（见 `docs/change-log.md`）也不是产品说明（见根目录
> `README.md`）。

更新本文件的规则：当某条已知问题被实际关闭（有对应验证记录或代码修复）时，
在这里删除对应条目并在 `docs/change-log.md` 追加说明；新发现的已知局限，
先在这里登记一行索引，再决定是否需要更详细的验证记录。

---

## 1. 正式综述质量评估尚未完成

**现状**：`docs/core/architecture.md` 结尾明确写道"Formal review quality,
independent human review and strategy comparisons remain open"
（正式综述质量评估、独立人工评审与策略对比仍是未完成项）。自动化回归套件
（v2 发布时 `rragent` 含原生 pgvector 共 2,769 项；2026-12-07 架构重构后离线全量
2,921 项通过、17 项跳过）验证的是流程正确性与证据链约束，不等同于对最终综述
文本质量的系统性人工评分。

**影响范围**：`final_answer_node`（`app/agent/nodes/synthesis/final_answer.py`）产出的正文
质量、`Check` 角色（`app/agent/checking.py`）的自动核验结论，均未经过独立
人工评审的系统性抽样校验。

**相关验证记录**：
- [真实环境验证](validation/2026-11-18-v2-live-closeout.md)
- [旧运行时迁移记录](validation/2026-11-18-v2-runtime-retirement.md)

## 2. 局部策略（`agent_v2_local_strategy` / `agent_v2_analysis_strategy`）尚无对比评测

**现状**：`app/core/config.py` 中 `agent_v2_local_strategy`
（`deterministic`/`react`）与 `agent_v2_analysis_strategy`
（`inherit`/`deterministic`/`react`/`plan_and_act`）两个 feature flag 允许切换
Search/Analysis 阶段的局部执行策略，但代码与文档中都没有不同策略组合之间的
质量/成本/延迟系统性对比数据——"strategy comparisons remain open" 里提到的
正是这组对比。

**2026-12-02 复核更正**：此前版本曾写"目前默认值是唯一经过端到端测试验证过完整
发布门禁的组合，切换到其他策略不会被测试拦截但没有同等覆盖率保证"——该说法已过时，
经核实不准确。`tests/test_v2_frozen_business.py` 的
`test_frozen_four_role_chain_honors_actual_publication_gates` 实际用
`@pytest.mark.parametrize` 同时覆盖 `local` in (`deterministic`/`react`/
`plan_and_act`) 与 `native` in (`False`/`True`) 两个维度，共 6 种组合，三种
策略设置下 JSON 与原生工具调用两种模式均有端到端发布门禁覆盖。真正缺失的不是
测试覆盖，而是这些策略组合之间的质量/成本/延迟系统性对比数据。

**相关代码**：`app/core/config.py:agent_v2_local_strategy`、
`app/core/config.py:agent_v2_analysis_strategy`（已加注释指向本文件）。

## 3. SQLite 并发模型假设"单会话单执行者"，未设计多进程/多机水平扩展

**现状**：`app/services/durable_runtime.py`（依赖 `app/database/runtime_repository.py` 的底层 SQLite 租约时钟与取消原语）的租约（lease）+ 乐观锁（CAS）
模型，以及 `app/database/db.py` 对 SQLite 的 WAL 配置，均建立在"同一会话
只有一个执行者、单文件数据库"的假设上。若后续需要把后台任务 worker
水平扩展到多进程或多机器，现在基于 `threading.RLock()` + 进程内
`ContextVar`（`app/runtime_kernel/context.py`）的账本实现将不再适用，需要重新设计为跨进程的分布式预算账本。

**相关代码**：`app/services/durable_runtime.py`、`app/database/runtime_repository.py`、`app/runtime_kernel/context.py`、`app/database/db.py`。

---

## 4. `app/core/config.py` 配置项高度集中，暂未拆分为独立配置分组

**现状**：`Settings`（`app/core/config.py`）单个类承载 300+ 配置项，覆盖 LLM、
外部检索 API、CNKI、检索排序与重排、语言分支、详情抓取/PDF/向量索引、分类
归纳与检索精化、证据恢复与兜底发布、路线验证与主张/证据阈值、全局证据门等
十余个逻辑域。`settings.xxx` 的扁平访问方式在 `app/` 下被 68 个文件直接引用，
真正拆分为嵌套 `BaseSettings`（如 `settings.cnki.enabled`）需要同步改动调用点
与环境变量绑定，是一次机械改动面很大的变更，收益主要是审阅与交叉影响排查
成本下降，不改变任何运行时行为。

**已完成的零风险第一步（2026-12-01）**：在 `Settings` 内部按逻辑域补全了
纯注释的子分节标记（"检索与任务调度""语言分支""详情抓取/PDF/向量索引"
"分类归纳与检索精化""证据恢复与兜底发布""路线验证与主张/证据阈值"等），
不改变任何字段名、环境变量名或调用点。方便只读代码的贡献者快速定位某个
配置项属于哪个逻辑域。见下方速查表。

**阶段1已完成（2026-12-01）**：在 `Settings` 上新增了 11 个只读分组视图
`@property`（`app_view`、`external_retrieval_api_view`、`cnki_view`、
`database_view`、`task_scheduling_view`、`retrieval_ranking_view`、
`language_branch_view`、`metadata_pdf_vector_view`、
`taxonomy_refinement_view`、`evidence_recovery_view`、
`global_evidence_gate_view`），每个返回一个 frozen dataclass，内部仍读取
同一批扁平字段（如 `settings.cnki_view.enabled` 底层就是
`settings.cnki_enabled`），不缓存、不改变现有字段名或环境变量名。"路线
验证与主张/证据阈值"域已有等价实现（`ReviewThresholdPolicy` /
`get_review_threshold_policy()`），未重复建设。回归测试见
`tests/test_config_views.py`。新代码可以选择使用分组视图，旧代码的
`settings.xxx` 扁平访问方式完全不受影响、无需迁移。

**尚未做、且暂不计划做的**：把这些逻辑域拆分为真正独立的嵌套 `BaseSettings`
对象。如果未来确实需要做，建议：
- 优先用 `env_prefix` 模式（见下方"CNKI 域试点"），而不是逐字段
  `validation_alias`——前者只需在子配置类的 `model_config` 里写一行
  `env_prefix="CNKI_"`，pydantic-settings 会自动把该类的每个字段名加上
  前缀映射到环境变量，无需为 16 个字段逐一声明别名，也不容易漏改；
- 按"调用点文件数最少的域先迁移"排序（例如 CNKI 相关字段虽有约 20 处
  引用，但集中在 `app/clients/cnki_client.py` 一个文件内，适合先试点）；
- 每迁移完一个域立刻跑一次全量 `pytest`，不要攒到最后一次性验证。

**阶段2试点：CNKI 域已完成真实迁移（2026-12-01）**。这是 13 个逻辑域中
第一个、也是目前唯一完成真实嵌套拆分的域，用作验证迁移方案本身是否可行
的试点。实现：
- 新增 `CNKISettings(BaseSettings)`，`model_config` 设置
  `env_prefix="CNKI_"`；16 个字段名去掉原来的 `cnki_` 前缀（如
  `cnki_enabled` → `enabled`），pydantic-settings 用 `env_prefix` 自动把
  `enabled` 映射回环境变量 `CNKI_ENABLED`，`max_pages` 映射回
  `CNKI_MAX_PAGES`，依此类推——**环境变量名与 `.env`/`.env.example` 完全
  不用改**。
- `Settings` 上原来的 16 个 `cnki_*` 扁平字段已删除，改为
  `cnki: CNKISettings = Field(default_factory=CNKISettings)`。
- `settings.cnki_view` 保留为指向 `settings.cnki` 的向后兼容别名（两者是
  同一个对象，不是拷贝），阶段1期间写的代码不用动。
- 调用点改动：`app/clients/cnki_client.py`（约20处）、
  `app/tools/search_papers.py`（1处）全部从 `settings.cnki_enabled` 改为
  `settings.cnki.enabled` 这种写法。
- **实际改动面比最初估计大一倍以上**：最初以为约20处生产代码引用，实际
  排查后发现还有分散在 8 个测试文件里约 30 余处
  `monkeypatch.setattr(obj, "cnki_enabled", ...)` 这类字符串形式的属性名
  引用，以及 1 个诊断脚本（`scripts/e2e_reporting.py`）用字符串列表做
  `getattr(settings, name)`。这些全部需要同步改为
  `monkeypatch.setattr(obj.cnki, "enabled", ...)` 或显式构造。**后续域
  迁移前必须先搜索 `monkeypatch.setattr` 和任何 `getattr(settings, "...")`
  模式，不能只统计生产代码里的属性访问次数**，否则会低估真实改动面。
- 回归测试：`tests/test_config_views.py`（新增了
  `test_cnki_settings_env_prefix_preserves_original_env_var_names`
  验证 env_prefix 行为本身）。
- 已知的、可接受的次要副作用：`scripts/e2e_reporting.py` 里
  `settings.model_dump(mode="json")` 现在会把 `cnki` 导出为嵌套字典而不是
  扁平键，这会改变 `effective_behavior_sha256` 这个诊断摘要的哈希值（纯
  因 schema 变化，不是配置值变化）；该摘要只用于离线报告比对，没有测试
  或代码依赖其具体数值，已通过显式补写 `values["cnki_enabled"]` 保持该
  报告对外导出的键名不变。

**配置项逻辑分组速查表**（对应 `app/core/config.py` 内的子分节注释）：

| 逻辑域 | 字段名前缀（示例） | 大致字段数 |
| --- | --- | --- |
| 应用基础 | `app_`、`cors_`、`frontend_api_base_url` | ~6 |
| LLM 与主循环预算 | `llm_`、`agent_context_`、`agent_main_`、`agent_execution_`、`agent_finalization_`、`agent_v2_` | ~45 |
| 外部检索 API（arXiv/S2/Crossref/OpenAlex） | `semantic_scholar_`、`arxiv_`、`crossref_`、`openalex_` | ~16 |
| CNKI（知网）Selenium 客户端 ✅已完成阶段2真实迁移 | `settings.cnki.*`（原 `cnki_` 扁平前缀，现已替换为嵌套对象） | ~16 |
| 数据库与存储路径 | `database_url`、`*_save_dir`、`*_dir`、`library_import_dir` | ~8 |
| 检索与任务调度 | `default_*`、`enable_pdf_pipeline`、`enable_llm_*`、`max_search_keywords`、`rerank_*`、`paper_screening_*`、`search_*`、`research_job_*` | ~22 |
| 检索排序与重排 | `retrieval_` | ~20 |
| 中英文双分支排名 | `language_branch_` | ~9 |
| 详情抓取/PDF下载/卡片抽取与向量索引 | `detail_fetch_`、`pdf_download_`、`card_extraction_`、`card_chunk_`、`card_vector_` | ~24 |
| 分类归纳与检索精化 | `evidence_pool_`、`taxonomy_`、`search_refinement_` | ~4 |
| 证据恢复与兜底发布 | `evidence_recovery_`、`recovery_total_action_budget`、`reference_coverage_`、`enable_recovery_exhausted_*` | ~12 |
| 路线验证与主张/证据阈值 | `route_validator_`、`route_recovery_`、`claim_`、`verify_`、`synthesis_`、`route_section_` | ~24 |
| 全局证据门 | `global_gate_`、`enable_global_evidence_gate`、`min_results_per_keyword` | ~5 |

**相关代码**：`app/core/config.py:Settings`。

---

## 已关闭 · 路由层直接调用数据库仓储层（2026-12-07 随服务层抽离闭合）

此前 `app/api/routes_review.py` 中的 `revise_configuration_api` 与 `get_research_session_api` 直接调用 `app/database/` 中的仓储类。2026-12-07 完成仓储层瘦身后，两处入口已改为调用服务层 `app/services/durable_runtime.py`（`ResearchRuntimeRepository`）与 `app/services/research_session_store.py`（`ResearchSessionStore`），`app/database/` 仅保留纯 ORM 与底层 SQLite 租约原语，由 `tests/test_architecture_boundaries.py` 守卫分层边界。

**相关代码**：`app/api/routes_review.py`、`app/services/durable_runtime.py`、`app/services/research_session_store.py`。

---

## 已关闭 · 最终答案异常处理泄漏诊断并可能再次抛错

此缺陷由独立复核发现，拆分前就已存在。最终答案组装失败时会拼接 `errors`，
把异常细节带进用户看到的 `answer`。列表混有字典时，拼接还会抛出
`TypeError`，使原始异常无法写入失败步骤。

最终答案组装失败会将本轮执行标记为失败，并在公开答案、错误及步骤中使用固定提示。
原始异常和堆栈保留在服务端日志中。任务与会话接口读取旧版结果时，也会清理这类异常
细节。此前已通过发布检查且仍有效的版本沿用既有交付规则。

回归覆盖[最终答案节点](../tests/test_generation_quality_gate.py)、
[检索收尾](../tests/test_agent_graph.py)、
[综述核验后的交付](../tests/test_v2_frozen_business.py)和[历史结果读取](../tests/test_api.py)。

---

## 维护说明

本文件由架构与代码评审（2026-12-01）首次创建，问题来源均为阅读源码与既有
文档后确认的真实缺口，不是推测。后续如发现新的已知局限，请遵循文件开头的
更新规则追加。
