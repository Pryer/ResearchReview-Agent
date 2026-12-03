"""检索客户端共享的小工具。

目前只承载 ``_record_search_diagnostic`` 的唯一实现：此前 arxiv/crossref/
openalex/semantic_scholar/cnki 五个客户端各自逐字重复了同一段代码（见
docs/validation 架构评审记录），下沉到此处后各客户端改为从本模块导入。

WHY: 延迟导入 ``app.tools.search_papers.record_client_diagnostic`` 并吞掉
异常，是为了避免诊断记录本身的失败（例如记录器尚未初始化、循环导入时序
问题）影响检索主流程——诊断写入失败不应该让一次真实的论文检索跟着失败。
"""

from __future__ import annotations


def record_search_diagnostic(
    outcome: str, *, error_code: str | None = None, message: str | None = None
) -> None:
    """记录一次检索尝试的诊断结果；记录本身失败时静默忽略，不影响检索主流程。"""
    try:
        from app.tools.search_papers import record_client_diagnostic

        record_client_diagnostic(outcome, error_code=error_code, message=message)
    except Exception:
        pass
