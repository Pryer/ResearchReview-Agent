from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Any

import requests

_CLIENT_DIAGNOSTICS: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "search_client_diagnostics", default=None
)


def record_client_diagnostic(
    outcome: str,
    *,
    error_code: str | None = None,
    message: str | None = None,
) -> None:
    """供客户端在保留 ``[]`` 返回兼容性的同时传递失败原因。"""
    events = _CLIENT_DIAGNOSTICS.get()
    if events is not None:
        # 部分 client 只保留 ``requests.HTTPError`` 的字符串；在事件边界
        # 再识别 401/403/429，避免认证或限流被泛化成 API_ERROR。
        if outcome == "api_failed" and message:
            inferred, inferred_code = _classify_search_exception(RuntimeError(message))
            if inferred != "api_failed":
                outcome = inferred
                error_code = error_code if error_code and error_code != "API_ERROR" else inferred_code
        events.append({"outcome": outcome, "error_code": error_code, "message": message})


def _classify_search_exception(exc: BaseException) -> tuple[str, str]:
    """将客户端抛出的异常映射为稳定 outcome 与保留错误码。"""
    error_code = str(getattr(exc, "error_code", "") or "").upper()
    text = str(exc)
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    status_code = status_code or getattr(exc, "status_code", None)
    if status_code is None:
        match = re.search(r"(?:HTTP(?:Error)?|status(?:_code)?|status)[ =:_-]*(401|403|429)", text, re.I)
        status_code = int(match.group(1)) if match else None
    if error_code in {"RATE_LIMITED", "RATE_LIMIT", "RATE_LIMIT_WAIT_TIMEOUT", "TOO_MANY_REQUESTS"} or status_code == 429:
        return "rate_limited", error_code or "HTTP_429"
    if isinstance(exc, (requests.Timeout, TimeoutError)) or "timeout" in text.lower() or "超时" in text:
        return "timeout", error_code or "TIMEOUT"
    if status_code in {401, 403} or error_code in {"UNAUTHORIZED", "FORBIDDEN", "AUTHENTICATION_FAILED", "LOGIN_REQUIRED"}:
        return "authentication_failed", error_code or f"HTTP_{status_code}"
    return "api_failed", error_code or "API_ERROR"


record_search_diagnostic = record_client_diagnostic
