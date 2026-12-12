"""副作用工具边界原语：``ToolContext``、作用域上下文与 ``@research_tool`` 装饰器。

本模块不依赖 ``app.services`` 或 ``app.agent``；具体授权校验与回执持久化由
``app.services.tool_execution`` 在进入 ``tool_execution_scope`` 时通过作用域
``ContextVar`` 绑定执行器。
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

from app.runtime_kernel.exceptions import ToolAuthorizationError


@dataclass(frozen=True)
class ToolContext:
    delegation_id: str
    invocation_id: str
    invocation_attempt_id: str
    task_id: str
    action: str
    grant_revision: int


_CONTEXT = ContextVar("research_tool_context", default=None)
_CALL = ContextVar("research_tool_call", default=None)
_ARTIFACT_STORAGE = ContextVar("research_artifact_storage", default=False)
# WHY: 工具执行器随 tool_execution_scope 绑定和重置，避免模块级全局可变注册表。
_TOOL_EXECUTOR = ContextVar("research_tool_executor", default=None)


def current_tool_context():
    return _CONTEXT.get()


def artifact_tool_context():
    return None if _ARTIFACT_STORAGE.get() else _CONTEXT.get()


@contextmanager
def artifact_storage_scope():
    # WHY: Repository内的纯资料存取不再递归创建工具回执；作用域不关闭其他工具校验。
    token = _ARTIFACT_STORAGE.set(True)
    try:
        yield
    finally:
        _ARTIFACT_STORAGE.reset(token)


def current_tool_call_id():
    return _CALL.get()


def research_tool(name):
    """包装真实客户端边界；纯函数、预算/检查点基础设施不套工具层。"""

    def decorate(fn):
        signature = inspect.signature(fn)

        @wraps(fn)
        def wrapped(*args, **kwargs):
            if _CONTEXT.get() is None:
                return fn(*args, **kwargs)
            executor = _TOOL_EXECUTOR.get()
            if executor is None:
                raise ToolAuthorizationError(
                    "tool execution requires an active tool execution scope"
                )
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            tool = name(bound.arguments) if callable(name) else name
            return executor(
                tool,
                lambda: fn(*args, **kwargs),
                arguments=bound.arguments,
                boundary=fn.__module__ + "." + fn.__qualname__,
            )

        return wrapped

    return decorate
