"""副作用边界：Handler继承受限执行身份，回执与费用结算分别持久化。"""
import hashlib
import json
import logging
import time
from contextlib import contextmanager
from uuid import uuid4

from app.runtime_kernel.exceptions import RuntimeConflict as RuntimeConflict
from app.runtime_kernel.exceptions import ToolAuthorizationError
from app.runtime_kernel.tool_boundary import _ARTIFACT_STORAGE as _ARTIFACT_STORAGE
from app.runtime_kernel.tool_boundary import (
    _CALL,
    _CONTEXT,
    _TOOL_EXECUTOR,
    ToolContext,
)
from app.runtime_kernel.tool_boundary import artifact_storage_scope as artifact_storage_scope
from app.runtime_kernel.tool_boundary import artifact_tool_context as artifact_tool_context
from app.runtime_kernel.tool_boundary import current_tool_call_id as current_tool_call_id
from app.runtime_kernel.tool_boundary import current_tool_context as current_tool_context
from app.runtime_kernel.tool_boundary import research_tool as research_tool


@contextmanager
def tool_execution_scope(invocation):
    from app.services.durable_execution_service import active_task_id
    from app.services.invocation_scope import current_invocation
    current = current_invocation()
    task_id = active_task_id()
    if not current or current[0] != invocation or not task_id:
        raise ToolAuthorizationError('tool scope requires an active action attempt')
    context = ToolContext(invocation.delegation_id, invocation.invocation_id, current[1],
                          task_id, invocation.action, invocation.grant_revision)
    token = _CONTEXT.set(context)
    executor_token = _TOOL_EXECUTOR.set(ToolExecutor.execute)
    try:
        yield
    finally:
        _TOOL_EXECUTOR.reset(executor_token)
        _CONTEXT.reset(token)


def _argument_hash(arguments):
    def public(value):
        if isinstance(value, dict):
            return {str(k): public(v) for k, v in value.items()
                    if str(k).lower() not in {'key', 'api_key', 'access_token', 'refresh_token', 'token'}
                    and not any(s in str(k).lower() for s in ('secret', 'password', 'authorization'))
                    and not str(k).lower().endswith('_api_key')
                    and str(k) not in {'self', 'client', 'session', 'settings', 'on_response'}}
        if isinstance(value, (tuple, list)):
            return [public(v) for v in value]
        return value if value is None or isinstance(value, (str, int, float, bool)) else type(value).__name__
    return hashlib.sha256(json.dumps(public(arguments), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class ToolExecutor:
    @staticmethod
    def execute(name, call, *, arguments=None, boundary='internal'):
        context = _CONTEXT.get()
        if context is None:
            # WHY: 旧运行时和独立API保持原行为；v2只在确定性Handler入口签发此作用域。
            return call()
        from app.agent.execution_budget import check_execution
        from app.agent.registry.tool_registry import TOOLS, tools_for_action
        from app.services.durable_execution_service import active_runtime
        check_execution()
        if name not in TOOLS or name not in tools_for_action(context.action):
            raise ToolAuthorizationError('tool is outside the current action capability: ' + name)
        runtime = active_runtime()
        if runtime is None:
            raise ToolAuthorizationError('tool execution requires durable receipts')
        call_id = uuid4().hex
        payload = {**context.__dict__, 'call_id': call_id, 'tool': name,
                   'effect': TOOLS[name].effect, 'retry': TOOLS[name].retry,
            'arguments_hash': _argument_hash(arguments or {}), 'boundary': boundary}
        runtime.begin_tool_call(payload)
        token = _CALL.set(call_id)
        started = time.monotonic()
        failure = None
        try:
            # WHY: durable ack可能等待写锁；确认后再次检查取消，才能进入真实外部能力。
            check_execution()
            from app.services.paper_resources import RESOURCE_TOOLS, check_file
            scoped = name in RESOURCE_TOOLS or (name == 'paper_search' and context.action == 'fetch_metadata')
            guard = runtime.validate_tool_resources(context, name, arguments or {}, boundary) if scoped else {}
            check_file(guard)
            result = call()
            if scoped:
                runtime.record_tool_resources(context, name, arguments or {}, result, guard)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            _CALL.reset(token)
            receipt = {'status': 'failed' if failure else 'completed',
                       'error_type': type(failure).__name__ if failure else None,
                       'duration_ms': int((time.monotonic() - started) * 1000)}
            try:
                runtime.finish_tool_call(call_id, receipt)
            except Exception as receipt_error:
                if failure is None:
                    raise
                # WHY: 原始取消/失权或业务错误不能被审计故障覆盖；持久start保持未决供恢复判定。
                logging.getLogger(__name__).warning('Tool receipt unavailable (%s)', type(receipt_error).__name__)
        check_execution()
        return result


execute_tool = ToolExecutor.execute
