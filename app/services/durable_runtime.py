"""短事务持久化运行管理：租约心跳、CAS 检查点、资源授权、账本与配置修订。

由原 ``app/database/runtime_repository.py`` 上移至服务层，使 ``app/database`` 保持
纯数据模型与底层持久化原语，不再反向依赖 ``services`` 与 ``agent``。
"""

import json
import logging
import threading
import time
from contextlib import contextmanager
from uuid import uuid4

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as OrmSession

from app.database.models import ResearchAttemptModel as Attempt
from app.database.models import ResearchCheckpointModel as Checkpoint
from app.database.models import ResearchEventModel as Event
from app.database.models import ResearchRuntimeModel as Runtime
from app.database.models import ResearchTaskModel as Task
from app.database.runtime_repository import (
    RuntimeConflict,
    cancel_runtime,
    dumps,
    lease_clock,
)
from app.runtime_kernel import (
    AgentExecutionCancelled,
    current_tool_call_id,
    reset_research_counters,
)

logger = logging.getLogger(__name__)


class ResearchRuntimeRepository:
    def __init__(self, db, session_id, *, ttl=1800):
        self.db, self.session_id = db, session_id
        self.thread_id = threading.get_ident()
        self._persistence_engine = db.get_bind()
        from app.services.persistence_writer import PersistenceWriter, WorkerRuntime

        self._worker_runtime = WorkerRuntime(PersistenceWriter(self))
        self.owner = uuid4().hex
        self.ttl = ttl
        self.version = 0
        self.lock = threading.RLock()
        # WHY: 租约是崩溃探测机制而不是执行时长上限——进程健康但单步很久
        # （hybrid 对上千候选做 embedding/rerank、CNKI 逐页抓取）时必须续约，
        # 否则 30 分钟后所有闸门误判本执行已失效。
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    def for_current_thread(self):
        if threading.get_ident() == self.thread_id:
            return self
        return self._worker_runtime

    @contextmanager
    def transaction(self):
        # WHY: 同一Repository串行短事务；Worker由PersistenceWriter在所属线程另建Session。
        with self.lock:
            try:
                yield self.db
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def _row(self):
        return self.db.get(Runtime, self.session_id, populate_existing=True)

    def _owned_row_for_write(self, *, live=False):
        # WHY: 先用条件 UPDATE 锁住所有权，再读写辅助账本，避免 SELECT 检查后
        # 被新 Owner 接管。费用结算/失败清理允许同 Owner 在过期或取消后执行，
        # 但新的研究动作仍须有效租约、正确版本且未取消。
        changed = self.db.execute(
            update(Runtime)
            .where(
                Runtime.session_id == self.session_id,
                Runtime.owner == self.owner,
            )
            .values(version=Runtime.version)
        )
        if changed.rowcount != 1:
            if live:
                raise RuntimeConflict("execution owner changed")
            return None
        row = self.check() if live else self._row()
        if live and row.version != self.version:
            raise RuntimeConflict("execution source version changed")
        return row

    def event(self, key, kind, payload):
        self.db.add(
            Event(
                session_id=self.session_id,
                event_key=key,
                event_type=kind,
                payload_json=dumps(payload),
            )
        )

    def acquire(self, initial_state, ledger, *, new_research=False):
        with self.transaction():
            row = self._row()
            if row is None:
                try:
                    with self.db.begin_nested():
                        self.db.add(
                            Runtime(
                                session_id=self.session_id,
                                budget_json=dumps(ledger),
                            )
                        )
                        self.db.flush()
                except IntegrityError:
                    # WHY: 两个进程首次创建同一会话时，唯一键只负责建行，租约 CAS 决定所有权。
                    if self._row() is None:
                        raise
            # WHY: 领取可能等待写锁；资格判断和新租约期限都必须按SQL真正执行时计时。
            now = lease_clock(self.db)
            changed = self.db.execute(
                update(Runtime)
                .where(
                    Runtime.session_id == self.session_id,
                    or_(Runtime.owner.is_(None), Runtime.lease_until <= now),
                )
                .values(owner=self.owner, lease_until=now + self.ttl, cancelled=False)
            )
            if changed.rowcount != 1:
                raise RuntimeConflict("research session already has an active execution")
            self.db.flush()
            row = self._row()
            self.version = row.version
            saved = json.loads(row.budget_json)
            # WHY: 工具回执未落盘不能当作未调用；未知状态不自动重放，也不重复计费。
            tool_results = set(
                self.db.scalars(
                    select(Event.event_key).where(
                        Event.session_id == self.session_id,
                        Event.event_key.like("tool-result:%"),
                    )
                )
            )
            for started in self.db.scalars(
                select(Event).where(
                    Event.session_id == self.session_id,
                    Event.event_type == "tool_started",
                )
            ):
                call_id = started.event_key.removeprefix("tool-start:")
                if "tool-result:" + call_id not in tool_results:
                    self.event(
                        "tool-result:" + call_id,
                        "tool_interrupted",
                        {"call_id": call_id, "status": "uncertain"},
                    )
            # WHY: 请求已离开进程而结果未知时，保留预留费用，禁止假设免费并自动重试。
            for attempt in self.db.scalars(
                select(Attempt).where(
                    Attempt.session_id == self.session_id, Attempt.status == "running"
                )
            ):
                attempt.status = "uncertain"
                saved["tokens_reserved"] = max(
                    0, int(saved.get("tokens_reserved", 0)) - attempt.reserved_tokens
                )
                saved["llm_tokens"] = (
                    int(saved.get("llm_tokens", 0)) + attempt.reserved_tokens
                )
                saved["estimated_tokens"] = (
                    int(saved.get("estimated_tokens", 0)) + attempt.reserved_tokens
                )
                saved["usage_estimated"] = True
                self.event(
                    "interrupted:" + attempt.attempt_id,
                    "attempt_uncertain",
                    {"attempt_id": attempt.attempt_id},
                )
            self.db.execute(
                update(Task)
                .where(Task.session_id == self.session_id, Task.status == "running")
                .values(status="interrupted")
            )
            ledger.update(saved)
            if new_research:
                # WHY: 先结算原任务未决消耗，再在Owner领取事务内建立新任务计数边界。
                reset_research_counters(ledger)
            row.budget_json = dumps(ledger)
            self.event(
                "acquire:" + self.owner, "execution_started", {"version": self.version}
            )
        self._start_heartbeat()

    def _start_heartbeat(self) -> None:
        """启动守护线程按 ttl/4 周期续约；只延长自己拥有、有效且未取消的租约。"""
        interval = max(0.05, self.ttl / 4)
        # WHY: 常规续约每 ttl/4 一次（一个 TTL 内 4 次机会）；单次续约遇到
        # 锁竞争/瞬时 IO 错误后按短间隔重试，而不是再等一个完整周期，否则
        # 两次连续瞬时失败就会耗尽整个 TTL 把健康执行误判为崩溃。
        retry_interval = min(interval, max(0.05, self.ttl / 20))

        def run() -> None:
            while not self._heartbeat_stop.wait(interval):
                try:
                    if not self._renew_lease():
                        # CAS 未命中：owner 已被接管（只能在租约过期后发生）
                        # 或租约已过期/会话被请求取消；心跳必须立即停止，绝不能再续。
                        logger.warning(
                            "lease heartbeat stopped: owner lost, expired or cancelled "
                            "(session=%s)",
                            self.session_id,
                        )
                        return
                except Exception:  # noqa: BLE001 - 心跳异常不能杀死执行线程
                    logger.warning(
                        "lease heartbeat renewal failed; will retry in %.1fs "
                        "(session=%s)",
                        retry_interval,
                        self.session_id,
                        exc_info=True,
                    )
                    if self._heartbeat_stop.wait(retry_interval):
                        return

        thread = threading.Thread(
            target=run,
            name=f"runtime-lease-{self.session_id[:8]}",
            daemon=True,
        )
        self._heartbeat_thread = thread
        thread.start()

    def _renew_lease(self) -> bool:
        """CAS 续约；仅当 owner 仍是自己、租约有效且未被取消时成功。

        WHY: 必须在独立短连接上执行。``self.db`` 是工作线程的请求级 Session，
        SQLAlchemy Session 不支持跨线程并发共享；心跳若复用它，与主线程频繁
        的 checkpoint/commit（含 SQLite WAL 写锁）交叉时会双双报错，主线程的
        待提交状态还可能被心跳的 commit/rollback 打断。2026-09-27 事故中
        续约因此静默失败，租约到期后健康长任务被误判失效、各节点降级空转。
        """
        with OrmSession(bind=self.db.bind) as heartbeat_db:
            # WHY: SQLite 写锁可能等待到租约过期，必须在 UPDATE 执行时取时间，
            # 不能用等锁前采样的 Python 时间把过期执行复活。此处仍是单机墙上时钟，
            # 不承诺跨主机时钟一致性，也不以研究状态 version 阻止正常续约。
            now = lease_clock(heartbeat_db)
            changed = heartbeat_db.execute(
                update(Runtime)
                .where(
                    Runtime.session_id == self.session_id,
                    Runtime.owner == self.owner,
                    Runtime.cancelled.is_(False),
                    Runtime.lease_until > now,
                )
                .values(lease_until=now + self.ttl)
            )
            heartbeat_db.commit()
            return changed.rowcount == 1

    def check(self):
        with self.lock:
            row = self._row()
            if (
                row is None
                or row.owner != self.owner
                or row.lease_until <= time.time()
            ):
                raise RuntimeConflict("execution lease expired or changed")
            if row.cancelled:
                raise AgentExecutionCancelled("persisted cancellation requested")
            return row

    def _authorize_tool_context(self, payload):
        from app.agent.registry.tool_registry import TOOLS, tools_for_action
        from app.database.delegation_repository import DelegationRepository
        from app.database.models import ResearchInvocationModel
        from app.schemas.delegation_schema import ActionInvocation

        self._owned_row_for_write(live=True)
        repo = DelegationRepository(self)
        row, grant = repo.read(payload["delegation_id"])
        saved = self.db.get(
            ResearchInvocationModel, payload["invocation_id"], populate_existing=True
        )
        invocation = (
            ActionInvocation.model_validate_json(saved.invocation_json)
            if saved
            else None
        )
        if (
            not saved
            or saved.delegation_id != grant.delegation_id
            or saved.status != "running"
            or saved.task_id != payload["task_id"]
            or row.status != "running"
            or grant.revision != payload["grant_revision"]
            or invocation.grant_revision != grant.revision
            or invocation.action != payload["action"]
            or invocation.expected_version != repo.version()
            or payload["action"] not in grant.allowed_actions
            or payload["tool"] not in TOOLS
            or payload["tool"] not in tools_for_action(invocation.action)
        ):
            raise RuntimeConflict("tool invocation is stale or outside its grant")
        return grant, invocation

    def begin_tool_call(self, payload):
        with self.transaction():
            self._authorize_tool_context(payload)
            self.event(
                "tool-start:" + payload["call_id"],
                "tool_started",
                {**payload, "execution_owner": self.owner},
            )

    def persist_tool_artifact(self, context, kwargs):
        from app.services.action_resources import persist

        return persist(self, context, kwargs)

    def read_tool_artifact(self, context, kwargs):
        from app.services.action_resources import resolve

        return resolve(self, context, kwargs)

    def section_cache(self, context, descriptor, text=None):
        from app.services.section_recovery_cache import access

        return access(self, context, descriptor, text)

    def validate_tool_resources(self, context, tool, arguments, boundary):
        from app.services.paper_resources import validate

        return validate(self, context, tool, arguments, boundary)

    def record_tool_resources(self, context, tool, arguments, result, guard):
        from app.services.paper_resources import record_result

        return record_result(self, context, tool, arguments, result, guard)

    def finish_tool_call(self, call_id, receipt):
        with self.transaction():
            if self._owned_row_for_write() is None:
                # WHY: 迟到回执不写入新owner执行；未决start由接管时标记uncertain。
                return False
            start = self.db.scalar(
                select(Event).where(
                    Event.session_id == self.session_id,
                    Event.event_key == "tool-start:" + call_id,
                )
            )
            if (
                start is None
                or json.loads(start.payload_json).get("execution_owner") != self.owner
            ):
                raise RuntimeConflict("tool receipt has no matching execution")
            terminal = self.db.scalar(
                select(Event).where(
                    Event.session_id == self.session_id,
                    Event.event_key == "tool-result:" + call_id,
                )
            )
            if terminal is not None:
                return False
            self.event(
                "tool-result:" + call_id,
                "tool_finished",
                {"call_id": call_id, **receipt},
            )
            return True

    def snapshot(
        self,
        state,
        *,
        task=None,
        result=None,
        ledger=None,
        failed_task=None,
        legacy_migration=None,
        retired_delegation=None,
    ):
        """提交检查点、任务结果、资料引用与事件；CAS 失败则全部回滚。"""
        from app.services.research_artifact_service import ResearchArtifactService

        with self.transaction():
            changed = self.db.execute(
                update(Runtime)
                .where(
                    Runtime.session_id == self.session_id,
                    Runtime.version == self.version,
                    Runtime.owner == self.owner,
                    Runtime.cancelled.is_(False),
                    Runtime.lease_until > lease_clock(self.db),
                )
                .values(version=Runtime.version + 1)
            )
            if changed.rowcount != 1:
                raise RuntimeConflict("snapshot CAS rejected stale/cancelled execution")
            if legacy_migration is not None:
                from app.services.legacy_checkpoint_migration import apply_metadata

                apply_metadata(self, legacy_migration)
            if retired_delegation is not None:
                from app.database.delegation_repository import DelegationRepository

                DelegationRepository(self).finish_in_transaction(retired_delegation)
            if task is not None:
                changed = self.db.execute(
                    update(Task)
                    .where(
                        Task.task_id == task.task_id,
                        Task.session_id == self.session_id,
                        Task.status == "running",
                        Task.expected_version == self.version,
                    )
                    .values(
                        status="completed",
                        result_json=dumps(result.model_dump(mode="json")),
                    )
                )
                if changed.rowcount != 1:
                    raise RuntimeConflict("task is no longer active")
            if failed_task is not None:
                task_id, status = failed_task
                changed = self.db.execute(
                    update(Task)
                    .where(
                        Task.task_id == task_id,
                        Task.session_id == self.session_id,
                        Task.status == "running",
                        Task.expected_version == self.version,
                    )
                    .values(
                        status=status,
                        result_json=dumps(
                            next(
                                (
                                    r
                                    for r in reversed(
                                        state.get("agent_task_results") or []
                                    )
                                    if r.get("task_id") == task_id
                                ),
                                {},
                            )
                        ),
                    )
                )
                if changed.rowcount != 1:
                    raise RuntimeConflict("failed task is no longer active")
                self.event(
                    "terminal:" + task_id, "task_" + status, {"task_id": task_id}
                )
            if task is not None:
                from app.services.invocation_scope import current_invocation

                current = current_invocation()
                if current:
                    from app.database.delegation_repository import DelegationRepository

                    DelegationRepository(self).commit(current[0], task, result)
                else:
                    from app.database.models import ResearchWorkVersionModel

                    # WHY: 已建立v2业务版本的会话，兼容single提交也必须推进同一版本。
                    self.db.execute(
                        update(ResearchWorkVersionModel)
                        .where(ResearchWorkVersionModel.session_id == self.session_id)
                        .values(version=ResearchWorkVersionModel.version + 1)
                    )
            # 研究快照外置重数据；任务补丁及提示词不进入运行日志。
            private = {
                k: v
                for k, v in state.items()
                if k
                not in {
                    "main_agent_context",
                    "main_context_snapshot",
                    "_runtime_version",
                }
            }
            artifacts = ResearchArtifactService(self.db)
            stored = artifacts.externalize_state(self.session_id, private)
            if task is not None and current:
                from app.services.action_resources import record_commit

                record_commit(self, current[0], task, stored)
            artifacts.validate_payload(stored, max_bytes=8 * 1024 * 1024)
            encoded = dumps(stored)
            version = self.version + 1
            row = self._row()
            row.state_json = encoded
            if ledger is not None:
                row.budget_json = dumps(ledger)
            self.db.add(
                Checkpoint(
                    session_id=self.session_id,
                    version=version,
                    state_json=encoded,
                    task_id=task.task_id if task else None,
                )
            )
            self.event(
                "snapshot:" + str(version),
                "state_committed",
                {"version": version, "task_id": task.task_id if task else None},
            )
        self.version = version
        state["_runtime_version"] = version

    def begin_task(self, task, ledger, *, resource_state=None):
        with self.transaction():
            row = self._owned_row_for_write(live=True)
            existing = self.db.scalar(
                select(Task).where(
                    Task.session_id == self.session_id,
                    Task.idempotency_key == task.idempotency_key,
                )
            )
            if existing is not None:
                # 完成结果通过已提交快照恢复；未决请求必须由新操作明确重做。
                raise RuntimeConflict("persisted task already exists: " + existing.status)
            self.db.add(
                Task(
                    task_id=task.task_id,
                    session_id=self.session_id,
                    idempotency_key=task.idempotency_key,
                    operation=task.operation,
                    expected_version=self.version,
                    status="running",
                )
            )
            from app.services.invocation_scope import current_invocation

            current = current_invocation()
            if current:
                from app.database.delegation_repository import DelegationRepository

                self.db.flush()
                DelegationRepository(self).bind_task(current[0], task)
                if resource_state is None:
                    raise RuntimeConflict(
                        "v2 task requires authoritative resource inputs"
                    )
                from app.services.action_resources import register_inputs

                register_inputs(self, task, current[0], resource_state)
            row.budget_json = dumps(ledger)
            self.event(
                "task:" + task.task_id,
                "task_started",
                {
                    "operation": task.operation,
                    **(
                        {
                            "task_id": task.task_id,
                            "role": task.role.value,
                            "delegation_id": current[0].delegation_id,
                            "invocation_id": current[0].invocation_id,
                        }
                        if current
                        else {}
                    ),
                },
            )

    def completed_task(self, idempotency_key):
        """按数据库唯一键读取历史结果，避免hydrate整个历史列表。"""
        row = self.db.scalar(
            select(Task).where(
                Task.session_id == self.session_id,
                Task.idempotency_key == idempotency_key,
                Task.status == "completed",
            )
        )
        return json.loads(row.result_json) if row is not None else None

    def fail_task(self, task_id, status, ledger, *, audit_state=None, result=None):
        if audit_state is not None:
            # WHY: 只接收Controller未合并失败补丁的父状态；审计与失败状态同一CAS提交。
            return self.snapshot(
                audit_state, ledger=ledger, failed_task=(task_id, status)
            )
        with self.transaction():
            row = self._owned_row_for_write()
            if row is None:
                return
            changed = self.db.execute(
                update(Task)
                .where(
                    Task.task_id == task_id,
                    Task.session_id == self.session_id,
                    Task.status == "running",
                )
                .values(status=status, result_json=dumps(result or {}))
            )
            if changed.rowcount != 1:
                return
            row.budget_json = dumps(ledger)
            self.event("terminal:" + task_id, "task_" + status, {"task_id": task_id})

    def reserve_attempt(self, task_id, reservation, ledger):
        attempt_id = uuid4().hex
        with self.transaction():
            row = self._owned_row_for_write(live=True)
            self.db.add(
                Attempt(
                    attempt_id=attempt_id,
                    session_id=self.session_id,
                    task_id=task_id,
                    reserved_tokens=reservation,
                    status="running",
                )
            )
            row.budget_json = dumps(ledger)
            call_id = current_tool_call_id()
            self.event(
                "attempt:" + attempt_id,
                "attempt_started",
                {"task_id": task_id, **({"tool_call_id": call_id} if call_id else {})},
            )
        return attempt_id

    def persist_budget(self, ledger):
        with self.transaction():
            self._owned_row_for_write(live=True).budget_json = dumps(ledger)

    def update_token_limit(self, *, expected_limit, new_limit):
        """显式调整空闲会话额度，按原账本及版本 CAS；保留累计用量和审计事件。"""
        from app.database.models import ResearchJobModel

        if (
            isinstance(new_limit, bool)
            or not isinstance(new_limit, int)
            or new_limit <= 0
        ):
            raise ValueError("token limit must be a positive integer")
        with self.transaction():
            row = self._row()
            if row is None:
                raise ValueError("session has no runtime budget")
            ledger = json.loads(row.budget_json)
            if int(ledger["token_limit"]) != expected_limit:
                raise RuntimeConflict("token limit changed; reload before updating")
            if new_limit < int(ledger.get("llm_tokens") or 0) + int(
                ledger.get("retrieval_model_tokens") or 0
            ) + int(ledger.get("tokens_reserved") or 0):
                raise ValueError("new limit is below consumed and reserved usage")
            active_jobs = (
                select(ResearchJobModel.job_id)
                .where(
                    ResearchJobModel.session_id == self.session_id,
                    ResearchJobModel.status.in_(
                        ["queued", "running", "cancel_requested"]
                    ),
                )
                .exists()
            )
            active_attempts = (
                select(Attempt.attempt_id)
                .where(
                    Attempt.session_id == self.session_id,
                    Attempt.status == "running",
                )
                .exists()
            )
            updated = {**ledger, "token_limit": new_limit}
            # WHY: 不能与领取任务/真实请求结算竞争，也不能通过改额度隐式接管崩溃租约。
            changed = self.db.execute(
                update(Runtime)
                .where(
                    Runtime.session_id == self.session_id,
                    Runtime.version == row.version,
                    Runtime.owner.is_(None),
                    Runtime.budget_json == row.budget_json,
                    ~active_jobs,
                    ~active_attempts,
                )
                .values(budget_json=dumps(updated))
            )
            if changed.rowcount != 1:
                raise RuntimeConflict("budget is busy or changed; update rejected")
            self.event(
                "budget-limit:" + uuid4().hex,
                "budget_limit_updated",
                {
                    "old_limit": expected_limit,
                    "new_limit": new_limit,
                    "consumed_tokens": int(ledger.get("llm_tokens") or 0),
                },
            )
        return updated

    def revise_configuration(self, *, expected_revision, values):
        import hashlib

        from app.agent.runtime_config import POLICY_VERSION, _snapshot_fields
        from app.core.config import get_settings
        from app.database.models import ResearchJobModel

        with self.transaction():
            row = self._row()
            if row is None:
                raise ValueError("session has no runtime state")
            state = json.loads(row.state_json or "{}")
            saved = state.get("effective_config") or {"revision": 0, "values": {}}
            if saved.get("revision", 0) != expected_revision:
                raise RuntimeConflict("configuration revision changed")
            base = get_settings()
            allowed = _snapshot_fields(base)
            if not values or set(values) - set(allowed):
                raise ValueError("unsupported or sensitive configuration fields")
            resolved = type(base)(
                **{**base.model_dump(), **saved.get("values", {}), **values}
            )
            values = {key: getattr(resolved, key) for key in values}
            ledger = json.loads(row.budget_json)
            floors = {
                "agent_main_token_budget": int(ledger.get("llm_tokens") or 0)
                + int(ledger.get("retrieval_model_tokens") or 0)
                + int(ledger.get("tokens_reserved") or 0),
                "agent_model_request_limit": int(ledger.get("llm_requests") or 0)
                + int(ledger.get("retrieval_model_requests") or 0),
                "retrieval_model_request_limit": int(
                    ledger.get("retrieval_model_requests") or 0
                ),
                "agent_main_max_rounds": int(ledger.get("decision_rounds") or 0),
                "agent_execution_action_budget": int(
                    ledger.get("actions_reserved") or 0
                ),
                "agent_retrieval_budget": int(ledger.get("retrieval_used") or 0),
                "recovery_total_action_budget": int(ledger.get("recovery_used") or 0),
                "agent_execution_deadline_seconds": float(
                    ledger.get("elapsed_seconds") or 0
                ),
            }
            for name, floor in floors.items():
                if (
                    name in values
                    and not (name == "agent_model_request_limit" and values[name] == 0)
                    and values[name] < floor
                ):
                    raise ValueError(
                        "new limit below consumed and reserved usage: " + name
                    )
            all_values = {**saved.get("values", {}), **values}
            snapshot = {
                "version": POLICY_VERSION,
                "revision": expected_revision + 1,
                "values": all_values,
                "sources": {
                    **saved.get("sources", {}),
                    **{k: "explicit_revision" for k in values},
                },
                "fingerprint": hashlib.sha256(
                    json.dumps(all_values, sort_keys=True).encode()
                ).hexdigest(),
            }
            state["effective_config"] = snapshot
            state["delivery_mode"] = resolved.review_delivery_mode
            state.pop("finalization_phase", None)
            state.pop("finalization_reason", None)
            mapping = {
                "agent_main_token_budget": "token_limit",
                "agent_model_request_limit": "model_request_limit",
                "retrieval_model_request_limit": "retrieval_model_request_limit",
                "agent_main_max_rounds": "main_round_limit",
                "agent_execution_action_budget": "action_limit",
                "agent_retrieval_budget": "retrieval_limit",
                "recovery_total_action_budget": "recovery_limit",
            }
            for name, key in mapping.items():
                if name in values:
                    ledger[key] = values[name]
            state["agent_execution_budget"] = ledger
            active_jobs = (
                select(ResearchJobModel.job_id)
                .where(
                    ResearchJobModel.session_id == self.session_id,
                    ResearchJobModel.status.in_(
                        ["queued", "running", "cancel_requested"]
                    ),
                )
                .exists()
            )
            active_attempts = (
                select(Attempt.attempt_id)
                .where(
                    Attempt.session_id == self.session_id,
                    Attempt.status == "running",
                )
                .exists()
            )
            changed = self.db.execute(
                update(Runtime)
                .where(
                    Runtime.session_id == self.session_id,
                    Runtime.version == row.version,
                    Runtime.owner.is_(None),
                    Runtime.state_json == row.state_json,
                    Runtime.budget_json == row.budget_json,
                    ~active_jobs,
                    ~active_attempts,
                )
                .values(
                    state_json=dumps(state),
                    budget_json=dumps(ledger),
                    version=Runtime.version + 1,
                )
            )
            if changed.rowcount != 1:
                raise RuntimeConflict("configuration is busy or changed")
            self.event(
                "configuration:" + uuid4().hex,
                "configuration_revised",
                {
                    "old_revision": expected_revision,
                    "new_revision": expected_revision + 1,
                    "changed": sorted(values),
                },
            )
        return snapshot

    def authorize_session_save(self, status):
        conditions = [
            Runtime.session_id == self.session_id,
            Runtime.owner == self.owner,
            Runtime.version == self.version,
            Runtime.lease_until > lease_clock(self.db),
        ]
        if status not in {"cancelled", "failed", "blocked"}:
            conditions.append(Runtime.cancelled.is_(False))
        changed = self.db.execute(
            update(Runtime).where(*conditions).values(version=Runtime.version)
        )
        if changed.rowcount != 1:
            raise RuntimeConflict("public session save rejected stale/cancelled execution")

    def settle_attempt(self, attempt_id, usage, ledger, *, estimated):
        with self.transaction():
            row = self._owned_row_for_write()
            if row is None:
                # 迟到响应不能覆盖新执行的账本；原预留已由恢复逻辑计为 uncertain。
                return
            changed = self.db.execute(
                update(Attempt)
                .where(
                    Attempt.attempt_id == attempt_id,
                    Attempt.session_id == self.session_id,
                    Attempt.status == "running",
                )
                .values(
                    status="uncertain" if estimated else "completed",
                    usage_json=dumps(usage),
                )
            )
            if changed.rowcount != 1:
                return
            row.budget_json = dumps(ledger)
            self.event(
                "settle:" + attempt_id,
                "attempt_settled",
                {"estimated": estimated, "usage": usage},
            )

    def restore(self):
        from app.services.research_artifact_service import ResearchArtifactService

        with self.lock:
            row = self._row()
            state = ResearchArtifactService(self.db).hydrate_state(
                self.session_id, json.loads(row.state_json)
            )
            state["agent_execution_budget"] = json.loads(row.budget_json)
            state["_runtime_version"] = row.version
            return state

    def release(self, ledger):
        # WHY: 先置停止标志，再在锁内释放；即使有续约正在等锁，它拿到锁后
        # CAS 也会因 owner 已清空而 0 行命中，不会把释放后的租约复活。
        self._heartbeat_stop.set()
        with self.transaction():
            self.db.execute(
                update(Runtime)
                .where(
                    Runtime.session_id == self.session_id,
                    Runtime.owner == self.owner,
                )
                .values(owner=None, lease_until=0, budget_json=dumps(ledger))
            )
        # WHY: 等心跳线程退出后再返回，避免极端情况下独立连接的续约落在
        # release 之后（两个写事务串行，通常它先在 wait 上被立即唤醒）。
        thread = self._heartbeat_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)


__all__ = [
    "ResearchRuntimeRepository",
    "RuntimeConflict",
    "cancel_runtime",
    "dumps",
    "lease_clock",
]
