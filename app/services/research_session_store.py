"""多轮研究会话持久化门面：编排历史归档、资料外置/水合、租约授权与崩溃恢复。"""

from __future__ import annotations

import json

from sqlalchemy.orm import Session

from app.database.models import ResearchSessionModel
from app.database.repositories import ResearchSessionRepository
from app.runtime_kernel import active_budget, active_runtime
from app.services.research_artifact_service import ResearchArtifactService
from app.services.research_memory_service import ResearchMemoryService


class ResearchSessionStore:
    """服务层会话存储门面；底层 ORM 读写委托给 ``ResearchSessionRepository``。"""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = ResearchSessionRepository(db)

    def save(
        self,
        session_id: str,
        status: str,
        original_query: str,
        state: dict,
        clarification: dict | None = None,
    ) -> ResearchSessionModel:
        artifacts = ResearchArtifactService(self.db)
        stored_state = dict(state or {})
        if isinstance(stored_state.get("conversation_history"), list):
            stored_state["conversation_history"] = ResearchMemoryService(
                self.db
            ).archive_history(session_id, stored_state["conversation_history"])
        runtime = active_runtime()
        if runtime and runtime.session_id == session_id:
            runtime.authorize_session_save(status)
            stored_state["runtime_checkpoint_version"] = runtime.version
        active = active_budget()
        if active is not None:
            stored_state["agent_execution_budget"] = dict(active["ledger"])
        if isinstance(stored_state.get("editable_research_state"), dict):
            if active is not None:
                stored_state["editable_research_state"] = {
                    **stored_state["editable_research_state"],
                    "agent_execution_budget": dict(active["ledger"]),
                }
            stored_state["editable_research_state"] = artifacts.externalize_state(
                session_id, stored_state["editable_research_state"]
            )
        # WHY: 旧兼容字段也不能成为二进制/PDF 绕过资料边界的旁路。
        artifacts.validate_payload(stored_state, max_bytes=8 * 1024 * 1024)
        return self.repo.save(
            session_id=session_id,
            status=status,
            original_query=original_query,
            state=stored_state,
            clarification=clarification,
        )

    def get(self, session_id: str) -> dict | None:
        record = self.repo.get(session_id)
        if not record:
            return None

        state = record["state"]
        if isinstance(state.get("editable_research_state"), dict):
            state["editable_research_state"] = ResearchArtifactService(
                self.db
            ).hydrate_state(session_id, state["editable_research_state"])
        # WHY: 崩溃可能发生在动作提交后、公开会话保存前；已提交研究快照优先。
        runtime = self.repo.get_runtime_row(session_id)
        if runtime and runtime.version > int(
            state.get("runtime_checkpoint_version") or 0
        ):
            restored = ResearchArtifactService(self.db).hydrate_state(
                session_id, json.loads(runtime.state_json)
            )
            restored["agent_execution_budget"] = json.loads(runtime.budget_json)
            state["editable_research_state"] = restored
            state["runtime_checkpoint_version"] = runtime.version
        if runtime:
            # WHY: 用量结算和显式额度更新不增加研究快照版本，账本必须每次单独刷新。
            ledger = json.loads(runtime.budget_json)
            state["agent_execution_budget"] = dict(ledger)
            if isinstance(state.get("editable_research_state"), dict):
                state["editable_research_state"]["agent_execution_budget"] = dict(
                    ledger
                )
        return record
