"""主 Agent 与专业 Agent 之间的任务/结果协议。"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.check_schema import ResultIssue, SuggestedAction


class AgentRole(str, Enum):
    SEARCH = "search"
    ANALYSIS = "analysis"
    WRITING = "writing"
    CHECK = "check"


class AgentTaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    STALE = "stale"
    CANCELLED = "cancelled"


class AgentTaskOutcome(str, Enum):
    SUCCEEDED = "succeeded"
    DEGRADED = "degraded"
    BLOCKED = "blocked"
    NO_CHANGE = "no_change"
    UNKNOWN = "unknown"


class AgentTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default_factory=lambda: uuid4().hex)
    role: AgentRole
    operation: str
    objective: str
    constraints: dict[str, Any] = Field(default_factory=dict)
    input_artifact_refs: list[str] = Field(default_factory=list)
    paper_scope: list[str] = Field(default_factory=list)
    expected_output: list[str] = Field(default_factory=list)
    budget: dict[str, int] = Field(default_factory=dict)
    source_state_version: str
    source_state_fingerprint: str
    idempotency_key: str = ""


class AgentTaskResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    role: AgentRole
    operation: str
    status: AgentTaskStatus
    outcome: AgentTaskOutcome = AgentTaskOutcome.UNKNOWN
    # WHY: 生命周期完成、业务结果、与主控通信状态是三个不同维度；旧记录默认 None。
    delegation_status: Literal["completed", "needs_help", "blocked"] | None = None
    findings: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    proposed_decisions: list[dict[str, Any]] = Field(default_factory=list)
    open_questions: list[dict[str, Any]] = Field(default_factory=list)
    output_artifact_refs: list[str] = Field(default_factory=list)
    changed_state_fields: list[str] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    input_state_fingerprint: str
    output_state_fingerprint: str = ""
    idempotency_key: str = ""
    # 仅供同进程 Controller 提交，序列化任务记录时不得泄漏整个状态补丁。
    state_patch: dict[str, Any] = Field(default_factory=dict, exclude=True)
    removed_state_fields: list[str] = Field(default_factory=list, exclude=True)
    error: str | None = None
    issues: list[ResultIssue] = Field(default_factory=list)
    suggested_actions: list[SuggestedAction] = Field(default_factory=list)
    check_report_ref: str | None = None
