"""真实 SQLite 事务故障注入：并发、崩溃窗口、取消和恢复。"""
import copy
import json
import time
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import create_engine, func, select, update
from sqlalchemy.orm import Session

from app.agent.controller import AgentController
from app.agent.execution_budget import AgentExecutionCancelled, budget_scope, budgeted_create
from app.database.models import (
    Base,
    ResearchAttemptModel,
    ResearchCheckpointModel,
    ResearchEventModel,
    ResearchRuntimeModel,
    ResearchTaskModel,
)
from app.schemas.agent_task_schema import AgentRole, AgentTask, AgentTaskResult, AgentTaskStatus
from app.services.durable_execution_service import durable_scope
from app.services.durable_runtime import ResearchRuntimeRepository, RuntimeConflict, cancel_runtime


@pytest.fixture
def db(tmp_path):
    engine = create_engine("sqlite:///" + str(tmp_path / "runtime.db"), connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def state():
    return {"session_id": "s", "user_query": "test", "topic": "test", "steps": [], "errors": [],
            "research_plan": {"task_graph": []}, "agent_orchestration_mode": "autonomous"}


def test_screening_cache_externalizes_and_hydrates_legacy_and_new_state(db):
    from app.services.research_artifact_service import ResearchArtifactService
    service = ResearchArtifactService(db)
    cache = {str(i): {'decision': 'include', 'note': 'data' * 80} for i in range(200)}
    stored = service.externalize_state('s', {'retrieval_screening_cache': cache})
    assert 'retrieval_screening_cache' not in stored
    assert stored['artifact_manifest']['retrieval_screening_cache']['shape'] == 'json_object'
    assert len(stored['artifact_manifest']['retrieval_screening_cache']['items']) > 1
    assert service.hydrate_state('s', stored)['retrieval_screening_cache'] == cache
    assert service.hydrate_state('s', {'retrieval_screening_cache': cache})['retrieval_screening_cache'] == cache


def test_new_research_resets_work_counters_after_reconciling_paid_attempts(db):
    old = ResearchRuntimeRepository(db, 's')
    ledger = {'decision_rounds': 96, 'retrieval_used': 64, 'recovery_used': 10,
              'actions_reserved': 64, 'llm_tokens': 100, 'llm_requests': 3, 'tokens_reserved': 20}
    old.acquire({}, ledger)
    db.add(ResearchAttemptModel(attempt_id='interrupted', session_id='s', reserved_tokens=20, status='running'))
    db.commit()
    old.release(ledger)
    new = ResearchRuntimeRepository(db, 's')
    current = {}
    try:
        new.acquire({}, current, new_research=True)
        assert current['decision_rounds'] == current['retrieval_used'] == current['recovery_used'] == 0
        assert current['llm_tokens'] == 120 and current['llm_requests'] == 3
        assert current['tokens_reserved'] == 0
        assert current['prior_task_usage']['decision_rounds'] == 96
        assert current['research_generation'] == 1
    finally:
        new.release(current)


def test_failed_writer_audit_survives_database_reopen_without_child_checkpoint(db):
    from app.services.writer_support import read_candidate, record_candidate
    from tests.test_context_writer_repair import plan
    from tests.test_context_writer_repair import state as writer_state
    current = writer_state()
    current.update(session_id="s", writing_plans=[plan().model_dump(mode="json")])
    def fail(working):
        record_candidate(working, plan(), "initial", "audit body", "audit body", {"valid": False})
        working['review'] = 'failed business patch'
        raise ValueError('writer failed')
    with budget_scope(current):
        with durable_scope(db, "s", current, current['agent_execution_budget']):
            with pytest.raises(ValueError, match='writer failed'):
                AgentController().execute(role=AgentRole.WRITING, operation='generate_deliverables',
                    objective='audit crash window', state=current, handler=fail)
    with Session(db.bind) as reopened:
        restored = ResearchRuntimeRepository(reopened, 's').restore()
        assert read_candidate(restored, restored['writer_candidates'][0]['candidate_id'])['raw_text'] == 'audit body'
        assert restored.get('review') != 'failed business patch'
        row = reopened.scalar(select(ResearchTaskModel))
        assert row.status == 'failed'
        assert json.loads(row.result_json)['status'] == 'failed'


def test_failure_audit_and_status_roll_back_together(db, monkeypatch):
    from app.services.research_artifact_service import ResearchArtifactService
    runtime = ResearchRuntimeRepository(db, 's')
    runtime.acquire(state(), {})
    t = task()
    runtime.begin_task(t, {})
    def broken(*args):
        raise ValueError('storage failed')
    monkeypatch.setattr(ResearchArtifactService, 'externalize_state', broken)
    with pytest.raises(ValueError, match='storage failed'):
        runtime.fail_task(t.task_id, 'failed', {}, audit_state={'writer_candidates': []})
    assert db.get(ResearchTaskModel, t.task_id).status == 'running'
    assert db.scalar(select(func.count()).select_from(ResearchCheckpointModel)) == 0
    assert db.get(ResearchRuntimeModel, 's').version == runtime.version


def test_recent_task_history_is_bounded_and_full_results_remain_queryable(db):
    current = state()
    ids = []
    with budget_scope(current):
        with durable_scope(db, 's', current, current['agent_execution_budget']) as runtime:
            for index in range(20):
                result = AgentController().execute(role=AgentRole.SEARCH, operation='search_and_rank',
                    objective=f'search {index}', state=current,
                    handler=lambda working: working.update(candidate_papers=[{'paper_id': 'p'}]))
                ids.append(result.idempotency_key)
            assert len(current['agent_task_results']) == 16
            assert runtime.completed_task(ids[0])['idempotency_key'] == ids[0]
            assert runtime.completed_task('absent') is None
            assert len(runtime.restore()['agent_task_results']) == 16
            def must_not_run(working):
                pytest.fail('evicted completed operation must load from the indexed task table')
            cached = AgentController().execute(role=AgentRole.SEARCH, operation='search_and_rank',
                objective='search 1', state=current, handler=must_not_run)
            assert cached.idempotency_key == ids[1]
    assert db.scalar(select(func.count()).select_from(ResearchTaskModel)) == 20


def task(key="one"):
    return AgentTask(role=AgentRole.SEARCH, operation="search_and_rank", objective="search",
        source_state_version="1", source_state_fingerprint="fp", idempotency_key=key)


def result(t):
    return AgentTaskResult(task_id=t.task_id, role=t.role, operation=t.operation,
        status=AgentTaskStatus.COMPLETED, input_state_fingerprint="fp")


def test_controller_begin_task_failure_bypasses_terminal_handlers(db, monkeypatch):
    current = state()
    current["research_plan"]["task_graph"] = [{"operation": "search", "status": "pending"}]
    failure = RuntimeConflict("begin_task failed")
    calls = []

    with budget_scope(current):
        ledger = current["agent_execution_budget"]
        with durable_scope(db, "s", current, ledger) as runtime:
            def reject_begin(task, task_ledger, *, resource_state):
                calls.append(task.task_id)
                assert task_ledger is ledger
                assert resource_state is current
                assert ledger["actions_reserved"] == 1
                raise failure

            monkeypatch.setattr(runtime, "begin_task", reject_begin)
            monkeypatch.setattr(runtime, "fail_task", lambda *a, **k: pytest.fail("settled an unstarted task"))
            with pytest.raises(RuntimeConflict) as caught:
                AgentController().execute(
                    role=AgentRole.SEARCH, operation="search_and_rank", objective="search",
                    state=current, handler=lambda working: pytest.fail("ran an unstarted task"),
                )

            assert caught.value is failure
            assert len(calls) == 1
            assert ledger["actions_committed"] == 0
            assert db.get(ResearchTaskModel, calls[0]) is None
            assert current["research_plan"]["task_graph"][0]["status"] == "running"
            assert "agent_execution_status" not in current
            assert "agent_task_results" not in current


def test_controller_stale_merge_settles_with_bound_result_and_returns_it(db, monkeypatch):
    current = state()
    current["research_plan"]["task_graph"] = [{"operation": "search", "status": "pending"}]
    settlements = []

    def change_source_after_execution_started(working):
        working["candidate_papers"] = [{"paper_id": "stale-candidate"}]
        current["required_reference_count"] = 99
        current["max_papers_explicit"] = True

    with budget_scope(current):
        ledger = current["agent_execution_budget"]
        with durable_scope(db, "s", current, ledger) as runtime:
            fail_task = runtime.fail_task

            def record_stale(task_id, terminal, task_ledger, *, result):
                assert task_ledger is ledger
                assert current["agent_execution_status"] == "running"
                assert current["research_plan"]["task_graph"][0]["status"] == "running"
                assert "agent_task_results" not in current
                settlements.append((task_id, terminal, result))
                return fail_task(task_id, terminal, task_ledger, result=result)

            monkeypatch.setattr(runtime, "fail_task", record_stale)
            result = AgentController().execute(
                role=AgentRole.SEARCH, operation="search_and_rank", objective="search",
                state=current, handler=change_source_after_execution_started,
            )
            raw = result.model_dump(mode="json")
            assert result.status == AgentTaskStatus.STALE
            assert result.error == "source_state_changed_before_commit"
            assert settlements == [(result.task_id, "stale", raw)]
            assert current["agent_execution_status"] == "stale"
            assert current["research_plan"]["task_graph"][0]["status"] == "invalidated"
            assert current["agent_task_results"] == [raw]
            assert "candidate_papers" not in current
            assert current["required_reference_count"] == 99
            assert ledger["actions_reserved"] == 1
            assert ledger["actions_committed"] == 0

    with Session(db.bind) as reopened:
        task_row = reopened.get(ResearchTaskModel, result.task_id)
        assert task_row.status == "stale"
        assert json.loads(task_row.result_json) == raw


def test_two_workers_cannot_acquire_same_live_session(db):
    a = ResearchRuntimeRepository(db, "s")
    a.acquire({}, {})
    with Session(db.bind) as other:
        b = ResearchRuntimeRepository(other, "s")
        with pytest.raises(RuntimeConflict):
            b.acquire({}, {})


def test_preselected_action_and_dequeue_commit_in_one_checkpoint(db):
    current = state()
    current["agent_mandatory_actions"] = [{"action": "search_and_rank"}]
    with budget_scope(current):
        with durable_scope(db, "s", current, current["agent_execution_budget"]) as runtime:
            AgentController().execute(
                role=AgentRole.SEARCH,
                operation="search_and_rank",
                objective="履行已选检索",
                state=current,
                handler=lambda working: working.update(candidate_papers=[{"paper_id": "p1"}]),
                consume_mandatory_action=True,
            )
            checkpoint = runtime.restore()
            assert checkpoint["candidate_papers"] == [{"paper_id": "p1"}]
            assert not checkpoint.get("agent_mandatory_actions")
            assert not current.get("agent_mandatory_actions")


def test_simultaneous_first_acquire_has_exactly_one_owner(db):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    barrier = Barrier(2)
    def acquire():
        with Session(db.bind) as worker:
            repository = ResearchRuntimeRepository(worker, "first-race")
            barrier.wait(timeout=5)
            try:
                repository.acquire({}, {})
                return "owner"
            except RuntimeConflict:
                return "rejected"
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(acquire) for _ in range(2)]
        assert sorted(item.result(timeout=10) for item in futures) == ["owner", "rejected"]


def test_cas_rejects_other_writer_without_partial_task_or_artifact_commit(db):
    r = ResearchRuntimeRepository(db, "s")
    r.acquire({}, {})
    t = task()
    r.begin_task(t, {})
    with Session(db.bind) as other:
        other.execute(update(ResearchRuntimeModel).where(ResearchRuntimeModel.session_id == "s").values(version=1))
        other.commit()
    with pytest.raises(RuntimeConflict):
        r.snapshot({"paper_cards": [{"paper_id": "old"}]}, task=t, result=result(t))
    assert db.get(ResearchTaskModel, t.task_id).status == "running"
    assert db.scalar(select(func.count()).select_from(ResearchCheckpointModel)) == 0


def test_cancel_before_commit_rejects_late_result_but_retains_paid_usage(db):
    current = state()
    with budget_scope(current):
        ledger = current["agent_execution_budget"]
        with durable_scope(db, "s", current, ledger):
            def handler(working):
                response = NS(usage=NS(prompt_tokens=10, completion_tokens=5))
                client = NS(chat=NS(completions=NS(create=lambda **kw: response)))
                budgeted_create(client, messages=[], max_tokens=10)
                working["candidate_papers"] = [{"paper_id": "late"}]
                with Session(db.bind) as other:
                    cancel_runtime(other, "s")
                    other.commit()
            with pytest.raises(AgentExecutionCancelled):
                AgentController().execute(role=AgentRole.SEARCH, operation="search_and_rank",
                    objective="search", state=current, handler=handler)
            assert "candidate_papers" not in current
            assert ledger["llm_tokens"] == 15
    assert db.scalar(select(ResearchTaskModel)).status == "cancelled"
    assert json.loads(db.get(ResearchRuntimeModel, "s").budget_json)["llm_tokens"] == 15


def test_budget_refusal_marks_task_blocked_instead_of_user_cancelled(db):
    from app.agent.execution_budget import AgentBudgetExceeded
    current = state()
    current["agent_execution_budget"] = {"token_limit": 1}
    with budget_scope(current):
        with durable_scope(db, "s", current, current["agent_execution_budget"]):
            def handler(working):
                budgeted_create(NS(), messages=[], max_tokens=20)
            with pytest.raises(AgentBudgetExceeded):
                AgentController().execute(role=AgentRole.SEARCH, operation="search_and_rank",
                    objective="search", state=current, handler=handler)
    assert db.scalar(select(ResearchTaskModel)).status == "blocked"
    assert current["agent_execution_status"] == "blocked"


def test_crash_with_unsettled_request_marks_uncertain_and_never_repeats_same_task(db):
    a = ResearchRuntimeRepository(db, "s", ttl=100)
    ledger = {"llm_tokens": 0, "tokens_reserved": 400}
    a.acquire({}, ledger)
    t = task()
    a.begin_task(t, ledger)
    a.reserve_attempt(t.task_id, 400, ledger)
    db.execute(update(ResearchRuntimeModel).values(lease_until=time.time() - 1))
    db.commit()
    with Session(db.bind) as other:
        b = ResearchRuntimeRepository(other, "s")
        restored_ledger = {}
        b.acquire({}, restored_ledger)
        assert restored_ledger["llm_tokens"] == 400
        assert restored_ledger["tokens_reserved"] == 0
        with pytest.raises(RuntimeConflict, match="interrupted"):
            b.begin_task(t, restored_ledger)
        assert other.scalar(select(ResearchAttemptModel)).status == "uncertain"


def test_atomic_snapshot_restores_committed_evidence_after_restart(db):
    current = state()
    with budget_scope(current):
        with durable_scope(db, "s", current, current["agent_execution_budget"]):
            AgentController().execute(role=AgentRole.SEARCH, operation="search_and_rank",
                objective="search", state=current,
                handler=lambda working: working.update(candidate_papers=[{"paper_id": "p1"}]))
    with Session(db.bind) as other:
        runtime = ResearchRuntimeRepository(other, "s")
        runtime.acquire({}, {})
        restored = runtime.restore()
        assert restored["candidate_papers"] == [{"paper_id": "p1"}]
        assert restored["agent_task_results"][0]["status"] == "completed"
        assert other.scalar(select(ResearchTaskModel)).status == "completed"
        assert other.scalar(select(func.count()).select_from(ResearchCheckpointModel)) == 1


def test_commit_failure_rolls_back_state_task_and_snapshot(db, monkeypatch):
    from app.services.research_artifact_service import ResearchArtifactService
    runtime = ResearchRuntimeRepository(db, "s")
    runtime.acquire({}, {})
    t = task()
    runtime.begin_task(t, {})
    def fail(*args, **kwargs):
        raise RuntimeError("disk fault")
    monkeypatch.setattr(ResearchArtifactService, "externalize_state", fail)
    with pytest.raises(RuntimeError, match="disk fault"):
        runtime.snapshot({}, task=t, result=result(t))
    assert db.get(ResearchRuntimeModel, "s").version == 0
    assert db.get(ResearchTaskModel, t.task_id).status == "running"


def test_cancelled_response_is_still_counted_in_metrics(db):
    from app.core.metrics import get_metrics_collector
    from app.services.llm_service import LLMService
    service = LLMService()
    service.api_key, service.backup_enabled = "test", False
    def create(**kw):
        with Session(db.bind) as other:
            cancel_runtime(other, "s")
            other.commit()
        return NS(usage=NS(prompt_tokens=10, completion_tokens=5),
            choices=[NS(message=NS(content="paid", reasoning_content=None), finish_reason="stop")])
    service._client = NS(chat=NS(completions=NS(create=create)))
    get_metrics_collector().reset()
    current = state()
    with budget_scope(current):
        with durable_scope(db, "s", current, current["agent_execution_budget"]):
            with pytest.raises(AgentExecutionCancelled):
                service.complete("test", max_tokens=20)
    assert get_metrics_collector().get_token_report()["total_tokens"] == 15


def test_late_old_owner_cannot_settle_over_recovered_budget(db):
    old = ResearchRuntimeRepository(db, "s")
    ledger = {"llm_tokens": 0, "tokens_reserved": 400}
    old.acquire({}, ledger)
    attempt = old.reserve_attempt(None, 400, ledger)
    db.execute(update(ResearchRuntimeModel).values(lease_until=time.time() - 1))
    db.commit()
    with Session(db.bind) as other:
        new = ResearchRuntimeRepository(other, "s")
        recovered = {}
        new.acquire({}, recovered)
        old.settle_attempt(attempt, {"total_tokens": 10}, {"llm_tokens": 10}, estimated=False)
        assert json.loads(other.get(ResearchRuntimeModel, "s", populate_existing=True).budget_json)["llm_tokens"] == 400


def test_repeated_terminal_calls_do_not_double_settle_or_duplicate_events(db):
    r = ResearchRuntimeRepository(db, "s")
    r.acquire({}, {})
    t = task()
    r.begin_task(t, {})
    attempt = r.reserve_attempt(t.task_id, 400, {})
    r.settle_attempt(attempt, {"total_tokens": 10}, {"llm_tokens": 10}, estimated=False)
    r.settle_attempt(attempt, {"total_tokens": 10}, {"llm_tokens": 20}, estimated=False)
    assert json.loads(db.get(ResearchRuntimeModel, "s").budget_json)["llm_tokens"] == 10
    r.fail_task(t.task_id, "failed", {"llm_tokens": 10})
    r.fail_task(t.task_id, "cancelled", {"llm_tokens": 10})
    assert db.get(ResearchTaskModel, t.task_id).status == "failed"


def test_public_session_save_cannot_publish_after_cancel(db):
    from app.services.research_session_store import ResearchSessionStore
    current = state()
    with budget_scope(current):
        with durable_scope(db, "s", current, current["agent_execution_budget"]):
            with Session(db.bind) as other:
                cancel_runtime(other, "s")
                other.commit()
            with pytest.raises(RuntimeConflict):
                ResearchSessionStore(db).save("s", "completed", "test", {"result_snapshot": {"answer": "late"}})
            db.rollback()


def test_session_read_restores_newer_checkpoint_with_structured_diagnostics(db):
    from app.schemas.paper_schema import SourceDiagnostic
    from app.services.research_session_store import ResearchSessionStore
    repo = ResearchSessionStore(db)
    repo.save("s", "running", "test", {"editable_research_state": {"topic": "old"}})
    db.commit()
    runtime = ResearchRuntimeRepository(db, "s")
    runtime.acquire({}, {})
    runtime.snapshot({"topic": "new", "source_diagnostics": [SourceDiagnostic(source="cnki", status="success")],
                      "paper_cards": [{"paper_id": "p1"}]}, ledger={"llm_tokens": 12})
    runtime.release({"llm_tokens": 12})
    with Session(db.bind) as fresh:
        restored = ResearchSessionStore(fresh).get("s")["state"]["editable_research_state"]
        assert restored["topic"] == "new"
        assert restored["paper_cards"] == [{"paper_id": "p1"}]
        assert restored["source_diagnostics"][0]["source"] == "cnki"
        assert restored["agent_execution_budget"]["llm_tokens"] == 12


def test_large_task_patch_is_fragmented_and_restored_without_dropping_evidence(db):
    from app.services.research_artifact_service import ResearchArtifactService
    service = ResearchArtifactService(db)
    results = [{"state_patch": {"candidate_papers": [
        {"paper_id": str(i), "abstract": "evidence " * 1000} for i in range(45)]}}]
    stored = service.externalize_state("s", {"agent_task_results": results})
    assert len(stored["artifact_manifest"]["agent_task_results"]["items"]) > 1
    assert service.hydrate_state("s", stored)["agent_task_results"] == results


def test_cleared_claim_plans_do_not_reappear_from_old_artifact_manifest(db):
    from app.services.research_artifact_service import ResearchArtifactService

    service = ResearchArtifactService(db)
    state = {"paper_cards": [{"paper_id": "p1"}],
             "claim_plans": [{"claim_id": "old"}]}
    stored = service.externalize_state("s", state)
    live = service.hydrate_state("s", stored)
    live.pop("claim_plans")
    cleared = service.externalize_state("s", live)
    restored = service.hydrate_state("s", cleared)
    assert "claim_plans" not in restored
    assert "claim_plans" not in cleared["artifact_manifest"]
    assert restored["paper_cards"] == [{"paper_id": "p1"}]


def test_additive_runtime_migration_is_idempotent_and_preserves_existing_session(tmp_path):
    from app.database.models import ResearchSessionModel
    from scripts.migrate_agent_runtime import migrate
    engine = create_engine("sqlite:///" + str(tmp_path / "old.db"))
    ResearchSessionModel.__table__.create(engine)
    with Session(engine) as db:
        db.add(ResearchSessionModel(session_id="old", original_query="preserve"))
        db.commit()
    migrate(engine)
    migrate(engine)
    with Session(engine) as db:
        assert db.get(ResearchSessionModel, "old").original_query == "preserve"
        assert db.scalar(select(func.count()).select_from(ResearchRuntimeModel)) == 0
    engine.dispose()


def test_explicit_resume_uses_committed_state_and_keeps_budget_and_constraints(db, monkeypatch):
    from app.schemas.agent_schema import AgentRequest
    from app.services.research_conversation_service import ResearchConversationService
    from app.services.research_session_store import ResearchSessionStore
    repo = ResearchSessionStore(db)
    repo.save("s", "failed", "original topic", {"editable_research_state": {"topic": "old"}})
    db.commit()
    runtime = ResearchRuntimeRepository(db, "s")
    ledger = {"llm_tokens": 456, "actions_reserved": 3, "decision_rounds": 12,
              "retrieval_used": 5, "recovery_used": 2}
    runtime.acquire({}, ledger)
    runtime.snapshot({**state(), "required_reference_count": 40, "start_year": 2024, "end_year": 2026,
                      "paper_cards": [{"paper_id": "p1"}], "user_operation_sequence": 2}, ledger=ledger)
    runtime.release(ledger)
    seen = {}
    def run(current, **kwargs):
        from app.agent.execution_budget import active_budget
        seen.update(copy.deepcopy(current))
        seen["budget"] = dict(active_budget()["ledger"])
        return {"status": "blocked", "research_state": current}
    monkeypatch.setattr("app.agent.graph._run_autonomous_pipeline", run)
    service = ResearchConversationService(db, llm=object())
    monkeypatch.setattr(service, "_persist_or_pause_result", lambda sid, query, saved, result: result)
    service.handle(AgentRequest(session_id="s", user_query="继续", resume_from_checkpoint=True))
    assert seen["paper_cards"] == [{"paper_id": "p1"}]
    assert seen["required_reference_count"] == 40
    assert (seen["start_year"], seen["end_year"]) == (2024, 2026)
    assert seen["budget"]["llm_tokens"] == 456
    assert seen["budget"]["decision_rounds"] == 12
    assert seen["budget"]["retrieval_used"] == 5
    assert seen["budget"]["recovery_used"] == 2
    assert seen["user_operation_sequence"] == 3


def test_resume_retires_writing_delegation_and_rebuilds_only_stale_card(db, monkeypatch):
    from app.agent import extraction_reuse
    from app.agent.react_context import ReActContext
    from app.core.config import get_settings
    from app.database.delegation_repository import DelegationRepository
    from app.schemas.agent_decision_schema import AgentDecision
    from app.schemas.agent_schema import AgentRequest
    from app.schemas.delegation_schema import DelegationGrant
    from app.services.durable_execution_service import active_runtime
    from app.services.research_conversation_service import ResearchConversationService
    from app.services.research_session_store import ResearchSessionStore

    repo = ResearchSessionStore(db)
    repo.save("s", "failed", "test", {"editable_research_state": {"topic": "test"}})
    db.commit()
    runtime = ResearchRuntimeRepository(db, "s")
    ledger = {"llm_tokens": 456, "decision_rounds": 3}
    runtime.acquire({}, ledger)
    current = {**state(), "architecture_version": 2, "delivery_mode": "strict",
               "required_reference_count": 10, "start_year": 2022,
               "review": "Old candidate", "quality_gate": {"passed": True},
               "claim_plans": [{"claim_id": "old"}], "pending_result_validation": True,
               "agent_mandatory_actions": [{"action": "validate_result"}],
               "published_versions": [{"version": 1, "body": "Published history"}],
               "pending_evidence_recovery": {"kind": "prewriting", "cards_extracted": True}}
    grant = DelegationGrant(session_id="s", role=AgentRole.WRITING, profile="single_action",
                            goal="Write", goal_fingerprint="old", allowed_actions=("generate_deliverables",))
    DelegationRepository(runtime).create(grant)
    current["active_delegation_id"] = grant.delegation_id
    ReActContext(current).proposed(AgentDecision(action="delegate_agent"))
    papers = [{"paper_id": pid, "title": pid, "abstract": "Source evidence"} for pid in ("p1", "p2")]
    cards = [{**paper, "evidence_spans": [{"evidence_id": "e", "text": "Source evidence",
               "source_type": "abstract", "char_start": 0, "char_end": 15}]} for paper in papers]
    current.update(paper_details=papers, paper_cards=cards)
    with monkeypatch.context() as patch:
        patch.setattr(extraction_reuse, "CONTINUATION_POLICY_VERSION", "old")
        stale_key = extraction_reuse.extraction_fingerprint(papers[0], None, "test", get_settings())
    # 旧卡缺少后来补上的 DOI，恢复时仍须按同一 paper_id 找到它。
    papers[0]["doi"] = "10.1234/updated"
    good_key = extraction_reuse.extraction_fingerprint(papers[1], None, "test", get_settings())
    current["extraction_cache"] = {stale_key: cards[0], good_key: cards[1]}
    runtime.snapshot(current, ledger=ledger)
    runtime.release(ledger)

    seen = []

    def run(current, **kwargs):
        saved = active_runtime().restore()
        assert saved["pending_card_rebuild_ids"] == ["p1"]
        assert [card["paper_id"] for card in saved["paper_cards"]] == ["p2"]
        for key in ("claim_plans", "quality_gate", "review", "pending_result_validation", "active_delegation_id"):
            assert key not in saved
        assert saved["agent_mandatory_actions"] == [{"action": "extract_paper_cards"}]
        assert "cards_extracted" not in saved["pending_evidence_recovery"]
        assert not saved["main_agent_trajectory"].get("pending")
        delegated = DelegationRepository(active_runtime())
        assert delegated.active() is None
        assert delegated.read(grant.delegation_id)[0].status == "stale"
        assert saved["published_versions"] == [{"version": 1, "body": "Published history"}]
        assert saved["required_reference_count"] == 10 and saved["start_year"] == 2022
        assert saved["agent_execution_budget"]["llm_tokens"] == 456
        seen.append(True)
        return {"status": "blocked", "research_state": current}

    monkeypatch.setattr("app.agent.graph._run_autonomous_pipeline", run)
    service = ResearchConversationService(db, llm=object())
    monkeypatch.setattr(service, "_persist_or_pause_result", lambda sid, query, saved, result: result)
    service.handle(AgentRequest(session_id="s", user_query="继续", resume_from_checkpoint=True))
    assert seen == [True]


def test_losing_job_cancel_race_does_not_cancel_live_runtime(db, monkeypatch):
    from app.database.repositories import ResearchJobRepository
    from app.services.research_job_service import ResearchJobService
    ResearchJobRepository(db).create("job", "s", {"user_query": "test"})
    db.commit()
    runtime = ResearchRuntimeRepository(db, "s")
    runtime.acquire({}, {})
    service = ResearchJobService(db)
    monkeypatch.setattr(service.repo, "update_status_if_in", lambda *args, **kwargs: 0)
    service.cancel("job")
    assert not db.get(ResearchRuntimeModel, "s", populate_existing=True).cancelled


def test_duplicate_job_delivery_never_executes_completed_job_again(db, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    from app.database.repositories import ResearchJobRepository
    from app.services.research_conversation_service import ResearchConversationService
    from app.services.research_job_service import ResearchJobService
    ResearchJobRepository(db).create("job", "s", {"session_id": "s", "user_query": "test"})
    db.commit()
    calls = []
    monkeypatch.setattr("app.services.research_job_service.SessionLocal", sessionmaker(bind=db.bind))
    monkeypatch.setattr(ResearchConversationService, "handle", lambda *args: calls.append(1) or {"status": "blocked"})
    ResearchJobService._run_job("job")
    ResearchJobService._run_job("job")
    assert calls == [1]


# ---------- 租约心跳（2026-09-27 事故回归） ----------


def test_expired_lease_cannot_be_revived_by_same_owner(db, monkeypatch):
    monkeypatch.setattr(ResearchRuntimeRepository, "_start_heartbeat", lambda self: None)
    repo = ResearchRuntimeRepository(db, "expired")
    repo.acquire({}, {})
    expired = time.time() - 10
    db.execute(update(ResearchRuntimeModel).where(
        ResearchRuntimeModel.session_id == "expired").values(lease_until=expired))
    db.commit()
    assert repo._renew_lease() is False
    assert db.get(ResearchRuntimeModel, "expired", populate_existing=True).lease_until == expired


@pytest.mark.parametrize("operation", ["renew", "snapshot", "publish"])
def test_write_waiting_for_sqlite_writer_cannot_use_expired_lease(db, monkeypatch, operation):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from sqlalchemy import event
    monkeypatch.setattr(ResearchRuntimeRepository, "_start_heartbeat", lambda self: None)
    repo = ResearchRuntimeRepository(db, "waiting", ttl=10)
    repo.acquire({}, {})
    waiting = Event()
    def before_execute(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("UPDATE research_runtime"):
            waiting.set()
    def execute():
        if operation == "renew":
            return repo._renew_lease()
        if operation == "snapshot":
            return repo.snapshot({"answer": "must not publish"})
        with repo.transaction():
            return repo.authorize_session_save("completed")
    # WHY: 先持写锁，再让续约等待；锁释放时原租约已经过期，不能使用等锁前的时间。
    with Session(db.bind) as writer:
        expires = time.time() + 0.3
        writer.execute(update(ResearchRuntimeModel).where(
            ResearchRuntimeModel.session_id == "waiting").values(lease_until=expires))
        event.listen(db.bind, "before_cursor_execute", before_execute)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(execute)
                assert waiting.wait(2)
                time.sleep(0.4)
                writer.commit()
                if operation == "renew":
                    assert future.result(timeout=5) is False
                else:
                    with pytest.raises(RuntimeConflict):
                        future.result(timeout=5)
        finally:
            event.remove(db.bind, "before_cursor_execute", before_execute)


def test_expired_owner_can_account_paid_response_then_release_without_publishing(db, monkeypatch):
    monkeypatch.setattr(ResearchRuntimeRepository, "_start_heartbeat", lambda self: None)
    repo = ResearchRuntimeRepository(db, "expired-paid")
    ledger = {"llm_tokens": 0, "tokens_reserved": 100}
    repo.acquire({}, ledger)
    attempt = repo.reserve_attempt(None, 100, ledger)
    db.execute(update(ResearchRuntimeModel).where(
        ResearchRuntimeModel.session_id == "expired-paid").values(lease_until=time.time() - 10))
    db.commit()
    paid = {"llm_tokens": 25, "tokens_reserved": 0}
    repo.settle_attempt(attempt, {"total_tokens": 25}, paid, estimated=False)
    assert json.loads(db.get(ResearchRuntimeModel, "expired-paid").budget_json) == paid
    with pytest.raises(RuntimeConflict):
        repo.snapshot({"answer": "must not publish"})
    repo.release(paid)
    row = db.get(ResearchRuntimeModel, "expired-paid", populate_existing=True)
    assert row.owner is None
    assert json.loads(row.budget_json) == paid


@pytest.mark.parametrize("operation", ["settle", "fail", "release", "budget", "snapshot", "reserve"])
def test_old_owner_auxiliary_writes_cannot_change_taken_over_runtime(db, monkeypatch, operation):
    monkeypatch.setattr(ResearchRuntimeRepository, "_start_heartbeat", lambda self: None)
    old = ResearchRuntimeRepository(db, "s")
    ledger = {"llm_tokens": 0, "tokens_reserved": 100}
    old.acquire({}, ledger)
    t = task()
    old.begin_task(t, ledger)
    attempt = old.reserve_attempt(t.task_id, 100, ledger)
    db.execute(update(ResearchRuntimeModel).where(
        ResearchRuntimeModel.session_id == "s").values(lease_until=time.time() - 10))
    db.commit()
    with Session(db.bind) as other:
        new = ResearchRuntimeRepository(other, "s")
        recovered = {}
        new.acquire({}, recovered)
        before = other.get(ResearchRuntimeModel, "s", populate_existing=True).budget_json
        actions = {
            "settle": lambda: old.settle_attempt(attempt, {"total_tokens": 1}, {"llm_tokens": 1}, estimated=False),
            "fail": lambda: old.fail_task(t.task_id, "failed", {"llm_tokens": 1}),
            "release": lambda: old.release({"llm_tokens": 1}),
            "budget": lambda: old.persist_budget({"llm_tokens": 1}),
            "snapshot": lambda: old.snapshot({"answer": "stale"}),
            "reserve": lambda: old.reserve_attempt(t.task_id, 1, {"llm_tokens": 1}),
        }
        if operation in {"budget", "snapshot", "reserve"}:
            with pytest.raises(RuntimeConflict):
                actions[operation]()
        else:
            actions[operation]()
        row = other.get(ResearchRuntimeModel, "s", populate_existing=True)
        assert row.owner == new.owner
        assert row.budget_json == before
        assert other.get(ResearchTaskModel, t.task_id, populate_existing=True).status == "interrupted"
        assert other.get(ResearchAttemptModel, attempt, populate_existing=True).status == "uncertain"


def test_budget_owner_is_rechecked_atomically_after_wait_before_update(db, monkeypatch):
    from sqlalchemy import event
    monkeypatch.setattr(ResearchRuntimeRepository, "_start_heartbeat", lambda self: None)
    old = ResearchRuntimeRepository(db, "s", ttl=10)
    old.acquire({}, {"llm_tokens": 50})
    db.execute(update(ResearchRuntimeModel).where(
        ResearchRuntimeModel.session_id == "s").values(lease_until=time.time() + 0.1))
    db.commit()
    takeover = {}
    def before_update(conn, cursor, statement, parameters, context, executemany):
        if takeover or not statement.startswith("UPDATE research_runtime"):
            return
        # WHY: 在旧执行完成读取、真正写入之前过期并接管，证明检查与写入之间没有竞态窗口。
        takeover["started"] = True
        time.sleep(0.15)
        with Session(db.bind) as other:
            new = ResearchRuntimeRepository(other, "s")
            recovered = {}
            new.acquire({}, recovered)
            takeover.update(owner=new.owner, budget=dict(recovered))
    event.listen(db.bind, "before_cursor_execute", before_update)
    try:
        with pytest.raises(RuntimeConflict):
            old.persist_budget({"llm_tokens": 1})
    finally:
        event.remove(db.bind, "before_cursor_execute", before_update)
    row = db.get(ResearchRuntimeModel, "s", populate_existing=True)
    assert row.owner == takeover["owner"]
    assert json.loads(row.budget_json) == takeover["budget"]

def test_heartbeat_renews_lease_while_execution_is_alive(db):
    """健康执行即使单步超过 TTL，心跳也会持续把租约向后推。"""
    repo = ResearchRuntimeRepository(db, "hb-alive", ttl=0.9)
    repo.acquire({}, {})
    try:
        first_until = db.get(ResearchRuntimeModel, "hb-alive").lease_until
        # ttl/3 = 0.3s；等待足够覆盖至少两个续约周期。
        time.sleep(0.75)
        db.expire_all()
        renewed_until = db.get(ResearchRuntimeModel, "hb-alive").lease_until
        assert renewed_until > first_until + 0.3
        repo.check()  # 不抛 RuntimeConflict 即续约生效
    finally:
        repo.release({})


def test_heartbeat_stops_immediately_after_release(db):
    repo = ResearchRuntimeRepository(db, "hb-release", ttl=0.6)
    repo.acquire({}, {})
    repo.release({})
    assert repo._heartbeat_stop.is_set()
    time.sleep(0.5)
    assert not repo._heartbeat_thread.is_alive()
    row = db.get(ResearchRuntimeModel, "hb-release")
    assert row.owner is None
    assert row.lease_until == 0


def test_heartbeat_stops_when_cancelled_and_check_raises_cancelled(db):
    from app.agent.execution_budget import AgentExecutionCancelled

    repo = ResearchRuntimeRepository(db, "hb-cancel", ttl=0.6)
    repo.acquire({}, {})
    cancel_runtime(db, "hb-cancel")
    db.commit()
    with pytest.raises(AgentExecutionCancelled):
        repo.check()
    # 超过两个续约周期后心跳必须自行退出，且没有把租约续上。
    time.sleep(0.7)
    assert not repo._heartbeat_thread.is_alive()
    repo.release({})


def test_heartbeat_stops_after_owner_takeover_without_reviving_lease(db):
    repo = ResearchRuntimeRepository(db, "hb-owner", ttl=0.6)
    repo.acquire({}, {})
    # 模拟租约过期窗口被另一个执行接管。
    db.execute(update(ResearchRuntimeModel).where(
        ResearchRuntimeModel.session_id == "hb-owner"
    ).values(owner="another-owner"))
    db.commit()
    time.sleep(0.7)
    assert not repo._heartbeat_thread.is_alive()
    with pytest.raises(RuntimeConflict):
        repo.check()
    assert db.get(ResearchRuntimeModel, "hb-owner").owner == "another-owner"


def test_heartbeat_renews_through_independent_connection_when_worker_session_closed(db):
    """续约不依赖工作线程的请求级 Session：worker session 关闭后心跳仍在续。"""
    repo = ResearchRuntimeRepository(db, "hb-detached", ttl=0.6)
    repo.acquire({}, {})
    try:
        first_until = db.get(ResearchRuntimeModel, "hb-detached").lease_until
        # 事故根因：心跳曾与工作线程共用同一个 SQLAlchemy Session；这里直接
        # 关掉 worker session，独立连接上的续约必须继续成功。
        db.close()
        assert repo._renew_lease() is True
        time.sleep(0.45)  # ttl/4=0.15，覆盖至少两个后台续约周期
        with Session(db.bind) as reader:
            renewed_until = reader.get(ResearchRuntimeModel, "hb-detached").lease_until
        assert renewed_until > first_until + 0.2
    finally:
        repo.release({})


def test_heartbeat_renews_while_worker_session_is_conversely_hammered(db):
    """工作线程在无锁情况下高频使用自己的 Session 时，心跳续约不得被打断。"""
    import threading

    from sqlalchemy import event, text

    engine = db.bind

    @event.listens_for(engine, "connect")
    def _busy_pragma(dbapi_connection, _record):  # 心跳使用独立新连接
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.close()

    db.execute(text("PRAGMA journal_mode=WAL"))
    db.execute(text("PRAGMA busy_timeout=30000"))
    db.commit()
    repo = ResearchRuntimeRepository(db, "hb-noise", ttl=0.6)
    repo.acquire({}, {})
    stop = threading.Event()

    def hammer():
        # 不经过 runtime.lock：复现服务层 repo.save/progress commit 等
        # 与心跳并发操作同一 worker Session 的真实形态。
        while not stop.wait(0.001):
            db.execute(select(ResearchRuntimeModel).where(
                ResearchRuntimeModel.session_id == "hb-noise"))
            db.commit()

    thread = threading.Thread(target=hammer, daemon=True)
    thread.start()
    try:
        first_until = db.get(ResearchRuntimeModel, "hb-noise").lease_until
        time.sleep(0.75)
        stop.set()
        thread.join(timeout=2)
        db.expire_all()
        renewed_until = db.get(ResearchRuntimeModel, "hb-noise").lease_until
        assert renewed_until > first_until + 0.3
        repo.check()  # 租约仍有效：没有因跨线程 Session 竞争而漏续
    finally:
        stop.set()
        repo.release({})
        event.remove(engine, "connect", _busy_pragma)


def test_checkpoint_gate_raises_stale_once_lease_expired(db):
    """节点边界 checkpoint 必须把过期租约识别为 AgentExecutionStale 终止。"""
    from app.agent.execution import checkpoint
    from app.agent.execution_budget import AgentExecutionStale

    current = state()
    with budget_scope(current):
        with durable_scope(db, "hb-gate", current, current["agent_execution_budget"]):
            db.execute(update(ResearchRuntimeModel).where(
                ResearchRuntimeModel.session_id == "hb-gate"
            ).values(lease_until=time.time() - 1))
            db.commit()
            with pytest.raises(AgentExecutionStale):
                checkpoint(current, "rank_papers", 1, 3, None, None)


def test_llm_layer_converts_lease_conflict_to_stale_termination(db):
    """账本 CAS/租约冲突冒到 LLM 边界时必须转为 Stale，不得包装成可降级 LLM 失败。"""
    from app.agent.execution_budget import AgentExecutionStale
    from app.database.runtime_repository import RuntimeConflict
    from app.services.llm_service import LLMService

    service = LLMService()
    service.api_key, service.backup_enabled = "test", False

    def create(**kwargs):
        raise RuntimeConflict("execution lease expired or changed")

    service._client = NS(chat=NS(completions=NS(create=create)))
    current = state()
    with budget_scope(current):
        with durable_scope(db, "llm-stale", current, current["agent_execution_budget"]):
            with pytest.raises(AgentExecutionStale):
                service.complete("test", max_tokens=20)


def test_check_execution_converts_expired_lease_to_stale_termination(db):
    """租约过期后执行闸门必须抛 AgentExecutionStale 并被所有取消边界透传。"""
    from app.agent.execution_budget import (
        AgentExecutionStale,
        check_execution,
    )

    current = state()
    with budget_scope(current):
        with durable_scope(db, "hb-stale", current, current["agent_execution_budget"]):
            db.execute(update(ResearchRuntimeModel).where(
                ResearchRuntimeModel.session_id == "hb-stale"
            ).values(lease_until=time.time() - 1))
            db.commit()
            with pytest.raises(AgentExecutionStale):
                check_execution()
    assert issubclass(AgentExecutionStale, AgentExecutionCancelled)


def test_explicit_budget_update_preserves_usage_and_survives_restore(db):
    from app.services.research_session_store import ResearchSessionStore
    runtime = ResearchRuntimeRepository(db, "budget-update")
    ledger = {"token_limit": 100000, "llm_tokens": 84601, "retrieval_used": 1}
    runtime.acquire({}, ledger)
    runtime.snapshot({"topic": "研究", "required_reference_count": 40}, ledger=ledger)
    runtime.release(ledger)
    sessions = ResearchSessionStore(db)
    sessions.save(session_id="budget-update", status="blocked", original_query="研究",
        state={"runtime_checkpoint_version": runtime.version, "agent_execution_budget": dict(ledger),
               "editable_research_state": {"agent_execution_budget": dict(ledger)}})
    db.commit()
    updated = runtime.update_token_limit(expected_limit=100000, new_limit=1000000)
    assert updated == {**ledger, "token_limit": 1000000}
    restored = runtime.restore()
    assert restored["agent_execution_budget"] == updated
    assert restored["required_reference_count"] == 40
    public_state = sessions.get("budget-update")["state"]
    assert public_state["agent_execution_budget"] == updated
    assert public_state["editable_research_state"]["agent_execution_budget"] == updated
    event = db.scalar(select(ResearchEventModel).where(ResearchEventModel.event_type == "budget_limit_updated"))
    assert json.loads(event.payload_json)["consumed_tokens"] == 84601
    with pytest.raises(RuntimeConflict):
        runtime.update_token_limit(expected_limit=100000, new_limit=2000000)
    with pytest.raises(ValueError):
        runtime.update_token_limit(expected_limit=1000000, new_limit=10)


def test_budget_update_rejects_owned_runtime_and_queued_job(db):
    from app.database.models import ResearchJobModel
    runtime = ResearchRuntimeRepository(db, "busy-budget")
    ledger = {"token_limit": 100000, "llm_tokens": 123}
    runtime.acquire({}, ledger)
    with pytest.raises(RuntimeConflict):
        runtime.update_token_limit(expected_limit=100000, new_limit=1000000)
    runtime.release(ledger)
    db.add(ResearchJobModel(job_id="budget-job", session_id="busy-budget", status="queued"))
    db.commit()
    with pytest.raises(RuntimeConflict):
        runtime.update_token_limit(expected_limit=100000, new_limit=1000000)
    assert json.loads(db.get(ResearchRuntimeModel, "busy-budget").budget_json) == ledger


def test_react_observation_commits_with_task_and_is_restored_without_reexecution(db):
    from app.agent.react_context import ReActContext
    from app.schemas.agent_decision_schema import AgentDecision
    from app.services.llm_service import LLMService
    from app.services.research_artifact_service import ResearchArtifactService
    from app.services.research_execution_service import _STORE

    current = state()
    ReActContext(current).proposed(AgentDecision(
        action="search_and_rank", transport="native_tool", tool_call_id="search-call"))
    token = _STORE.set(ResearchArtifactService(db))
    try:
        with budget_scope(current):
            with durable_scope(db, "s", current, current["agent_execution_budget"]) as runtime:
                AgentController().execute(
                    role=AgentRole.SEARCH, operation="search_and_rank", objective="search",
                    state=current,
                    handler=lambda working: working.update(candidate_papers=[{"paper_id": "p1"}]),
                )
                # Simulate restart at the Controller commit, before MainAgentLoop returns.
                restored = runtime.restore()
                trajectory = restored["main_agent_trajectory"]
                assert not trajectory.get("pending")
                assert trajectory["messages"][-1]["tool_call_id"] == "search-call"
                assert json.loads(trajectory["messages"][-1]["content"])["status"] == "completed"
                LLMService._validate_messages(trajectory["messages"])
                assert restored["candidate_papers"] == [{"paper_id": "p1"}]
    finally:
        _STORE.reset(token)
