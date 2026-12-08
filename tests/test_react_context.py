"""Cache prefix, bounded feedback, epoch compaction and durable recovery contracts."""

import copy
import json
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agent.context_builder import build_main_agent_context
from app.agent.context_compaction import compact_main_context
from tests.reference_v1.main_loop import MainAgentLoop
from tests.reference_v1.main_policy import AgentDecisionError, MainAgentPolicy
from app.agent.react_context import ContextBudgetExceeded, ReActContext, encode, estimate_tokens
from app.core.config import get_settings
from app.database.models import Base
from app.schemas.agent_decision_schema import AgentDecision
from app.services.llm_service import LLMService
from app.services.research_artifact_service import ResearchArtifactService
from app.services.research_execution_service import _STORE


@pytest.fixture
def store():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = ResearchArtifactService(db)
        token = _STORE.set(service)
        try:
            yield service
        finally:
            _STORE.reset(token)
    engine.dispose()


def state():
    return {
        "session_id": "s",
        "user_query": "研究主题，禁止扩大时间范围",
        "topic": "主题",
        "year_range_explicit": True,
        "start_year": 2022,
        "end_year": 2025,
        "user_clarifications": ["只使用有出处的证据"],
        "steps": [],
        "errors": [],
    }


class Decisions:
    def __init__(self, native):
        self.native_tools_enabled = native
        self.requests = []
        self.tools = []
        self.action = "search_and_rank"

    def complete_tool_call(self, messages, *, tools, operation):
        LLMService._validate_messages(messages)
        self.requests.append(copy.deepcopy(messages))
        self.tools.append(copy.deepcopy(tools))
        return {
            "name": self.action,
            "arguments": {},
            "tool_call_id": "call-" + str(len(self.requests)),
        }

    def complete_messages(self, messages, **kwargs):
        LLMService._validate_messages(messages)
        self.requests.append(copy.deepcopy(messages))
        return encode({"action": self.action, "arguments": {}})


@pytest.mark.parametrize("native", [False, True])
def test_requests_append_without_rewriting_prefix_and_survive_restore(store, native):
    current = state()
    llm = Decisions(native)
    policy = MainAgentPolicy(llm)
    trajectory = ReActContext(current)
    context = build_main_agent_context(current)
    policy.decide(context, allowed_actions=["search_and_rank"], trajectory=trajectory)
    trajectory.observe(
        {
            "status": "completed",
            "findings": ["检索到四篇论文"],
            "evidence_refs": ["artifact://verified-evidence"],
        }
    )
    stored = store.externalize_state("s", current)
    assert "main_agent_trajectory" not in stored
    recovered = store.hydrate_state("s", stored)
    assert recovered["main_agent_trajectory"] == current["main_agent_trajectory"]
    llm.action = "request_finish"
    policy.decide(context, allowed_actions=["request_finish"], trajectory=ReActContext(recovered))
    assert llm.requests[1][: len(llm.requests[0])] == llm.requests[0]
    assert "检索到四篇论文" in encode(llm.requests[1])
    assert "artifact://verified-evidence" in encode(llm.requests[1])
    if native:
        assert llm.tools[0] == llm.tools[1]
        tool = next(item for item in llm.requests[1] if item["role"] == "tool")
        assert tool["tool_call_id"] == "call-1"
    with pytest.raises(PermissionError):
        store.hydrate_state("other-session", stored)
    with pytest.raises(PermissionError):
        store.hydrate_state("s", stored, role="main")


def read_archive(store, refs):
    chunks = []
    for ref in refs:
        index = store.resolve("s", ref, role="service")["payload"]
        chunks.extend(
            store.resolve("s", part, role="service")["payload"]["value"]
            for part in index["fragments"]
        )
    return json.loads("".join(chunks))


def test_visible_feedback_is_bounded_and_raw_output_archived(store):
    current = state()
    trajectory = ReActContext(current)
    trajectory.proposed(
        AgentDecision(action="search_and_rank", transport="native_tool", tool_call_id="c")
    )
    payload = {
        "status": "completed",
        "findings": ["verified finding"],
        "evidence_refs": ["artifact://evidence"],
        "raw_document": "RAW_DOCUMENT" * 5000,
    }
    trajectory.observe(payload)
    message = trajectory.data["messages"][-1]
    assert len(message["content"]) <= get_settings().agent_context_tool_result_chars
    assert "RAW_DOCUMENT" not in message["content"]
    feedback = json.loads(message["content"])
    assert feedback["findings"] == ["verified finding"]
    assert feedback["evidence_refs"] == ["artifact://evidence"]
    restored = read_archive(store, feedback["artifact_refs"])
    assert restored == payload


def populated_trajectory():
    current = state()
    trajectory = ReActContext(current)
    goal = build_main_agent_context(current).goal.model_dump(mode="json")
    trajectory.data["goals"] = [goal]
    trajectory.data["messages"] = [{"role": "user", "content": encode({"goal": goal})}]
    for index in range(6):
        trajectory.data["messages"].append({"role": "user", "content": "old status " * 800})
        trajectory.proposed(
            AgentDecision(
                action="search_and_rank",
                transport="native_tool",
                tool_call_id=f"c{index}",
                reason="补检索证据缺口",
            )
        )
        trajectory.observe(
            {
                "status": "completed",
                "findings": [f"finding-{index}"],
                "evidence_refs": [f"artifact://evidence-{index}"],
            }
        )
    return current, trajectory


def test_threshold_compaction_archives_history_and_keeps_constraints_refs_and_pairs(
    store, monkeypatch
):
    current, trajectory = populated_trajectory()
    old_messages = copy.deepcopy(trajectory.data["messages"])
    monkeypatch.setattr(get_settings(), "agent_context_window_tokens", 24000)
    monkeypatch.setattr(get_settings(), "agent_context_compact_ratio", 0.8)
    messages = trajectory.request(
        build_main_agent_context(current),
        system="fixed",
        tools=[],
        allowed_actions=["search_and_rank"],
    )
    assert trajectory.data["epoch"] == 1
    assert messages[0] == {"role": "system", "content": "fixed"}
    LLMService._validate_messages(messages)
    summary = next(
        json.loads(item["content"])["context_checkpoint"]
        for item in messages
        if item["role"] == "user" and "context_checkpoint" in item["content"]
    )
    assert len(summary["observations"]) == 6
    for index in range(6):
        assert f"artifact://evidence-{index}" in encode(summary)
    assert "只使用有出处的证据" in encode(messages)
    assert "禁止扩大时间范围" in encode(messages)
    archive = read_archive(store, trajectory.data["archive_refs"])
    assert archive["messages"] == old_messages
    # Epoch 切换后的历史只保留结构化语义，不重放旧 Provider 的工具/思考协议。
    assert not any(item["role"] in {"assistant", "tool"} for item in messages)
    assert summary["observations"][-1]["decision"]["action"] == "search_and_rank"
    usage = current["agent_context_usage"]
    assert usage["estimated_input_tokens"] < usage["before_compaction_tokens"]
    # No repeated compaction merely because one new status bar was added.
    trajectory.request(
        build_main_agent_context(current), system="fixed", tools=[], allowed_actions=[]
    )
    assert trajectory.data["epoch"] == 1


def checked_blocking_claims(current):
    from app.agent.checking import build_check_report, check_input_fingerprint

    current.update(
        review="待核验的合成稿。",
        writing_version=1,
        quality_gate={"passed": False},
        paper_cards=[{"paper_id": "p1", "evidence_spans": [{
            "evidence_id": "p1:e1", "text": "合成原文片段", "source_type": "full_text", "page": 2,
        }]}],
        claim_plans=[{"claims": [
            {"claim_id": f"planned-{i}", "claim_text": f"常规计划 {i} " + "x" * 240,
             "evidence_ids": ["p1:e1"]} for i in range(20)
        ]}],
        claim_verification={"verification_coverage": 1.0, "factual_claims": 5, "claims": [
            {"claim_id": f"c{i:03}", "section_id": "method", "sentence": "待处理主张",
             "support_status": "unsupported", "evidence_ids": ["p1:e1"] if i != 2 else ["missing:e1"],
             "issues": ["缺少直接支持"]} for i in range(1, 6)
        ]},
    )
    build_check_report(current, check_input_fingerprint(current))
    return current


def test_current_check_blockers_survive_status_and_epoch_compaction(store, monkeypatch):
    current, trajectory = populated_trajectory()
    checked_blocking_claims(current)
    context = compact_main_context(build_main_agent_context(current), max_chars=4000)
    assert not context.state.quality_feedback["weak_claims"]
    monkeypatch.setattr(get_settings(), "agent_context_window_tokens", 24000)

    messages = trajectory.request(context, system="fixed", tools=[], allowed_actions=["recall_context"])

    assert trajectory.data["epoch"] == 1
    page = json.loads(messages[-1]["content"])["state"]["quality_feedback"]["blocking_claims"]
    assert [claim["claim_id"] for claim in page["claims"]] == ["c001", "c002", "c003"]
    assert page["claims"][0]["reviewed_evidence"] == {
        "evidence_id": "p1:e1", "source_ref": "state://paper-card/p1",
    }
    assert page["claims"][1]["reviewed_evidence"] is None
    assert page["total"] == 5 and page["next_offset"] == 3
    assert "合成原文片段" not in messages[-1]["content"]


def test_recall_context_pages_current_check_blockers(store):
    from app.agent.action_registry import validate_arguments
    from app.agent.react_context import execute_context_recall

    current = checked_blocking_claims(state())
    trajectory = ReActContext(current)
    page = build_main_agent_context(current).state.quality_feedback["blocking_claims"]
    arguments = {"evidence_id": page["report_ref"], "offset": page["next_offset"], "limit": 2}
    validate_arguments("recall_context", arguments)
    trajectory.proposed(AgentDecision(action="recall_context", arguments=arguments))

    result = execute_context_recall(trajectory, arguments)

    assert result["status"] == "completed"
    observation = json.loads(trajectory.data["messages"][-1]["content"])["observation"]
    assert [claim["claim_id"] for claim in observation["history"]["claims"]] == ["c004", "c005"]
    assert observation["history"]["next_offset"] is None
    assert observation["evidence_refs"] == []
    for invalid in ({"evidence_id": "p1:e1", "offset": 1}, {**arguments, "offset": -1}):
        with pytest.raises(ValueError, match="offset"):
            validate_arguments("recall_context", invalid)


def test_blocking_claim_page_size_limit_keeps_remaining_claims_reachable(store, monkeypatch):
    from app.services.context_history_service import recall_history

    current = checked_blocking_claims(state())
    page = build_main_agent_context(current).state.quality_feedback["blocking_claims"]
    trajectory = ReActContext(current)
    monkeypatch.setattr(get_settings(), "agent_context_tool_result_chars", 1024)
    seen = []
    offset = 0
    for _ in range(page["total"]):
        result = recall_history(current, trajectory, page["report_ref"], offset=offset)
        history = result["history"]
        assert len(encode(history)) <= 512
        seen.extend(claim["claim_id"] for claim in history["claims"])
        offset = history["next_offset"]
        if offset is None:
            break
        assert offset == len(seen)
    assert seen == ["c001", "c002", "c003", "c004", "c005"]


@pytest.mark.parametrize("change", ["draft", "evidence", "pending", "other_report", "specialist"])
def test_blocking_claim_recall_rejects_stale_or_out_of_scope_reports(store, change):
    from app.services.context_history_service import recall_history

    current = checked_blocking_claims(state())
    report_ref = build_main_agent_context(current).state.quality_feedback["blocking_claims"]["report_ref"]
    if change == "draft":
        current["review"] = "更新后的候选稿。"
    elif change == "evidence":
        current["paper_cards"][0]["evidence_spans"][0]["text"] = "更新的证据。"
    elif change == "pending":
        current["pending_result_validation"] = True
    elif change == "other_report":
        report_ref = "state://check-report/other"
    trajectory = ReActContext(current, namespace="analysis" if change == "specialist" else None)

    if change in {"draft", "evidence", "pending"}:
        assert "blocking_claims" not in build_main_agent_context(current).state.quality_feedback
    assert recall_history(current, trajectory, report_ref)["error"] == "current_check_report_unavailable"


@pytest.mark.parametrize("native", [False, True])
def test_task_main_compacts_with_bound_role_budget_before_sending(store, monkeypatch, native):
    from app.agent.task_main import TaskMainPolicy
    from tests.test_llm_service import _fake_client, _resp, _tool_resp

    settings = get_settings()
    monkeypatch.setattr(settings, "agent_context_window_tokens", 200_000)
    monkeypatch.setattr(settings, "agent_role_model_profiles", encode({
        "main": {
            "context_window_tokens": 20_000,
            "control_plane_max_tokens": 1536,
            "native_tools_enabled": native,
            "fallback": "disabled",
        },
    }))
    current, trajectory = populated_trajectory()
    current["required_reference_count"] = 10
    current["max_papers_explicit"] = True
    llm = LLMService()
    llm.api_key = "test"
    llm.provider = "test"
    requests = []
    arguments = {"reason": "insufficient evidence"}
    response = (_tool_resp("report_blocked", arguments) if native
                else _resp(encode({"action": "report_blocked", "arguments": arguments})))
    llm._client = _fake_client(lambda **kwargs: requests.append(kwargs) or response)

    decision = TaskMainPolicy(llm).decide(
        build_main_agent_context(current), ["report_blocked"], trajectory,
    )

    assert decision.action == "report_blocked"
    assert len(requests) == 1
    request = requests[0]
    usage = current["agent_context_usage"]
    assert trajectory.data["epoch"] == 1
    assert usage["window_tokens"] == 20_000
    assert usage["output_reserve_tokens"] == request["max_tokens"] == 1536
    assert usage["input_budget_tokens"] == 18_464
    assert usage["before_compaction_tokens"] > usage["input_budget_tokens"]
    assert usage["estimated_input_tokens"] == estimate_tokens(request["messages"], request.get("tools", []))
    assert usage["estimated_input_tokens"] <= usage["input_budget_tokens"]
    sent = encode(request["messages"])
    assert "禁止扩大时间范围" in sent
    assert "只使用有出处的证据" in sent
    assert "artifact://evidence-5" in sent
    goal = json.loads(request["messages"][-1]["content"])["goal"]
    hard_constraints = {entry["name"]: entry["value"] for entry in goal["explicit_constraints"] if entry["hard"]}
    assert hard_constraints["required_reference_count"] == 10
    assert hard_constraints["time_range"] == {"start_year": 2022, "end_year": 2025}


def test_threshold_uses_available_input_instead_of_reserved_output(store, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "agent_context_window_tokens", 40_000)
    monkeypatch.setattr(settings, "llm_control_plane_max_tokens", 20_000)
    monkeypatch.setattr(settings, "agent_context_compact_ratio", 0.75)
    current, trajectory = populated_trajectory()
    old_statuses = [message for message in trajectory.data["messages"]
                    if message["content"] and message["content"].startswith("old status ")]
    for message in old_statuses:
        message["content"] = "x" * 1200
    context = build_main_agent_context(current)
    trajectory.request(context, system="fixed", tools=[], allowed_actions=[])
    assert 10_000 <= current["agent_context_usage"]["before_compaction_tokens"] < 15_000
    assert trajectory.data["epoch"] == 0

    trajectory.data["messages"].append({"role": "user", "content": "y" * 1800})
    trajectory.request(context, system="fixed", tools=[], allowed_actions=[])
    assert 15_000 <= current["agent_context_usage"]["before_compaction_tokens"] <= 20_000
    assert trajectory.data["epoch"] == 1


def test_compaction_cannot_drop_hard_requirements_to_fit(store, monkeypatch):
    current, trajectory = populated_trajectory()
    before = copy.deepcopy(trajectory.data)
    context = build_main_agent_context(current)
    context.goal.request += "必须保留的要求" * 5000
    monkeypatch.setattr(get_settings(), "agent_context_window_tokens", 12000)
    with pytest.raises(ContextBudgetExceeded, match="exceeded_after_compaction"):
        trajectory.request(context, system="fixed", tools=[], allowed_actions=[])
    assert trajectory.data == before
    assert context.goal.request.endswith("必须保留的要求" * 5000)


def test_new_goal_is_not_archived_into_previous_epoch(store, monkeypatch):
    current, trajectory = populated_trajectory()
    old = copy.deepcopy(trajectory.data)
    context = build_main_agent_context(current)
    context.goal.request += '新增用户要求'
    monkeypatch.setattr(get_settings(), 'agent_context_window_tokens', 24000)
    trajectory.request(context, system='fixed', tools=[], allowed_actions=[])
    archived = read_archive(store, trajectory.data['archive_refs'])
    assert archived['goals'] == old['goals']
    assert archived['messages'] == old['messages']
    assert trajectory.data['goals'] == [context.goal.model_dump(mode='json')]
    assert encode(trajectory.data['messages']).count('新增用户要求') == 2  # goal + status


@pytest.mark.parametrize('window', [10, 12000])
def test_failed_request_without_memory_does_not_append_goal_or_status(monkeypatch, window):
    current = state()
    trajectory = ReActContext(current)
    before = copy.deepcopy(trajectory.data)
    context = build_main_agent_context(current)
    context.goal.request += 'huge goal ' * 10000
    monkeypatch.setattr(get_settings(), 'agent_context_window_tokens', window)
    with pytest.raises(ContextBudgetExceeded):
        trajectory.request(context, system='fixed', tools=[], allowed_actions=[])
    assert trajectory.data == before


@pytest.mark.parametrize('namespace', [None, 'search'])
def test_terminal_observation_never_calls_store_or_failure_memory(store, monkeypatch, namespace):
    from app.agent.react_context import observe_terminal
    current = state()
    trajectory = ReActContext(current, namespace=namespace)
    trajectory.proposed(AgentDecision(action='search_and_rank', reason='test'))
    def forbidden(*args, **kwargs):
        pytest.fail('terminal observation attempted persistence')
    monkeypatch.setattr(store, 'persist_payload', forbidden)
    monkeypatch.setattr('app.services.research_memory_retrieval.record_failure', forbidden)
    observe_terminal(current, {'status': 'cancelled', 'error': 'AgentCancelledError'}, namespace=namespace)
    assert not trajectory.data.get('pending')
    assert trajectory.data['memory'][-1]['artifact_refs'] == []


@pytest.mark.parametrize('error_name', ['AgentCancelledError', 'AgentExecutionStale', 'RuntimeConflict', 'ContextBudgetExceeded'])
def test_stop_cleanup_preserves_subagent_exception_and_main_status(store, monkeypatch, error_name):
    from app.agent.execution import AgentCancelledError
    from app.agent.execution_budget import AgentExecutionStale
    from app.database.runtime_repository import RuntimeConflict
    from tests.reference_v1.subagent_loop import SubagentLoop
    errors = {e.__name__: e for e in (AgentCancelledError, AgentExecutionStale, RuntimeConflict, ContextBudgetExceeded)}
    original = errors[error_name]('original stop')
    def stopped(*args, **kwargs):
        raise original
    def broken_archive(*args, **kwargs):
        raise OSError('database unavailable')
    monkeypatch.setattr(store, 'persist_payload', broken_archive)
    current = state()
    current['active_subagent'] = 'search'
    child = ReActContext(current, namespace='search')
    child.proposed(AgentDecision(action='search_and_rank', reason='test'))
    loop = SubagentLoop(None, None)
    monkeypatch.setattr(loop, '_run', stopped)
    with pytest.raises(type(original)) as caught:
        loop.run(current, handlers={})
    assert caught.value is original
    main = ReActContext(current)
    main.proposed(AgentDecision(action='search_and_rank', reason='test'))
    root = MainAgentLoop(None)
    monkeypatch.setattr(root, '_run', stopped)
    expected = 'cancelled' if error_name == 'AgentCancelledError' else 'blocked' if error_name == 'ContextBudgetExceeded' else 'failed'
    assert root.run(current, handlers={}, finish_validator=lambda s: False) == expected
    assert current['errors'][-1]['code'] == error_name


def test_broken_terminal_memory_cleanup_cannot_replace_original_exception(monkeypatch):
    from tests.reference_v1.subagent_loop import SubagentLoop
    from app.agent.execution_budget import AgentExecutionStale
    current = state()
    current['active_subagent'] = 'search'
    original = AgentExecutionStale('lost lease')
    def stopped(*args, **kwargs):
        raise original
    def broken(*args, **kwargs):
        raise ContextBudgetExceeded('broken memory')
    loop = SubagentLoop(None, None)
    monkeypatch.setattr(loop, '_run', stopped)
    monkeypatch.setattr(ReActContext, 'observe', broken)
    with pytest.raises(AgentExecutionStale) as caught:
        loop.run(current, handlers={})
    assert caught.value is original
    assert current['errors'][-1]['code'] == 'terminal_observation_failed'


def test_loop_blocks_before_model_call_for_invalid_window(monkeypatch):
    monkeypatch.setattr(get_settings(), "agent_context_window_tokens", 10)
    current = state()
    llm = Decisions(True)
    assert (
        MainAgentLoop(llm).run(current, handlers={}, finish_validator=lambda s: False) == "blocked"
    )
    assert not llm.requests
    assert current["generation_blocked"]
    assert current["errors"][-1]["code"] == "ContextBudgetExceeded"


def test_unavailable_archive_store_blocks_instead_of_dropping_history(monkeypatch):
    current, trajectory = populated_trajectory()
    original = copy.deepcopy(trajectory.data["messages"])
    monkeypatch.setattr(get_settings(), "agent_context_window_tokens", 24000)
    with pytest.raises(ContextBudgetExceeded, match="archive_store_unavailable"):
        trajectory.request(
            build_main_agent_context(current), system="fixed", tools=[], allowed_actions=[]
        )
    assert trajectory.data["messages"] == original


def test_disallowed_native_call_is_paired_with_rejection_and_never_authorized():
    current = state()
    trajectory = ReActContext(current)
    llm = Decisions(True)
    llm.action = "generate_deliverables"
    with pytest.raises(AgentDecisionError, match="not allowed"):
        MainAgentPolicy(llm, correction_attempts=0).decide(
            build_main_agent_context(current),
            allowed_actions=["search_and_rank"],
            trajectory=trajectory,
        )
    assert "pending" not in trajectory.data
    LLMService._validate_messages(trajectory.data["messages"])
    assert json.loads(trajectory.data["messages"][-2]["content"])["status"] == "rejected"


def test_llm_transport_preserves_native_fields_and_rejects_unpaired_results():
    messages = [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "provider-protocol-state",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_and_rank", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "verified result"},
    ]
    assert LLMService._validate_messages(messages) == messages
    with pytest.raises(ValueError, match="missing"):
        LLMService._validate_messages(messages[:1])
    with pytest.raises(ValueError, match="pending"):
        LLMService._validate_messages([messages[1]])
    with pytest.raises(ValueError, match="followed"):
        LLMService._validate_messages([messages[0], {"role": "user", "content": "skip result"}])


def test_openai_cached_tokens_are_recorded_as_actual_usage():
    service = LLMService()
    usage = service._record_usage(
        NS(prompt_tokens=100, completion_tokens=4, prompt_tokens_details=NS(cached_tokens=80)),
        model="mock",
        operation="test",
        provider="openai",
        started=0,
    )
    assert usage["prompt_cache_hit_tokens"] == 80
    assert service.last_usage == usage


def test_large_reference_lists_are_preserved_behind_one_bounded_archive_index(store):
    current = state()
    trajectory = ReActContext(current)
    trajectory.proposed(AgentDecision(action="search_and_rank"))
    payload = {
        "status": "completed",
        "evidence_refs": [f"artifact://source-{i}" for i in range(2000)],
    }
    trajectory.observe(payload)
    feedback = json.loads(trajectory.data["messages"][-1]["content"])["observation"]
    assert feedback["references_archived"] is True
    assert feedback["evidence_ref_count"] == 2000
    assert len(feedback["artifact_refs"]) == 1
    assert read_archive(store, feedback["artifact_refs"]) == payload
    assert len(encode(feedback)) <= get_settings().agent_context_tool_result_chars


def test_archive_failure_preserves_history_and_stops_compaction(store, monkeypatch):
    current, trajectory = populated_trajectory()
    original = copy.deepcopy(trajectory.data["messages"])
    monkeypatch.setattr(get_settings(), "agent_context_window_tokens", 24000)

    def fail(**kwargs):
        raise OSError("store unavailable")

    monkeypatch.setattr(store, "persist_payload", fail)
    with pytest.raises(ContextBudgetExceeded, match="archive_failed:OSError"):
        trajectory.request(
            build_main_agent_context(current), system="fixed", tools=[], allowed_actions=[]
        )
    assert trajectory.data["messages"] == original


def test_provider_switch_preserves_calls_but_strips_deepseek_only_extension():
    messages = [{"role": "assistant", "content": "answer", "reasoning_content": "protocol-state"}]
    assert LLMService._provider_messages(messages, "deepseek") == messages
    assert LLMService._provider_messages(messages, "openai") == [
        {"role": "assistant", "content": "answer"}
    ]
    assert messages[0]["reasoning_content"] == "protocol-state"


def test_unsupported_native_protocol_stays_json_across_rounds():
    from app.core.exceptions import NativeToolsUnsupportedError

    class Unsupported(Decisions):
        attempts = 0

        def complete_tool_call(self, messages, *, tools, operation):
            self.attempts += 1
            raise NativeToolsUnsupportedError("unsupported tools")

    current = state()
    llm = Unsupported(True)
    policy = MainAgentPolicy(llm)
    trajectory = ReActContext(current)
    context = build_main_agent_context(current)
    policy.decide(context, allowed_actions=["search_and_rank"], trajectory=trajectory)
    trajectory.observe({"status": "completed"})
    policy.decide(context, allowed_actions=["search_and_rank"], trajectory=trajectory)
    assert llm.attempts == 1
    assert llm.requests[1][: len(llm.requests[0])] == llm.requests[0]


def test_irreducible_status_view_budget_blocks_without_dropping_original_request():
    current = state()
    current["user_query"] = "不可删除的硬要求" * 10000
    llm = Decisions(True)
    assert (
        MainAgentLoop(llm).run(current, handlers={}, finish_validator=lambda s: False) == "blocked"
    )
    assert not llm.requests
    assert current["user_query"].endswith("不可删除的硬要求")


def test_react_context_reexports_core_token_estimation():
    from app.core import token_estimation
    from app.tools import cluster_papers

    assert encode is token_estimation.encode
    assert estimate_tokens is token_estimation.estimate_tokens
    assert cluster_papers.estimate_tokens is token_estimation.estimate_tokens
    assert encode({"b": 1, "a": "中文"}) == '{"a":"中文","b":1}'
    messages = [{"role": "user", "content": "中文"}]
    tools = [{"type": "function", "function": {"name": "search"}}]
    expected = len(encode({"messages": messages, "tools": tools}).encode("utf-8")) + 64
    assert estimate_tokens(messages, tools) == expected
