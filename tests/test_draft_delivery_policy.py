"""Behavioral coverage for draft delivery, immutable publication and shared budgets."""
import copy
from types import SimpleNamespace as NS

import pytest

from app.agent.delivery import (
    delivery_output,
    draft_preflight,
    publish_draft,
    published_delivery,
    supplement_draft_plans,
)
from app.agent.execution_budget import (
    AgentBudgetExceeded,
    AgentExecutionCancelled,
    AgentFinalizationRequired,
    budget_scope,
    budgeted_create,
    research_stage,
)
from app.agent.runtime_config import initialize_delivery
from app.core.config import get_settings
from tests.test_context_writer_repair import plan
from tests.test_context_writer_repair import state as writer_state


def draft_state():
    s=writer_state()
    s.update(delivery_mode="draft_first", intent="generate_review", topic="RAG", required_reference_count=5,
        writing_version=1, writing_plans=[plan().model_dump(mode="json")],
        review="## 研究背景\n\n"+"相关研究通过外部知识检索为开放域问答提供可更新的文本材料，并将检索结果用于生成过程[p1]。"*4)
    card=s['paper_cards'][0]
    card.update(relation_type='direct',eligible_deliverables=['research_background'],year=2021,
        authors=['Author'],source='arxiv',url='https://example.org/paper',venue='arXiv',
        arxiv_id='2005.11401',publication_status='preprint')
    s['paper_details']=[{k:card[k] for k in ('paper_id','title','year','authors','source','url','venue','arxiv_id','publication_status')}]
    from app.agent.nodes.verification import citation_check_node
    citation_check_node(s)
    assert s['citation_validation']['valid']
    return s


def test_shortfall_draft_publishes_without_changing_final_goal():
    s=draft_state()
    assert draft_preflight(s)['ready']
    record=publish_draft(s)
    out=delivery_output(s,{'status':'blocked'})
    assert record['grade']=='draft' and out['status']=='partial'
    assert out['delivery_status']=='draft' and not out['requirements_satisfied']
    assert s['required_reference_count']==5 and '[1]' in out['body']
    assert '最终目标5篇' in out['body'] and out['references']


@pytest.mark.parametrize('terminal',['blocked','failed','cancelled'])
def test_published_version_survives_failed_later_candidate(terminal):
    s=draft_state()
    record=publish_draft(s)
    s.update(review='坏的新稿',writing_version=2,result_status=terminal)
    out=delivery_output(s,{'status':terminal})
    assert out['body']==record['body'] and out['published_draft_version']==1
    assert out['execution_status']=={'blocked':'stopped','failed':'failed','cancelled':'cancelled'}[terminal]


def test_unpublished_candidate_stays_private_after_hard_stop():
    s=draft_state()
    s['result_status']='blocked'
    from app.agent.graph import _build_output
    out=_build_output(s)
    assert not out['body'] and out['delivery_status']=='none'


def test_publication_freezes_review_materials_before_private_rewrite():
    import copy
    s=draft_state()
    s['claim_verification']={'claims':[{'sentence':'published sentence', 'support_status':'unsupported'}]}
    frozen=copy.deepcopy({k:s[k] for k in ('paper_cards','claim_verification','citation_validation')})
    record=publish_draft(s)
    s['claim_verification']['claims'][0]['sentence']='PRIVATE replacement'
    s['paper_cards'][0]['title']='PRIVATE metadata'
    s['citation_validation']['valid']=False
    out=delivery_output(s, {'status':'blocked', **{k:s[k] for k in frozen}})
    for key, value in frozen.items():
        assert record[key]==value and out[key]==value
    out['paper_cards'][0]['title']='UI mutation'
    assert s['published_versions'][0]['paper_cards']==frozen['paper_cards']


def test_historical_publication_never_borrows_current_review_materials():
    s=draft_state()
    publish_draft(s)
    for key in ('claim_verification','paper_cards','citation_validation'):
        s['published_versions'][0].pop(key)
    s['claim_verification']={'claims':[{'sentence':'PRIVATE replacement'}]}
    out=delivery_output(s, {'status':'blocked','claim_verification':s['claim_verification']})
    assert out['body'] and out['claim_verification']=={} and out['paper_cards']==[]


def test_strict_policy_does_not_publish_shortfall():
    s=draft_state()
    s['delivery_mode']='strict'
    with pytest.raises(ValueError,match='not authorized'):
        publish_draft(s)
    assert not s.get('published_versions')


@pytest.mark.parametrize('mutation',['source','citation','placeholder','stale_report','contradiction'])
def test_bad_source_or_known_error_blocks_draft(mutation):
    s=draft_state()
    if mutation=='source':
        s['paper_cards'][0]['evidence_spans'][0]['source_text_hash']='wrong'
    elif mutation=='citation':
        s['citation_validation']={'valid':False}
    elif mutation=='placeholder':
        s['review']='## 正文生成已阻止\n'+'材料不足'*30
    elif mutation=='stale_report':
        s['check_report']={'input_fingerprint':'old','issues':[]}
    else:
        from app.agent.checking import check_input_fingerprint
        s['check_report']={'input_fingerprint':check_input_fingerprint(s),'issues':[{'blocks_draft':True}]}
    assert not draft_preflight(s)['ready']
    with pytest.raises(ValueError):
        publish_draft(s)


def test_incomplete_semantic_check_can_publish_as_draft_only():
    s=draft_state()
    from app.agent.checking import build_check_report, check_input_fingerprint
    s['quality_gate']={'passed':False,'blocking_issues':[{'code':'claim_verification_incomplete','message':'服务超时'}]}
    build_check_report(s,check_input_fingerprint(s),failure='timeout')
    assert not any(i['blocks_draft'] for i in s['check_report']['issues'])
    out=publish_draft(s)
    assert out['grade']=='draft' and out['verification_status']=='partial'


def test_source_bound_plan_does_not_masquerade_as_verified():
    s=draft_state()
    s['claim_plans']=[]
    supplement_draft_plans(s)
    claim=s['claim_plans'][0]['claims'][0]
    assert claim['authorization_kind']=='draft_only' and claim['verification_status']=='unverified'
    from app.services.writer_support import authorized_writer_claims
    assert authorized_writer_claims(s,'p1')[0]['authorization_kind']=='draft_only'


def test_publication_is_idempotent_and_scoped_to_research():
    s=draft_state()
    a=publish_draft(s)
    b=publish_draft(s)
    assert a==b and len(s['published_versions'])==1
    s['user_query']='another research request'
    assert published_delivery(s) is None


def test_cancel_cannot_publish_new_version():
    s=draft_state()
    with pytest.raises(AgentExecutionCancelled):
        with budget_scope(s,lambda:True):
            publish_draft(s)
    assert not s.get('published_versions')


def test_effective_settings_are_restored_without_resetting_usage(monkeypatch):
    s=draft_state()
    monkeypatch.setattr(get_settings(),'agent_main_max_rounds',30)
    with budget_scope(s):
        assert get_settings().agent_main_max_rounds==30
        s['agent_execution_budget']['llm_requests']=12
    monkeypatch.setattr(get_settings(),'agent_main_max_rounds',80)
    with budget_scope(s):
        assert get_settings().agent_main_max_rounds==30
        assert s['agent_execution_budget']['llm_requests']==12
    assert not any('api_key' in k or k.endswith('_url') for k in s['effective_config']['values'])


def test_old_task_defaults_strict_and_explicit_request_wins():
    old={'agent_execution_budget':{'llm_requests':2}}
    initialize_delivery(old,new_task=False)
    assert old['delivery_mode']=='strict'
    new={}
    initialize_delivery(new,'只交完整验收稿，不接受草稿',new_task=True)
    assert new['delivery_mode']=='strict'


def test_soft_reserve_returns_budget_to_main_and_writer(monkeypatch):
    s=draft_state()
    monkeypatch.setattr(get_settings(),'agent_model_request_limit',10)
    monkeypatch.setattr(get_settings(),'agent_finalization_reserve_requests',3)
    calls=[]
    client=NS(chat=NS(completions=NS(create=lambda **kw:(calls.append(kw) or NS(usage=NS(total_tokens=10,prompt_tokens=5,completion_tokens=5))))))
    with budget_scope(s):
        s['agent_execution_budget']['llm_requests']=6
        with research_stage(s,'search_and_rank'):
            with pytest.raises(AgentFinalizationRequired):
                budgeted_create(client,messages=[],max_tokens=10)
        assert s['finalization_phase']=='finalizing' and not calls
        with research_stage(s,'generate_deliverables'):
            budgeted_create(client,messages=[],max_tokens=10)
        assert len(calls)==1 and s['agent_execution_budget']['llm_requests']==7


def test_hard_request_limit_never_gives_final_model_call(monkeypatch):
    s=draft_state()
    monkeypatch.setattr(get_settings(),'agent_model_request_limit',2)
    client=NS(chat=NS(completions=NS(create=lambda **kw:pytest.fail('must not call provider'))))
    with budget_scope(s):
        s['agent_execution_budget']['llm_requests']=2
        with research_stage(s,'generate_deliverables'):
            with pytest.raises(AgentBudgetExceeded):
                budgeted_create(client,messages=[])


def test_runtime_idle_revision_preserves_usage_and_uses_cas(db):
    from app.services.durable_runtime import ResearchRuntimeRepository, RuntimeConflict
    s=draft_state()
    with budget_scope(s):
        pass
    ledger=s['agent_execution_budget']
    ledger['llm_requests']=9
    repo=ResearchRuntimeRepository(db,'s')
    repo.acquire(s,ledger)
    repo.snapshot(s,ledger=ledger)
    repo.release(ledger)
    revision=s['effective_config']['revision']
    result=repo.revise_configuration(expected_revision=revision,values={'agent_model_request_limit':2048})
    assert result['revision']==revision+1
    restored=repo.restore()
    assert restored['agent_execution_budget']['llm_requests']==9
    assert restored['agent_execution_budget']['model_request_limit']==2048
    with pytest.raises(RuntimeConflict):
        repo.revise_configuration(expected_revision=revision,values={'agent_model_request_limit':3000})
    with pytest.raises(ValueError):
        repo.revise_configuration(expected_revision=revision+1,values={'agent_model_request_limit':2})


def test_runtime_rejects_revision_while_owned(db):
    from app.services.durable_runtime import ResearchRuntimeRepository, RuntimeConflict
    s=draft_state()
    with budget_scope(s):
        pass
    repo=ResearchRuntimeRepository(db,'s')
    repo.acquire(s,s['agent_execution_budget'])
    repo.snapshot(s,ledger=s['agent_execution_budget'])
    try:
        with pytest.raises(RuntimeConflict):
            repo.revise_configuration(expected_revision=1,values={'agent_main_max_rounds':100})
    finally:
        repo.release(s['agent_execution_budget'])


def test_published_versions_round_trip_as_service_artifacts(db):
    from app.services.research_artifact_service import ResearchArtifactService
    s=draft_state()
    publish_draft(s)
    service=ResearchArtifactService(db)
    stored=service.externalize_state('s',s)
    restored=service.hydrate_state('s',stored)
    assert published_delivery(restored)['body']==published_delivery(s)['body']
    with pytest.raises(PermissionError):
        service.hydrate_state('s',stored,role='search')


def test_actual_retrieval_tokens_reduce_status_balance():
    from app.agent.context_builder import build_main_agent_context
    s=draft_state()
    s['agent_execution_budget']={'token_limit':1000,'llm_tokens':100,'retrieval_model_tokens':200,'tokens_reserved':50}
    assert build_main_agent_context(s).state.budget_remaining['tokens']==650


def test_committed_subagent_result_needs_no_second_model_report(monkeypatch):
    from app.agent.controller import AgentController
    from app.schemas.agent_decision_schema import AgentDecision
    from tests.reference_v1.subagent_loop import SubagentLoop
    from tests.test_subagent_react import ScriptedLLM, state
    s=state()
    s['delivery_mode']='strict'
    monkeypatch.setattr(get_settings(),'agent_deterministic_subagent_execute',False)
    llm=ScriptedLLM({'search_agent_decision':['search_and_rank']})
    calls=[]
    def search(working,args):
        calls.append('search')
        working['candidate_papers']=[{'paper_id':'p1','title':'source'}]
    result=SubagentLoop(llm,AgentController()).run(s,decision=AgentDecision(action='search_and_rank'),
        handlers={'search_and_rank':search})
    assert calls==['search'] and len(llm.calls)==1
    assert result.operation=='search_and_rank' and result.changed_state_fields


def test_task_scope_propagates_policy_to_nested_graph_state():
    outer={'delivery_mode':'draft_first'}
    inner={}
    with budget_scope(outer):
        with budget_scope(inner):
            assert inner['delivery_mode']=='draft_first'
            assert inner['effective_config']==outer['effective_config']
            assert inner['agent_execution_budget'] is outer['agent_execution_budget']


def test_download_marks_exact_unverified_claims():
    s=draft_state()
    s['claim_verification']={'claims':[{'sentence':'某个实验比较仍缺直接证据。','support_status':'unsupported'}]}
    record=publish_draft(s)
    assert '待完善内容' in record['body'] and '某个实验比较仍缺直接证据' in record['body']


def test_first_usable_draft_is_published_before_more_research():
    from tests.reference_v1.main_loop import MainAgentLoop
    from tests.test_subagent_react import ScriptedLLM
    s=draft_state()
    s['pending_result_validation']=True
    llm=ScriptedLLM({'main_agent_decision':['request_finish']})
    status=MainAgentLoop(llm).run(s,handlers={'validate_result':lambda *a:pytest.fail('should first publish')},
        finish_validator=lambda current:bool(published_delivery(current)))
    assert status=='completed' and s['main_agent_decisions'][0]['action']=='publish_draft'
    assert published_delivery(s)['grade']=='draft' and len(llm.calls)==1


def test_exact_main_arguments_are_dispatched_without_model_replanning():
    from app.agent.controller import AgentController
    from app.schemas.agent_decision_schema import AgentDecision
    from tests.reference_v1.subagent_loop import SubagentLoop
    from tests.test_subagent_react import ScriptedLLM, state
    s=state()
    s.update(delivery_mode='draft_first',paper_cards=[{'paper_id':'p1'}],
        evidence_gap_report={'needs_recovery':True},recovery_decision={'action':'TARGETED_SEARCH','kind':'quality','queries':['original']})
    llm=ScriptedLLM({})
    # Ordinary Search suffices to prove exact dispatch; no source/model access occurs in the handler.
    result=SubagentLoop(llm,AgentController()).run(s,decision=AgentDecision(action='search_and_rank'),
        handlers={'search_and_rank':lambda working,args:working.update(candidate_papers=[{'paper_id':'p2'}])})
    assert result.changed_state_fields and not llm.calls


def test_live_delivery_poll_does_not_hydrate_or_hash_pdf(db):
    from app.services.durable_runtime import ResearchRuntimeRepository
    from app.services.research_artifact_service import ResearchArtifactService
    s=draft_state()
    publish_draft(s)
    with budget_scope(s):
        pass
    repo=ResearchRuntimeRepository(db,'s')
    repo.acquire(s,s['agent_execution_budget'])
    repo.snapshot(s,ledger=s['agent_execution_budget'])
    repo.release(s['agent_execution_budget'])
    service=ResearchArtifactService(db)
    original=service.hydrate_state
    def minimal(session_id,state,**kw):
        assert set(state.get('artifact_manifest',{}))=={'published_versions'}
        assert 'controlled_pdf_files' not in state
        return original(session_id,state,**kw)
    service.hydrate_state=minimal
    assert service.read_published_delivery('s')['body']==published_delivery(s)['body']


def test_later_contradiction_withdraws_only_the_same_published_version():
    from app.agent.checking import check_input_fingerprint
    from app.agent.delivery import review_published_delivery
    s=draft_state()
    record=publish_draft(s)
    s['check_report']={'report_id':'r','input_fingerprint':check_input_fingerprint(s),
        'issues':[{'blocks_draft':True,'code':'claim_contradicted_by_evidence'}]}
    review_published_delivery(s)
    assert published_delivery(s) is None
    assert s['published_versions'][0]['body']==record['body']


def test_check_withdraws_published_revision_before_rolling_back(db):
    from app.agent.checking import build_check_report, check_input_fingerprint, check_is_current
    from app.agent.controller import AgentController
    from app.agent.graph import _snapshot_generation_products
    from app.agent.nodes.verification import citation_check_node
    from app.schemas.agent_task_schema import AgentRole
    from app.services.durable_execution_service import durable_scope
    from app.services.research_artifact_service import ResearchArtifactService

    state = draft_state()
    state.update(required_reference_count=1, quality_gate={"passed": True},
                 claim_verification={"factual_claims": 1, "verification_coverage": 1.0})
    build_check_report(state, check_input_fingerprint(state))
    controller = AgentController()

    def check_revision(working):
        fingerprint = check_input_fingerprint(working)
        working["quality_gate"] = {"passed": True}
        working["claim_verification"] = {
            "factual_claims": 1, "unsupported": 1, "verification_coverage": 1.0,
            "claims": [{"support_status": "unsupported", "issues": ["contradicted"]}],
        }
        build_check_report(working, fingerprint)

    with budget_scope(state), durable_scope(db, state["session_id"], state, state["agent_execution_budget"]):
        original = controller.publish_draft(state)
        assert original["grade"] == "final"
        original_ref = state["published_artifact_ref"]
        state["pending_generation_previous"] = {
            "products": copy.deepcopy(_snapshot_generation_products(state)),
            "operation": "rewrite_sections",
        }
        state.update(pending_result_validation=True, writing_version=2)
        state["review"] = state.pop("citation_source_text") + "\n\n修订后的对比结论。"
        state.pop("citation_rendered_text")
        state.pop("check_report")
        citation_check_node(state)
        revision = controller.publish_draft(state)
        assert revision["version"] == 2 and revision["grade"] == "draft"

        result = controller.execute(role=AgentRole.CHECK, operation="validate_result",
                                    objective="核验修订稿", state=state, handler=check_revision)

    assert state["writing_version"] == 1 and check_is_current(state)
    assert not state["pending_result_validation"]
    assert set(state["publication_reviews"]) == {"2"}
    withdrawal = state["publication_reviews"]["2"]
    assert withdrawal["withdrawn"]
    assert withdrawal["report_id"] == result.state_patch["check_report"]["report_id"]

    output = ResearchArtifactService(db).read_published_delivery(state["session_id"])
    assert output["body"] == original["body"]
    assert output["published_draft_version"] == original["version"]
    assert output["published_artifact_ref"] == original_ref


def test_bad_new_candidate_check_keeps_earlier_valid_publication():
    from app.agent.checking import check_input_fingerprint
    from app.agent.delivery import review_published_delivery
    s=draft_state()
    record=publish_draft(s)
    s.update(review='different bad candidate',writing_version=2)
    s['check_report']={'report_id':'r','input_fingerprint':check_input_fingerprint(s),
        'issues':[{'blocks_draft':True,'code':'claim_contradicted_by_evidence'}]}
    review_published_delivery(s)
    assert published_delivery(s)['body']==record['body']


@pytest.mark.parametrize('year',[None,2019,2024])
def test_draft_does_not_relax_explicit_years(year):
    s=draft_state()
    s.update(start_year=2020,end_year=2023,year_range_explicit=True)
    s['paper_details'][0]['year']=year
    assert not draft_preflight(s)['ready']


def test_published_body_uses_its_own_citation_mapping():
    s=draft_state()
    record=publish_draft(s)
    s['citation_map']={'new_bad_paper':1}
    out=delivery_output(s,{'status':'failed','citation_map':s['citation_map']})
    assert out['citation_map']==record['citation_map']
    assert out['status']=='partial' and out['execution_status']=='failed'


def test_main_can_finish_with_retained_good_version_after_new_candidate_fails(legacy_pipeline, monkeypatch):
    from app.agent import graph
    from tests.test_subagent_react import ScriptedLLM
    s=draft_state()
    record=publish_draft(s)
    s.update(review='bad new candidate',pending_result_validation=True,writing_version=2)
    monkeypatch.setattr(graph,'_get_llm',lambda:ScriptedLLM({'main_agent_decision':['request_finish']}))
    out=graph._run_autonomous_pipeline(s)
    assert out['status']=='partial' and out['body']==record['body']
    assert out['execution_status']=='completed'


def test_preflight_model_service_uses_task_snapshot_not_new_process_defaults(monkeypatch):
    from app.services.llm_service import LLMService
    s={'delivery_mode':'strict'}
    monkeypatch.setattr(get_settings(),'llm_request_timeout',31)
    with budget_scope(s):
        pass
    monkeypatch.setattr(get_settings(),'llm_request_timeout',91)
    original=LLMService()
    original._client=object()
    with budget_scope(s):
        bound=original.with_task_settings()
        assert bound.request_timeout==31 and original.request_timeout==91
        assert bound._client is original._client


def test_soft_stop_commits_only_completed_authorized_stage_results(db,monkeypatch):
    from app.agent.controller import AgentController
    from app.schemas.agent_task_schema import AgentRole
    from app.services.durable_execution_service import durable_scope
    s=draft_state()
    monkeypatch.setattr(get_settings(),'agent_model_request_limit',10)
    monkeypatch.setattr(get_settings(),'agent_finalization_reserve_requests',3)
    client=NS(chat=NS(completions=NS(create=lambda **kw:pytest.fail('reserve must prevent this call'))))
    def handler(working):
        working['candidate_papers']=[{'paper_id':'new','title':'completed discovery'}]
        budgeted_create(client,messages=[],max_tokens=10)
    with budget_scope(s):
        s['agent_execution_budget']['llm_requests']=6
        with durable_scope(db,'s',s,s['agent_execution_budget']) as runtime:
            result=AgentController().execute(role=AgentRole.SEARCH,operation='search_and_rank',objective='search',state=s,handler=handler)
            assert result.outcome.value=='degraded' and any(i.code=='budget_low' for i in result.issues)
            assert s['candidate_papers'][0]['paper_id']=='new'
            assert runtime.restore()['candidate_papers']==s['candidate_papers']
            assert s['agent_execution_budget']['llm_requests']==6


def test_retrieval_subquota_preserves_total_budget_for_writer(monkeypatch):
    from app.agent.execution_budget import record_retrieval_request
    s=draft_state()
    monkeypatch.setattr(get_settings(),'retrieval_model_request_limit',1)
    monkeypatch.setattr(get_settings(),'agent_model_request_limit',10)
    calls=[]
    client=NS(chat=NS(completions=NS(create=lambda **kw:(calls.append(kw) or NS(usage=NS(total_tokens=2,prompt_tokens=1,completion_tokens=1))))))
    with budget_scope(s):
        record_retrieval_request('embedding')
        with pytest.raises(AgentFinalizationRequired):
            record_retrieval_request('rerank')
        with research_stage(s,'generate_deliverables'):
            budgeted_create(client,messages=[],max_tokens=10)
        assert len(calls)==1 and s['agent_execution_budget']['retrieval_model_requests']==1


@pytest.mark.parametrize('leak_snippet', [
    '临时缓存位于 /tmp/run_123/output.pdf 中。',
    '缓存目录位于 /var/folders/ab/cdef1234/T/tmp999.pdf。',
    '本地目录 /Users/researcher/work/draft.md 不可公开。',
    '服务器路径 /home/runner/workspace/paper.txt 不可公开。',
    '服务器路径位于/home/研究员/workspace/paper.txt。',
    '服务器目录位于 /home/runner/workspace/private。',
    '请查看 file:///tmp/paper.pdf 获取原始文件。',
    '服务绑定在 http://0.0.0.0:8000/api 上。',
    '本地回环地址 http://[::1]:8501/chat 尚未关闭。',
    'Windows 路径 D:/workspace/output/report.md 泄漏。',
    'Traceback (most recent call last):\n  File "/app/agent/delivery.py", line 58, in draft_preflight',
    '[openalex_W123](https://example.org/paper)',
])
def test_preflight_blocks_paths_loopbacks_traces_and_disguised_links(leak_snippet):
    s = draft_state()
    original = s['review'] + f'\n\n{leak_snippet}'
    s['review'] = original
    s['citation_rendered_text'] = original
    result = draft_preflight(s)
    assert not result['ready']
    assert 'internal_or_placeholder_content' in result['errors']
    assert s['review'] == original
    with pytest.raises(ValueError, match='internal_or_placeholder_content'):
        publish_draft(s)


@pytest.mark.parametrize('raw_id', [
    '[openalex_W123]', '[s2_abc123]', '[arxiv_2401.00001]',
    '[crossref_10.1000/xyz]', '[paper_id:e001]', '[p1:e001]', '[p1]', '〔s2_abc123〕',
])
def test_preflight_blocks_unrendered_internal_ids_in_rendered_prose(raw_id):
    s = draft_state()
    assert s['citation_source_text'] != s['review']
    original = s['review'] + f'\n\n补充分析见 {raw_id}。'
    s['review'] = original
    s['citation_rendered_text'] = original
    result = draft_preflight(s)
    assert not result['ready']
    assert 'internal_or_placeholder_content' in result['errors']
    assert s['review'] == original
    with pytest.raises(ValueError, match='internal_or_placeholder_content'):
        publish_draft(s)


@pytest.mark.parametrize('academic_prose', [
    '多项研究 [1] 与后续对比 [2, 3] 验证了归一化区间 [0, 1] 与切片 arr[::1] 的稳定性。',
    '代表性综述 [Smith et al., 2024] 与超链接 [arXiv:2401.12345](https://arxiv.org/abs/2401.12345) 给出了基准。',
    '原文见 https://doi.org/10.1000/xyz 与 https://arxiv.org/abs/2401.12345。',
    '公开路由示例 /users/guide 与 /home/overview 以及镜像 https://example.org/tmp/archive 均可访问。',
    '公开路由 /home/overview/details 关联文献 [PMID:12345678] 和预印本 [arXiv:2401.12345]。',
    '测试子网 10.0.0.0/8 与标识符 mylocalhost_proxy 不属于回环泄漏。',
])
def test_preflight_allows_legitimate_academic_prose_and_recurring_edge_cases(academic_prose):
    s = draft_state()
    rendered = s['review'] + f'\n\n{academic_prose}'
    s['review'] = rendered
    s['citation_rendered_text'] = rendered
    result = draft_preflight(s)
    assert result['ready'], result
    assert result['errors'] == []


@pytest.mark.parametrize('source_mode', ['unset', 'equals_review'])
def test_unrendered_source_drafts_with_internal_ids_stay_private(source_mode):
    s = draft_state()
    raw_id = 'openalex_W123'
    s['paper_cards'][0]['paper_id'] = raw_id
    s['paper_cards'][0]['evidence_spans'][0]['evidence_id'] = f'{raw_id}:e001'
    s['paper_details'][0]['paper_id'] = raw_id
    unrendered = (
        '## 研究背景\n\n'
        + f'相关研究通过外部知识检索为开放域问答提供可更新的文本材料，并将检索结果用于生成过程[{raw_id}]。' * 4
    )
    s['review'] = unrendered
    s['citation_validation'] = {'valid': True, 'cited_ids': [raw_id]}
    if source_mode == 'unset':
        s.pop('citation_source_text', None)
        s.pop('citation_rendered_text', None)
    else:
        s['citation_source_text'] = unrendered
        s['citation_rendered_text'] = unrendered
    before = copy.deepcopy(s)
    result = draft_preflight(s)
    assert not result['ready']
    assert 'internal_or_placeholder_content' in result['errors']
    assert s == before
    with pytest.raises(ValueError, match='internal_or_placeholder_content'):
        publish_draft(s)
    assert s == before


def test_registered_arxiv_id_requires_its_public_link_in_prose():
    s = draft_state()
    s['citation_map']['arxiv:2401.12345'] = 2
    text = s['review'] + '\n\n[arXiv:2401.12345]'
    for url, expected in [('https://arxiv.org/abs/2401.12345', True), ('https://example.org/abs/2401.12345', False)]:
        s['review'] = s['citation_rendered_text'] = f'{text}({url})'
        assert draft_preflight(s)['ready'] is expected


@pytest.mark.parametrize('surface', ['pending_claim', 'reference', 'reference_not_appended'])
def test_draft_publication_checks_appended_text_and_structured_references(surface):
    from app.agent.controller import AgentController

    s = draft_state()
    previous = AgentController().publish_draft(s)
    if surface == 'pending_claim':
        s['claim_verification'] = {'claims': [
            {'support_status': 'unsupported', 'sentence': '待核验材料位于 /tmp/agent/run.json。'},
        ]}
    else:
        s['references'] = ['Local source file:///tmp/review/source.pdf']
        if surface == 'reference_not_appended':
            s['review'] += '\n\n## 参考文献\n\n已列出参考文献。'
            s['citation_rendered_text'] = s['review']
    before = copy.deepcopy(s)

    assert 'internal_or_placeholder_content' in draft_preflight(s)['errors']
    with pytest.raises(ValueError, match='internal_or_placeholder_content'):
        AgentController().publish_draft(s)
    assert s == before
    assert delivery_output(s, {})['body'] == previous['body']


def test_unpublished_draft_with_internal_text_cannot_fall_back_to_public_body():
    from app.agent.graph import _build_output

    s = draft_state()
    s['review'] += '\n\n内部缓存位于 /tmp/review/run.json。'
    s['citation_rendered_text'] = s['review']
    s.update(quality_gate={'passed': True}, result_status='completed', answer=s['review'])

    output = _build_output(s)
    assert output['status'] == 'blocked'
    assert output['body'] == ''
    assert '草稿含有内部内容' in output['answer']
    assert '/tmp/review' not in output['answer']
    assert output['references'] == []


def test_reading_publication_falls_back_from_unsafe_legacy_record():
    s = draft_state()
    first = publish_draft(s)
    s['published_versions'].append({**first, 'version': 2, 'references': ['file:///tmp/old/paper.pdf']})

    out = delivery_output(s, {})
    assert out['published_draft_version'] == 1
    assert out['references'] == first['references']
