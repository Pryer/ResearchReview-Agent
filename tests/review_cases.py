from app.agent.action_handlers import ActionHandlerContext
from app.agent.action_handlers.verification import handle_validate_result
from app.agent.controller import AgentController
from app.agent.nodes import citation_check_node
from app.core.config import get_settings
from app.schemas.agent_task_schema import AgentRole
from tests.agent_decision_fakes import EntailmentModel
from tests.test_main_quality_loop import prepared
from tests.test_writing_story_example import STORY_TEXT, story_state


def check_task(s, handler):
    return AgentController().execute(role=AgentRole.CHECK, operation='validate_result',
        objective='独立检查', state=s, handler=handler)


def review_case(session_id):
    current = prepared()
    current.update(story_state())
    current.update(session_id=session_id, max_papers_explicit=True, delivery_mode="strict",
                   check_protocol_version=1)
    submit_review(current, STORY_TEXT)
    return current


def submit_review(current, text):
    current.update(review=text, pending_result_validation=True)
    citation_check_node(current)


def validate_review(current, model):
    context = ActionHandlerContext(llm=model, settings=get_settings(), should_cancel=None,
                                   progress_callback=None, local_verification=None, local_source=None)
    handle_validate_result(context, current, {})


def verify_candidate(current):
    validate_review(current, EntailmentModel(None))


def reject_overclaim(current):
    validate_review(current, EntailmentModel("所有方法"))


def legacy_candidate():
    from tests.test_global_evidence_gate import prepared_gate_review

    current, _, _, _, text = prepared_gate_review(40, best_effort=False)
    current.pop("delivery_mode")
    current.update(session_id="s", pending_result_validation=False)
    return current, text
