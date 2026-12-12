"""工作流回归的子决策桩；真实子循环、契约和 Controller 仍正常执行。"""
import json


def delegated_response(messages, operation):
    if operation not in {"search_agent_decision", "analysis_agent_decision", "writing_agent_decision", "check_agent_decision"}:
        return None
    task = json.loads(messages[-1]["content"])["state"]["delegation"]
    if task["operation"] not in task["completed_operations"]:
        return {"name": task["operation"], "arguments": task["arguments"], "tool_call_id": "child-action"}
    return {"name": "report_to_main", "arguments": {"status": "completed", "message": "任务已执行"},
            "tool_call_id": "child-report"}


class EntailmentModel:
    def __init__(self, contradicted_text):
        self.contradicted_text = contradicted_text
        self.batches = []

    def complete(self, prompt, **kwargs):
        if kwargs.get("operation") != "verify_claim_entailment":
            raise AssertionError(kwargs.get("operation"))
        start = prompt.index('[{"claim_id":')
        rows, _ = json.JSONDecoder().raw_decode(prompt[start:])
        self.batches.append(rows)
        return json.dumps({"results": [
            {"claim_id": row["claim_id"], "label": "contradicted"
             if self.contradicted_text and self.contradicted_text in row["claim"]
             else "entailed", "confidence": 0.99, "reason": "offline test"}
            for row in rows
        ]})
