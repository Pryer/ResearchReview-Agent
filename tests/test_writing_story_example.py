"""可执行的写作流程图：一张图，一条用例，一步一步断言。

例子（对应文档里的 T0→U15）：
    请求：写「相关工作」，3 个三级小节，引用 p1/p2/p3。
    第 1 轮：整篇生成（1 个可见主标题 + 3 个小节）→ 4 节全部进零件库
             → 草稿先行发布 v1 → 独立校对判「所有方法均优于基线」与 p3 矛盾
             → 撤回 v1。
    第 2 轮：只重写 method_comparison（第 1 次漏引用 → 第 2 次通过），
             其余 3 节从零件库原样复用（0 次模型调用）→ 拼装 → 校对通过
             → 不回滚 → 发布 final v2。

只替换外部不确定性：写作模型的输出（它本来就是模型）和语义核验结论
（原本由核验模型给出）。Controller 的 patch+CAS 提交、settle 结算、发布
预检、零件库指纹复用、报告生成全部是生产代码。
"""
from __future__ import annotations

from app.schemas.deliverable_schema import WritingPlan

# 第 1 轮的“模型输出”：4 个计划章节；矛盾句在第 3 节。
# 引用按生产分配结果逐节给：主标题→p1、路线→p2、比较→p3、不足→无。
STORY_TEXT = """## 一、相关工作

检索增强生成（RAG）把外部文档作为可更新的知识来源，用于开放域问答中的事实性问题[p1]。相关工作报告了检索器与生成器的协同训练，并在开放域问答基准上报告了对照结果[p1]。

### 直接相关研究路线

稠密检索替代稀疏检索，使检索结果与生成模型的语言空间对齐[p2]。这条路线在开放域问答上报告了召回率的提升[p2]。

### 代表性方法与用户研究的比较

检索器训练与生成器联合优化是当前的主要路线，其对照结果集中在答案准确率与检索召回[p3]。所有方法均优于基线[p3]。

### 已有不足与本文定位

已有工作对跨领域迁移与长文档场景的覆盖仍然有限。本文关注面向事实性的检索增强生成，并以现有证据为边界说明定位。
"""

# 第 2 轮只重写第 3 节：第 1 次故意漏掉必须引用的 p3，第 2 次收窄断言并补回引用。
GAP_SECTION_BAD = "### 代表性方法与用户研究的比较\n\n检索器训练与生成器联合优化是当前的主要路线，其对照结果集中在答案准确率与检索召回。"
GAP_SECTION_GOOD = (
    "### 代表性方法与用户研究的比较\n\n"
    "检索器训练与生成器联合优化是当前的主要路线，其对照结果集中在开放域问答基准的检索召回[p3]。"
    "这些结果尚未覆盖跨领域迁移与长文档场景[p3]。"
)

TARGET = "method_comparison"


def story_plan() -> WritingPlan:
    """生产格式的计划：第 1 节是可见主标题，后面是三级小节。"""
    return WritingPlan(
        deliverable_type="related_work",
        purpose="说明相关工作",
        organizing_strategy="paper_problem_method_alignment",
        sections=[
            {"id": "related_work_body", "title": "相关工作", "purpose": "总述",
             "heading_level": 2, "supporting_paper_ids": ["p1"], "target_word_count": 120},
            {"id": "direct_research_routes", "title": "直接相关研究路线", "purpose": "路线",
             "heading_level": 3, "supporting_paper_ids": ["p2"], "target_word_count": 120},
            {"id": TARGET, "title": "代表性方法与用户研究的比较", "purpose": "比较",
             "heading_level": 3, "supporting_paper_ids": ["p3"], "target_word_count": 120},
            {"id": "gap_and_positioning", "title": "已有不足与本文定位", "purpose": "定位",
             "heading_level": 3, "supporting_paper_ids": [], "target_word_count": 120},
        ],
        citation_policy={"minimum_unique_references": 3},
    )


def story_state() -> dict:
    """已有合法草稿、draft_first、3 篇可用证据的工作状态。"""
    import copy
    import json

    from tests.test_draft_delivery_policy import draft_state

    s = draft_state()
    card = s["paper_cards"][0]
    detail = s["paper_details"][0]
    for paper_id, title in (("p2", "DPR"), ("p3", "Atlas")):
        clone = json.loads(json.dumps(card, ensure_ascii=False)
                           .replace("p1:e001", f"{paper_id}:e001")
                           .replace("p1:e1", f"{paper_id}:e1"))
        clone.update(paper_id=paper_id, title=title)
        s["paper_cards"].append(clone)
        extra = copy.deepcopy(detail)
        extra.update(paper_id=paper_id, title=title)
        s["paper_details"].append(extra)
    for plan in s.get("claim_plans") or []:
        base = list(plan.get("claims") or [])
        for paper_id in ("p2", "p3"):
            for claim in base:
                clone = json.loads(json.dumps(claim, ensure_ascii=False)
                                   .replace("p1:e001", f"{paper_id}:e001")
                                   .replace("p1:e1", f"{paper_id}:e1"))
                clone["claim_id"] = f"{claim['claim_id']}_{paper_id}"
                plan["claims"].append(clone)
    s.update(
        core_deliverables=["related_work"],
        required_reference_count=3,
        user_paper_profile={"research_problem": "RAG 的事实性",
                            "proposed_method": "检索增强生成"},
        allow_unvalidated_taxonomy=True,
        writing_plans=[story_plan().model_dump(mode="json")],
    )
    return s


class WholeDraftWriter:
    """第 1 轮整篇写手：只回答同一次调用，且必须返回全部计划章节。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, prompt, **kwargs):
        self.calls.append(kwargs.get("operation") or "")
        return STORY_TEXT


class SectionWriter:
    """第 2 轮逐节写手：只允许被点名章节调用；第一次漏引用、第二次通过。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, prompt, **kwargs):
        operation = kwargs.get("operation") or ""
        self.calls.append(operation)
        assert f":{TARGET}:attempt_" in operation, "未点名章节不应调用模型"
        return GAP_SECTION_BAD if operation.endswith("attempt_1") else GAP_SECTION_GOOD


def test_writing_story_from_generation_to_final_delivery(monkeypatch):
    from app.agent import graph, writing_plan
    from app.agent.checking import check_input_fingerprint, check_is_current
    from app.agent.controller import AgentController
    from app.agent.delivery import publish_draft, published_delivery
    from app.agent.graph import _draft_fingerprint
    from app.schemas.agent_task_schema import AgentRole

    # 计划生成器改成固定 4 节，避免写作计划随模型变化；其余全部走生产路径。
    monkeypatch.setattr(writing_plan, "build_writing_plan", lambda *a, **k: story_plan())
    controller = AgentController()

    def write(state, operation, llm, arguments=None):
        """一次写作委派：Controller 建任务 → Writing 在副本上干活 → 提交。"""
        handlers, _finish = graph.build_research_actions(state, llm=llm)
        return controller.execute(
            role=AgentRole.WRITING, operation=operation, objective="按计划写作",
            state=state, handler=lambda working: handlers[operation](working, arguments or {}),
        )

    def check(state, verifier):
        """一次独立校对：语义核验结论由替身给出，报告与结算走生产代码。"""
        handlers, _finish = graph.build_research_actions(state, llm=None)
        monkeypatch.setattr(graph, "_verify_generated_draft", verifier)
        return controller.execute(
            role=AgentRole.CHECK, operation="validate_result", objective="独立核验",
            state=state, handler=lambda working: handlers["validate_result"](working, {}),
        )

    # ==================================================================
    # 第 1 轮：生成 → 入库 → 发布草稿 v1 → 校对抗 → 撤回
    # ==================================================================
    s = story_state()
    old_review = s["review"]
    assert not s.get("pending_result_validation") and not s.get("published_versions")
    assert not s.get("section_checkpoints")

    # T1-T3 · 拍复印件 + 三道闸门放行 + 建任务。
    writer = WholeDraftWriter()
    result = write(s, "generate_deliverables", writer)

    # T4/T5 · 写手在副本上写完并交回 completed 结果。
    assert result.status.value == "completed"
    assert result.outcome.value == "succeeded"
    assert writer.calls == ["write_deliverable:related_work"], "整篇模式只应有一次有效调用"

    # T1 · 复印件保存的是动手前的正文；它是后面回滚的唯一依据。
    assert s["pending_generation_previous"]["products"]["review"] == old_review
    assert s["pending_generation_previous"]["operation"] == "generate_deliverables"
    # T6 · 真正进入生成才递增版本。
    assert s["writing_version"] == 2

    # T10 · 四节都通过局部校验，被提升为可复用零件。
    keys = {"related_work:related_work_body", "related_work:direct_research_routes",
            f"related_work:{TARGET}", "related_work:gap_and_positioning"}
    assert set(s["section_checkpoints"]) == keys
    assert {item["status"] for item in s["section_checkpoints"].values()} == {"validated"}

    # T11/T12 · 拼成唯一正文；body 保持内部 paper_id，review 渲染成数字引用。
    assert s["review"].strip() and s["body"] == s["citation_source_text"]
    assert "[p1]" in s["citation_source_text"] and "[p3]" in s["citation_source_text"]
    assert "[p1]" not in s["review"] and "[1]" in s["review"]
    assert s["review"] == s["citation_rendered_text"]
    assert s["citation_map"] == {"p1": 1, "p2": 2, "p3": 3}
    assert s["citation_validation"]["valid"] is True
    # T13 · 挂上"待核验"牌，禁止直接交付。
    assert s["pending_result_validation"] is True

    # T14/T16 · 合并与落盘：只提交写手有权改的格子，状态版本前进一步。
    assert "review" in result.changed_state_fields
    assert s["agent_execution_status"] == "completed"
    assert s["agent_execution_budget"]["actions_committed"] == 1

    # T17 · 草稿先行发布 v1：冻结正文并记录发布时的输入指纹。
    v1 = publish_draft(s)
    assert (v1["version"], v1["grade"]) == (1, "draft")
    assert v1["source_fingerprint"] == check_input_fingerprint(s)
    # 发布物 = 草稿提示 + 公开正文 + 参考文献，正文原样包含在其中。
    assert s["review"] in v1["body"] and "[1]" in v1["body"]
    assert published_delivery(s)["version"] == 1
    v1_body = v1["body"]
    v1_review = s["review"]

    # T18 · 校对：第 3 节里"所有方法均优于基线"与 p3 原文矛盾。
    def contradiction_verifier(state, **kwargs):
        state["claim_verification"] = {
            "valid": False, "supported": 1, "unsupported": 1, "factual_claims": 2,
            "unverified": 0, "verification_coverage": 1.0,
            "claims": [{
                "claim_id": "c7", "section_id": TARGET, "factual": True,
                "sentence": "所有方法均优于基线", "support_status": "unsupported",
                "evidence_ids": ["p3:e001"], "issues": ["contradicts source"],
            }],
        }
        state["quality_gate"] = {
            "passed": False, "draft_released": False, "phase": "post_generation",
            "blocking_issues": [{"code": "claim_contradicted_by_evidence",
                                 "message": "结论与原文矛盾"}],
        }

    check(s, contradiction_verifier)
    report = s["check_report"]
    assert report["verdict"] == "needs_revision"
    assert "claim_contradicted_by_evidence" in {i["code"] for i in report["issues"]}
    assert any(i["blocks_draft"] for i in report["issues"])

    # T19 · 结算：摘牌 + 打已验证指纹；本轮没有更早的复印件，所以无可回滚。
    assert s["pending_result_validation"] is False
    assert s["autonomous_verified_fingerprint"] == _draft_fingerprint(s)
    assert "pending_generation_previous" not in s
    # T20 · 撤回同版发布物：v1 正是被这次校对判死的那一版。
    # 校对同样是一次计费动作：写作 1 次 + 核验 1 次。
    assert s["agent_execution_budget"]["actions_committed"] == 2
    assert s["publication_reviews"]["1"]["withdrawn"] is True
    assert published_delivery(s) is None
    # 发布档案是不可变快照：撤回只做标记，不篡改当时发布的内容。
    assert s["published_versions"][0]["body"] == v1_body

    # ==================================================================
    # 第 2 轮：只重写被点名的一节
    # ==================================================================
    before_reuse = {section_id: s["section_checkpoints"][f"related_work:{section_id}"]["text"]
                    for section_id in ("related_work_body", "direct_research_routes", "gap_and_positioning")}
    section_writer = SectionWriter()
    result2 = write(s, "rewrite_sections", section_writer, {"section_ids": [TARGET]})
    assert result2.status.value == "completed"

    # U1 · 动手前再拍一次复印件：这次拍下的是 v1 的全文与配套报告。
    assert s["pending_generation_previous"]["products"]["review"] == v1_review
    assert s["writing_version"] == 3

    # U4-U8 · 未点名章节命中零件库，0 次模型调用；目标节第一次漏引用、第二次通过。
    assert section_writer.calls == [
        "write_section:related_work:method_comparison:attempt_1",
        "write_section:related_work:method_comparison:attempt_2",
    ]
    # 零件库保存的是渲染前的内部正文（[p1]），公开正文里是渲染后的数字引用。
    for section_id in ("related_work_body", "direct_research_routes", "gap_and_positioning"):
        key = f"related_work:{section_id}"
        assert s["section_checkpoints"][key]["status"] == "validated"
        assert s["section_checkpoints"][key]["text"] in s["body"]
        # 文本逐字相同：未点名章节确实沿用上一版，而不是"重写后碰巧相似"。
        assert s["section_checkpoints"][key]["text"] == before_reuse[section_id]

    # U9 · 拼装后：目标节更新、其余节原样复用（不是整篇重写后假装只改一节）。
    assert "所有方法均优于基线" not in s["review"]
    assert "跨领域迁移与长文档场景" in s["review"]
    assert s["review"] == s["citation_rendered_text"] and s["body"] == s["citation_source_text"]
    assert s["section_checkpoints"][f"related_work:{TARGET}"]["writing_version"] == 3

    # U10 · 第二次提交只带这次真正变化的字段。
    assert "review" in result2.changed_state_fields
    assert s["agent_execution_budget"]["actions_committed"] == 3

    # U11 · 再校对：矛盾句已消失，报告通过。
    def clean_verifier(state, **kwargs):
        state["claim_verification"] = {
            "valid": True, "supported": 2, "unsupported": 0, "factual_claims": 2,
            "unverified": 0, "verification_coverage": 1.0,
            "claims": [{
                "claim_id": "c7", "section_id": TARGET, "factual": True,
                "sentence": "检索结果尚未覆盖跨领域迁移与长文档场景",
                "support_status": "supported", "evidence_ids": ["p3:e001"], "issues": [],
            }],
        }
        state["quality_gate"] = {"passed": True, "draft_released": True,
                                 "phase": "post_generation", "blocking_issues": []}

    check(s, clean_verifier)
    assert s["check_report"]["verdict"] == "passed"
    assert s["quality_gate"]["passed"] is True

    # U12/U13 · 有复印件可选，但新稿没有新增硬错误也没有退化 → 不回滚。
    assert not s.get("recovery_candidate_rejections")
    assert "跨领域迁移与长文档场景" in s["review"]
    assert s["pending_result_validation"] is False
    assert s["autonomous_verified_fingerprint"] == _draft_fingerprint(s)
    assert "pending_generation_previous" not in s

    # U14 · 发布 final v2：预检全过、报告对得上当前稿、引用 3/3。
    v2 = publish_draft(s)
    assert (v2["version"], v2["grade"]) == (2, "final")
    assert s["review"] in v2["body"]
    assert "所有方法均优于基线" not in v2["body"]
    delivered = published_delivery(s)
    assert (delivered["version"], delivered["grade"]) == (2, "final")

    # U15 · 结束条件（与 Main 的 finish 校验同源）：门禁通过、报告对得上、
    # 正文指纹等于已验证指纹。三者同时成立才允许结束并交付 v2。
    assert s["quality_gate"]["passed"] is True
    assert check_is_current(s) is True
    assert s["autonomous_verified_fingerprint"] == _draft_fingerprint(s)
    assert check_input_fingerprint(s) == s["check_report"]["input_fingerprint"]
