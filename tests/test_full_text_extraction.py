"""全文后部覆盖、精确位置、调用上限和停止信号回归；不请求外部服务。"""
import json

import pytest

from app.agent.execution_budget import AgentBudgetExceeded
from app.core.chunk_tokenizer import get_chunk_tokenizer
from app.tools.chunk_pdf import chunk_pdf
from app.tools.extract_paper_card import extract_paper_card, batch_extract_paper_cards


METHOD = "We propose a retrieval method using a dual encoder for document retrieval."
RESULT = "Results show an accuracy of 91% on the evaluated benchmark."
LIMIT = "Our limitation is that the evaluation covers only one language."
PAPER = {"paper_id": "test:full", "title": "Retrieval Study", "source": "test", "year": 2023}


class Model:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def complete(self, prompt, **kwargs):
        self.calls.append(prompt)
        if self.error:
            raise self.error
        return json.dumps({field: [text] if text in prompt else [] for field, text in (
            ("method", METHOD), ("results", RESULT), ("limitations", LIMIT))})


def parsed(*pages):
    from app.tools.parse_pdf import split_paper_sections
    return {"full_text": "\n".join(pages), "sections": split_paper_sections("\n".join(pages)), "pages": [
        {"page": i + 1, "text": text} for i, text in enumerate(pages)]}


def test_late_results_and_limitations_survive_candidate_sampling():
    intro = "An earlier sentence discusses related retrieval work.\n" * 200
    source = parsed(intro, "Methods\n" + METHOD, "Results\n" + RESULT, "Limitations\n" + LIMIT + "\nReferences\nBibliographic entry.")
    assert source["full_text"].index(RESULT) > 8000
    model = Model()
    card = extract_paper_card(PAPER, source, model)
    assert card.method == METHOD
    assert card.results == RESULT
    assert card.limitations == [LIMIT]
    assert card.extraction_coverage.status == "complete"
    assert card.quality_status == "valid"
    for field in ("method", "results", "limitations"):
        assert card.field_claims[field][0].explicitly_reported
        for eid in card.field_evidence[field]:
            span = next(s for s in card.evidence_spans if s.evidence_id == eid)
            text = source["pages"][span.page - 1]["text"]
            assert text[span.char_start:span.char_end] == span.text
    assert card.field_claims["results"][0].source_text == RESULT
    assert card.sample_size is None


@pytest.mark.parametrize('bad_response', ['not JSON', '{"method": "wrong type"}'])
def test_one_malformed_chunk_does_not_skip_remaining_selected_chunks(bad_response):
    class OnceMalformed(Model):
        def complete(self, prompt, **kwargs):
            if not self.calls:
                self.calls.append(prompt)
                return bad_response
            return super().complete(prompt, **kwargs)
    model = OnceMalformed()
    card = extract_paper_card(PAPER, parsed('Methods\n' + METHOD, 'Results\n' + RESULT), model)
    assert len(model.calls) == 2
    assert any(r.status == 'failed' for r in card.extraction_coverage.chunks)
    assert any(r.status == 'processed' for r in card.extraction_coverage.chunks)
    assert not any(r.reason == 'provider_failure' for r in card.extraction_coverage.chunks)
    assert card.method == METHOD or card.results == RESULT


def test_provider_failure_still_stops_remaining_chunks():
    model = Model(TimeoutError('provider unavailable'))
    card = extract_paper_card(PAPER, parsed('Methods\n' + METHOD, 'Results\n' + RESULT), model)
    assert len(model.calls) == 1
    assert any(r.reason == 'provider_failure' for r in card.extraction_coverage.chunks)


@pytest.mark.parametrize("page_mode", [True, False])
def test_chunk_offsets_overlap_and_all_text_coverage(page_mode):
    text = "Methods\n" + ("Long paragraph with Chinese 内容🔬。\n" * 90) + "\nResults\n" + RESULT
    source = parsed(text) if page_mode else {"full_text": text}
    chunks = chunk_pdf(source, max_tokens=64)
    encode = get_chunk_tokenizer().encode_ordinary
    positions = set()
    for chunk in chunks:
        assert len(encode(chunk["text"])) <= 64
        assert text[chunk["char_start"]:chunk["char_end"]] == chunk["text"]
        assert chunk["offset_basis"] == ("page" if page_mode else "full_text")
        positions.update(range(chunk["char_start"], chunk["char_end"]))
    assert all(i in positions for i, char in enumerate(text) if not char.isspace())
    assert any(a["char_end"] > b["char_start"] for a, b in zip(chunks, chunks[1:]))


def test_default_token_windows_reset_at_chapter_and_page_boundaries():
    first_page = "Methods\n" + " token" * 600 + "\nResults\n" + RESULT
    continuation = "An independent page continues the results."
    chunks = chunk_pdf(parsed(first_page, continuation))
    first, second, results, next_page = chunks
    encode = get_chunk_tokenizer().encode_ordinary
    assert len(encode(first["text"])) == 512
    assert len(encode(first_page[:second["char_start"]])) == 435
    assert len(encode(first_page[second["char_start"]:first["char_end"]])) == 77
    assert first["section"] == second["section"] == "method"
    assert second["char_end"] == results["char_start"]
    assert results["section"] == next_page["section"] == "results"
    assert results["page"] == 1 and results["char_end"] == len(first_page)
    assert next_page["page"] == 2 and next_page["char_start"] == 0
    assert next_page["text"] == continuation


def test_call_limit_marks_unread_pages_and_quality_partial(monkeypatch):
    from app.core.config import get_settings
    monkeypatch.setattr(get_settings(), "card_extraction_max_chunks", 1)
    model = Model()
    card = extract_paper_card(PAPER, parsed(METHOD, RESULT), model)
    assert len(model.calls) == 1
    assert card.method == METHOD
    assert card.results is None
    assert card.extraction_coverage.status == "partial"
    assert card.extraction_coverage.chunks[-1].reason == "chunk_call_limit"
    assert card.quality_status == "partial"


def test_reference_pages_excluded_but_appendix_processed():
    model = Model()
    card = extract_paper_card(PAPER, parsed(METHOD, "References\n" + RESULT,
                                          "Appendix\n" + LIMIT), model)
    assert len(model.calls) == 2
    assert card.results is None
    # 原有访问门禁仍要求完整章节标记；处理附录不自动升级访问权限。
    assert card.limitations == []
    assert LIMIT in model.calls[-1]
    assert any(r.status == "excluded" for r in card.extraction_coverage.chunks)


def test_hallucinated_or_changed_numeric_quote_is_rejected():
    class BadModel:
        def complete(self, *args, **kwargs):
            return json.dumps({"results": [RESULT.replace("91%", "99%")], "method": [METHOD]})
    card = extract_paper_card(PAPER, parsed(METHOD, RESULT), BadModel())
    assert card.results is None
    assert "results" not in card.field_claims


def test_provider_failure_preserves_prior_evidence_and_marks_rest_skipped():
    class FailingModel(Model):
        def complete(self, *args, **kwargs):
            if self.calls:
                raise TimeoutError("private detail should not enter coverage")
            return super().complete(*args, **kwargs)
    card = extract_paper_card(PAPER, parsed(METHOD, RESULT, LIMIT), FailingModel())
    assert card.method == METHOD
    assert card.extraction_coverage.status == "partial"
    assert [r.status for r in card.extraction_coverage.chunks] == ["processed", "failed", "skipped"]
    assert "private detail" not in card.model_dump_json()


@pytest.mark.parametrize("error", [InterruptedError("cancel"), AgentBudgetExceeded("budget")])
def test_stop_signals_escape_single_and_batch_extraction(error):
    with pytest.raises(type(error)):
        extract_paper_card(PAPER, parsed(METHOD), Model(error))
    with pytest.raises(type(error)):
        batch_extract_paper_cards([PAPER], {PAPER["paper_id"]: parsed(METHOD)}, Model(error))


def test_cancel_probe_stops_between_chunks():
    model = Model()
    with pytest.raises(InterruptedError):
        extract_paper_card(PAPER, parsed(METHOD, RESULT), model,
                           should_cancel=lambda: len(model.calls) >= 1)
    assert len(model.calls) == 1


def test_coverage_roundtrip_and_no_rule_fallback_for_empty_output():
    from app.schemas.paper_schema import PaperCard
    class EmptyModel:
        def complete(self, *args, **kwargs):
            return '{"method": []}'
    card = extract_paper_card(PAPER, parsed(METHOD), EmptyModel())
    assert card.method == ""
    assert card.quality_status == "invalid"
    restored = PaperCard.model_validate_json(card.model_dump_json())
    assert restored.extraction_coverage == card.extraction_coverage


def test_abstract_route_retains_existing_protocol():
    class AbstractModel:
        def complete(self, prompt, **kwargs):
            assert "research_problem" in prompt
            return json.dumps({"method": METHOD})
    card = extract_paper_card({**PAPER, "abstract": METHOD}, llm=AbstractModel())
    assert card.extraction_coverage is None
    assert card.evidence_source == "abstract"


def test_cross_page_continuation_prefixes_prompt_without_mutating_chunk_text():
    from app.tools.chunk_pdf import CROSS_PAGE_CONTEXT_TAIL_CHARS, chunk_text_with_continuation

    prev_body = "EARLY_PREFIX_MARKER. " + ("Leading filler words. " * 25) + "TAIL_SENTENCE_ON_PAGE_ONE."
    cont_head = "CONTINUATION_ON_PAGE_TWO continues the methodology."
    page1 = "Methods\n" + prev_body
    page2 = cont_head + "\nResults\n" + RESULT
    page3 = "Unrelated page after gap."

    chunks = chunk_pdf(
        {
            "pages": [
                {"page": 1, "text": page1},
                {"page": 2, "text": page2},
                {"page": 3, "text": page3},
            ],
            "full_text": "\n".join([page1, page2, page3]),
        },
        paper_id="p",
    )
    by_id = {c["chunk_id"]: c for c in chunks}
    head_chunk = next(c for c in chunks if c["page"] == 2 and c["section"] == "method")
    results_chunk = next(c for c in chunks if c["page"] == 2 and c["section"] == "results")
    page1_chunk = chunks[0]

    assert head_chunk["char_start"] == 0
    assert head_chunk["text"] == cont_head + "\n"
    prefixed = chunk_text_with_continuation(head_chunk, by_id)
    expected_tail = page1_chunk["text"][-CROSS_PAGE_CONTEXT_TAIL_CHARS:]
    assert len(expected_tail) == CROSS_PAGE_CONTEXT_TAIL_CHARS
    assert prefixed == f"……(接上页末尾)\n{expected_tail}\n{head_chunk['text']}"
    assert "EARLY_PREFIX_MARKER." not in prefixed

    # 非续接块（首块、页内后续新章节）保持原样
    assert chunk_text_with_continuation(page1_chunk, by_id) == page1_chunk["text"]
    assert chunk_text_with_continuation(results_chunk, by_id) == results_chunk["text"]

    # char_start > 0 的同页后续滑窗不拼接
    synthetic_later_window = {**head_chunk, "chunk_id": 99, "char_start": 10}
    assert chunk_text_with_continuation(synthetic_later_window, {**by_id, 99: synthetic_later_window}) == head_chunk["text"]

    # 跳页（page 1 -> page 3）不拼接
    gap_chunks = chunk_pdf(
        {"pages": [{"page": 1, "text": page1}, {"page": 3, "text": cont_head}], "full_text": page1 + "\n" + cont_head},
        paper_id="p",
    )
    assert chunk_text_with_continuation(gap_chunks[1], {c["chunk_id"]: c for c in gap_chunks}) == cont_head

    # full_text 模式（page is None）不拼接
    full_only_chunks = chunk_pdf({"full_text": page1 + "\n" + cont_head}, max_tokens=32, paper_id="p")
    full_by_id = {c["chunk_id"]: c for c in full_only_chunks}
    assert all(chunk_text_with_continuation(c, full_by_id) == c["text"] for c in full_only_chunks)


@pytest.mark.parametrize("leading_whitespace", ["", "\n  "])
def test_cross_page_continuation_stops_at_new_subheading_in_same_section_family(leading_whitespace):
    from app.tools.chunk_pdf import chunk_text_with_continuation

    page2 = leading_whitespace + "2.2 Methods\nThe second method uses a different dataset."
    chunks = chunk_pdf(parsed("2.1 Methods\nThe first method uses a dual encoder.", page2))
    prev, current = chunks
    assert current["page"] == prev["page"] + 1
    assert current["section"] == prev["section"] == "method"
    assert current["char_start"] == 0
    assert current["text"] == page2
    assert chunk_text_with_continuation(current, {c["chunk_id"]: c for c in chunks}) == page2


def test_cross_page_prompt_marks_current_page_as_the_only_quote_source():
    page1 = "Methods\n" + METHOD + "\nThe analysis was then"
    page2 = "repeated on a second collection of documents."
    model = Model()
    extract_paper_card(PAPER, parsed(page1, page2), model)

    prompts_by_block = {prompt.split("原文块：\n", 1)[1]: prompt for prompt in model.calls}
    assert page1 + "\n" in prompts_by_block
    continuation_block = f"……(接上页末尾)\n{page1}\n【当前页正文】\n{page2}\n"
    assert "所有摘录必须来自“【当前页正文】”之后的文字" in prompts_by_block[continuation_block]


def test_cross_page_prompt_prefix_does_not_pollute_locate_quote_validation():
    from app.tools.chunk_pdf import CROSS_PAGE_CONTEXT_TAIL_CHARS

    page1_tail = "Results show an auxiliary baseline accuracy of 77% on pilot samples."
    page1_text = "Methods\n" + METHOD + "\n" + page1_tail
    page2_text = RESULT
    source = parsed(page1_text, page2_text)

    class ContinuationAwareModel:
        def __init__(self):
            self.calls = []

        def complete(self, prompt, **kwargs):
            self.calls.append(prompt)
            if "原文块：\n……(接上页末尾)\n" in prompt:
                # 模拟 LLM 从拼接的上页上下文中摘出 page1_tail，同时从当前块中摘出 page2_text
                assert page1_tail[-CROSS_PAGE_CONTEXT_TAIL_CHARS:] in prompt
                return json.dumps({"results": [page1_tail, page2_text]})
            return json.dumps({"method": [METHOD]})

    model = ContinuationAwareModel()
    card = extract_paper_card(PAPER, source, model)

    assert any("原文块：\n……(接上页末尾)\n" in call for call in model.calls)
    # 拼接上下文里的引用必须被 locate_quote(chunk["text"], quote) 拒绝
    assert "extraction:quote_not_in_source" in card.quality_issues
    assert page1_tail not in (card.results or "")
    assert card.results == page2_text
    span = next(s for s in card.evidence_spans if s.text == page2_text)
    assert span.page == 2
    assert source["pages"][1]["text"][span.char_start:span.char_end] == page2_text
    assert all(s.text != page1_tail for s in card.evidence_spans)
