"""Tests for the real generator using a fake chat model (no API key needed)."""

from types import SimpleNamespace

from litreview.schemas import LLMClaim, LLMDraft, LLMRevision, LLMSection
from litreview.writer.graph import build_writer_graph
from litreview.writer.llm_generator import WRITER_ERROR_PREFIX, make_llm_generator

from tests.writer.mock_data import EVIDENCE, QUERY, QUERY_ID, SUB_QUESTIONS

GOOD = LLMDraft(sections=[LLMSection(title="Retrieval", sq_ids=["SQ1"], claims=[
    LLMClaim(text="Grounding lowers unsupported statements.", type="claim", evidence_ids=["E1"]),
])])


class FakeChatModel:
    """Mimics llm.with_structured_output(schema, include_raw=True).invoke(...)"""

    def __init__(self, results):
        self.results = list(results)  # each: LLMDraft (success) or str (parse error)
        self.calls = []
        self.schemas = []

    def with_structured_output(self, schema, include_raw=False):
        assert schema in (LLMDraft, LLMRevision) and include_raw
        return _Bound(self, schema)

    def invoke(self, messages, schema=None):
        self.calls.append(messages)
        self.schemas.append(schema)
        r = self.results.pop(0)
        raw = SimpleNamespace(usage_metadata={"input_tokens": 100, "output_tokens": 20})
        if isinstance(r, (LLMDraft, LLMRevision)):
            return {"raw": raw, "parsed": r, "parsing_error": None}
        return {"raw": raw, "parsed": None, "parsing_error": ValueError(r)}


class _Bound:
    def __init__(self, model, schema):
        self.model, self.schema = model, schema

    def invoke(self, messages):
        return self.model.invoke(messages, schema=self.schema)


STATE = {"query_id": QUERY_ID, "query": QUERY, "sub_questions": SUB_QUESTIONS,
         "evidence": EVIDENCE, "mode": "draft"}


def test_success_first_try():
    llm = FakeChatModel([GOOD])
    draft = build_writer_graph(make_llm_generator(llm)).invoke(STATE)["draft"]
    assert len(llm.calls) == 1
    assert draft.all_claims()[0].evidence_ids == ["E1"]
    assert draft.usage.input_tokens == 100 and draft.usage.output_tokens == 20


def test_prompt_contains_instructions_question_and_evidence():
    llm = FakeChatModel([GOOD])
    build_writer_graph(make_llm_generator(llm)).invoke(STATE)
    (sys_role, sys_text), (user_role, user_text) = llm.calls[0]
    assert sys_role == "system" and "ONLY that evidence" in sys_text
    assert user_role == "human" and QUERY in user_text
    assert "[E1]" in user_text and "SQ3" in user_text


def test_retry_after_parse_error_and_usage_summed():
    llm = FakeChatModel(["bad json", GOOD])
    draft = build_writer_graph(make_llm_generator(llm)).invoke(STATE)["draft"]
    assert len(llm.calls) == 2
    assert "bad json" in llm.calls[1][-1][1]           # error fed back to the model
    assert draft.usage.input_tokens == 200             # both attempts counted
    assert len(draft.sections) == 1


def test_all_attempts_fail_gives_empty_draft_with_error_gap():
    llm = FakeChatModel(["bad", "still bad"])
    draft = build_writer_graph(make_llm_generator(llm)).invoke(STATE)["draft"]
    assert draft.sections == []
    assert any(g.startswith(WRITER_ERROR_PREFIX) for g in draft.gaps)
    assert draft.usage.output_tokens == 40
