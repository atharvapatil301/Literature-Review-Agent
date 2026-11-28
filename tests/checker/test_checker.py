from litreview.checker.checker import CitationChecker
from litreview.checker.verifier import LLMVerifier, OverlapVerifier
from litreview.schemas import Claim, Draft, EvidenceRef, Section, Usage, ValidationReport

from tests.checker.fakes import FakeLLM, ScriptedVerifier
from tests.checker.mock_data import INTENDED_LABELS, make_mock_draft


def make_draft(claims, uncited=()):
    evidence = {f"E{i}": EvidenceRef(corpus_id=str(i), title="t", offsets=(0, 6), text=f"span {i}") for i in (1, 2, 3)}
    return Draft(query_id="q", revision=0,
                 sections=[Section(section_id="S1", title="t", sq_ids=["SQ1"],
                                   claims=[Claim(**{"type": "claim", "evidence_ids": [], **c}) for c in claims])],
                 evidence=evidence, validation=ValidationReport(uncited_claims=list(uncited)), usage=Usage())


def by_span(mapping, joint="supported"):
    """single span -> mapping[span]; several spans -> joint."""
    return lambda claim, spans: mapping[spans[0]] if len(spans) == 1 else joint


def test_single_citation_uses_its_label_without_extra_call():
    v = ScriptedVerifier(by_span({"span 1": "partial"}))
    r = CitationChecker(v).check(make_draft([{"claim_id": "C1", "text": "x", "evidence_ids": ["E1"]}])).check_results[0]
    assert r.label == "partial" and [pc.label for pc in r.per_citation] == ["partial"]
    assert len(v.calls) == 1


def test_multi_citation_any_supported_skips_joint_call():
    v = ScriptedVerifier(by_span({"span 1": "partial", "span 2": "supported"}, joint="unsupported"))
    out = CitationChecker(v).check(make_draft([{"claim_id": "C1", "text": "x", "evidence_ids": ["E1", "E2"]}]))
    assert out.check_results[0].label == "supported"
    assert len(v.calls) == 2 and out.judge_calls == 2


def test_multi_citation_none_supported_makes_one_joint_call():
    v = ScriptedVerifier(by_span({"span 1": "partial", "span 2": "unsupported", "span 3": "partial"}))
    out = CitationChecker(v).check(make_draft([{"claim_id": "C1", "text": "x", "evidence_ids": ["E1", "E2", "E3"]}]))
    r = out.check_results[0]
    assert r.label == "supported"
    assert [pc.label for pc in r.per_citation] == ["partial", "unsupported", "partial"]
    assert len(v.calls) == 4 and v.calls[-1][1] == ["span 1", "span 2", "span 3"]


def test_joint_call_prompt_numbers_spans():
    llm = FakeLLM(['{"label": "partial"}', '{"label": "partial"}', '{"label": "supported"}'])
    out = CitationChecker(LLMVerifier(llm)).check(
        make_draft([{"claim_id": "C1", "text": "x", "evidence_ids": ["E1", "E2"]}]))
    assert out.check_results[0].label == "supported"
    joint_prompt = llm.calls[-1][1].content
    assert "[1] span 1" in joint_prompt and "[2] span 2" in joint_prompt


def test_uncited_claim_is_unsupported_and_reported():
    v = ScriptedVerifier(lambda c, s: "supported")
    r = CitationChecker(v).check(make_draft([{"claim_id": "C1", "text": "x"}], uncited=["C1"])).check_results[0]
    assert (r.claim_id, r.label, r.per_citation) == ("C1", "unsupported", [])
    assert v.calls == []


def test_transitions_skipped_and_logged():
    v = ScriptedVerifier(lambda c, s: "supported")
    out = CitationChecker(v).check(make_draft([
        {"claim_id": "C1", "text": "x", "type": "transition"},
        {"claim_id": "C2", "text": "y", "evidence_ids": ["E1"]},
    ]))
    assert out.skipped_transitions == ["C1"] and [r.claim_id for r in out.check_results] == ["C2"]


def test_missing_evidence_id_recorded_not_judged():
    v = ScriptedVerifier(lambda c, s: "supported")
    out = CitationChecker(v).check(make_draft([{"claim_id": "C1", "text": "x", "evidence_ids": ["E1", "E99"]}]))
    assert out.missing_evidence_ids == ["E99"]
    assert [pc.evidence_id for pc in out.check_results[0].per_citation] == ["E1"]


def test_judge_errors_counted_and_flagged():
    llm = FakeLLM(["nonsense"])  # always unparseable
    out = CitationChecker(LLMVerifier(llm)).check(make_draft([
        {"claim_id": "C1", "text": "x", "evidence_ids": ["E1"]},
        {"claim_id": "C2", "text": "y", "evidence_ids": ["E2", "E3"]},
    ]))
    assert out.judge_calls == 4 and out.judge_errors == 4  # C1: 1 call; C2: 2 per-citation + 1 joint
    assert all(r.judge_error and r.label == "unsupported" for r in out.check_results)
    assert out.usage.input_tokens == 4 * 2 * 100  # every call retried once


def test_usage_summed():
    v = ScriptedVerifier(by_span({"span 1": "partial", "span 2": "partial"}, joint="partial"))
    out = CitationChecker(v).check(make_draft([{"claim_id": "C1", "text": "x", "evidence_ids": ["E1", "E2"]}]))
    assert (out.usage.input_tokens, out.usage.output_tokens) == (30, 6)


def test_accepts_dict_draft():
    d = make_mock_draft().model_dump()
    assert CitationChecker(OverlapVerifier()).check(d).query_id == "mock_checker_001"


def test_mock_draft_offline_labels():
    out = CitationChecker(OverlapVerifier()).check(make_mock_draft())
    assert {r.claim_id: r.label for r in out.check_results} == INTENDED_LABELS
    c6 = next(r for r in out.check_results if r.claim_id == "C6")
    assert [pc.label for pc in c6.per_citation] == ["partial", "partial"]
    assert out.skipped_transitions == ["C2"]


def test_rationale_span_numbers_become_evidence_ids():
    from litreview.checker.checker import name_spans

    assert name_spans("Span [1] covers latency; [2] covers tokens; [3] is out of range.", ["E4", "E9"]) == \
        "Span E4 covers latency; E9 covers tokens; [3] is out of range."
    llm = FakeLLM(['{"label": "partial", "rationale": "[1] only covers part."}',
                   '{"label": "partial", "rationale": "[1] only covers part."}',
                   '{"label": "partial", "rationale": "[1] covers A, [2] covers B, C is missing."}'])
    r = CitationChecker(LLMVerifier(llm)).check(
        make_draft([{"claim_id": "C1", "text": "x", "evidence_ids": ["E2", "E3"]}])).check_results[0]
    assert [pc.rationale for pc in r.per_citation] == ["E2 only covers part.", "E3 only covers part."]
    assert r.rationale == "E2 covers A, E3 covers B, C is missing."


def test_checker_instructions_constant():
    from litreview.checker.verifier import CHECKER_INSTRUCTIONS, PROMPTS

    assert CHECKER_INSTRUCTIONS == PROMPTS["v2"]
