from litreview.writer.packer import pack_evidence
from litreview.schemas import LLMClaim, LLMDraft, LLMSection, Usage
from litreview.writer.validator import normalize_eid, validate_draft

from tests.writer.mock_data import EVIDENCE, QUERY_ID, SUB_QUESTIONS

PACKED = pack_evidence(SUB_QUESTIONS, EVIDENCE)  # E1..E4


def _validate(claims, gaps=None):
    llm = LLMDraft(sections=[LLMSection(title="T", sq_ids=["SQ1"], claims=claims)],
                   gaps=gaps or [])
    return validate_draft(llm, PACKED, query_id=QUERY_ID, revision=0,
                          usage=Usage(), sub_questions=SUB_QUESTIONS)


def test_normalize_eid():
    assert normalize_eid("[e3]") == "E3"
    assert normalize_eid(" E 12 ") == "E12"
    assert normalize_eid("paper101") == "paper101"


def test_invented_id_dropped_recorded_and_counted():
    d = _validate([LLMClaim(text="A.", type="claim", evidence_ids=["E1", "E99"])])
    assert d.sections[0].claims[0].evidence_ids == ["E1"]
    assert d.validation.dropped_ids[0].evidence_id == "E99"
    assert d.validation.raw_citation_count == 2
    assert d.validation.invalid_reference_rate == 0.5


def test_formatting_fixed_but_not_counted_invalid():
    d = _validate([LLMClaim(text="A.", type="claim", evidence_ids=["[e2]"])])
    assert d.sections[0].claims[0].evidence_ids == ["E2"]
    assert d.validation.invalid_reference_rate == 0.0


def test_uncited_claim_listed():
    d = _validate([LLMClaim(text="A.", type="claim", evidence_ids=[]),
                   LLMClaim(text="Next.", type="transition", evidence_ids=[])])
    assert d.validation.uncited_claims == ["C1"]


def test_transition_with_citation_becomes_claim():
    d = _validate([LLMClaim(text="A.", type="transition", evidence_ids=["E3"])])
    assert d.sections[0].claims[0].type == "claim"
    assert d.validation.reclassified_transitions == ["C1"]


def test_evidence_map_contains_only_cited_ids():
    d = _validate([LLMClaim(text="A.", type="claim", evidence_ids=["E4", "E2"])])
    assert list(d.evidence) == ["E2", "E4"]
    assert d.evidence["E4"].corpus_id == "202"


def test_claim_ids_unique_across_sections_and_empty_sections_dropped():
    llm = LLMDraft(sections=[
        LLMSection(title="A", sq_ids=["SQ1"], claims=[LLMClaim(text="x", type="claim", evidence_ids=["E1"])]),
        LLMSection(title="Empty", sq_ids=["SQ2"], claims=[]),
        LLMSection(title="B", sq_ids=["SQ2"], claims=[LLMClaim(text="y", type="claim", evidence_ids=["E3"])]),
    ])
    d = validate_draft(llm, PACKED, query_id=QUERY_ID, revision=0, usage=Usage())
    assert [s.section_id for s in d.sections] == ["S1", "S2"]
    assert [c.claim_id for c in d.all_claims()] == ["C1", "C2"]


def test_packer_gaps_added_to_draft_gaps():
    d = _validate([LLMClaim(text="A.", type="claim", evidence_ids=["E1"])])
    assert any("SQ3" in g for g in d.gaps)


def test_llm_gap_with_sq_id_not_duplicated():
    d = _validate([LLMClaim(text="A.", type="claim", evidence_ids=["E1"])],
                  gaps=["SQ3: no evidence on self-consistency checks."])
    assert len([g for g in d.gaps if "SQ3" in g]) == 1
