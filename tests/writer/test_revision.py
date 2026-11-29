"""Revision mode: only flagged claims change, IDs stay stable, one revision max."""

import pytest

from litreview.schemas import (
    CheckReport, CheckResult, CitationCheck, LLMClaim, LLMClaimRevision,
    LLMDraft, LLMRevision, LLMSection, Usage,
)
from litreview.writer.graph import build_writer_graph, make_writer_node
from litreview.writer.llm_generator import make_llm_generator
from litreview.writer.packer import pack_evidence
from litreview.writer.revision import (
    StaleCheckReport, apply_revision, flagged_claim_ids, should_revise,
)
from litreview.writer.stub_generator import stub_generator
from litreview.writer.validator import validate_draft

from tests.writer.mock_data import EVIDENCE, QUERY, QUERY_ID, SUB_QUESTIONS
from tests.writer.test_llm_generator import FakeChatModel

PACKED = pack_evidence(SUB_QUESTIONS, EVIDENCE)  # E1, E2 (SQ1), E3, E4 (SQ2)

ROUND0_LLM = LLMDraft(sections=[
    LLMSection(title="Retrieval", sq_ids=["SQ1"], claims=[
        LLMClaim(text="Grounding eliminates all unsupported statements.", type="claim", evidence_ids=["E1"]),
        LLMClaim(text="Citation-graph traversal increased recall.", type="claim", evidence_ids=["E2"]),
    ]),
    LLMSection(title="Evaluation", sq_ids=["SQ2"], claims=[
        LLMClaim(text="Evaluation is the next topic.", type="transition"),
        LLMClaim(text="ALCE uses citation-graph traversal.", type="claim", evidence_ids=["E3"]),
        LLMClaim(text="Search engines supported about half their sentences.", type="claim", evidence_ids=["E4"]),
    ]),
])


def round0():
    return validate_draft(ROUND0_LLM, PACKED, query_id=QUERY_ID, revision=0,
                          usage=Usage(), sub_questions=SUB_QUESTIONS)


def check_report(**labels):
    return CheckReport(query_id=QUERY_ID, revision=0, check_results=[
        CheckResult(claim_id=cid, label=lab, rationale=f"note for {cid}",
                    per_citation=[CitationCheck(evidence_id="E1", label=lab)])
        for cid, lab in labels.items()
    ])


REPORT = check_report(C1="partial", C2="supported", C4="unsupported", C5="supported")


def apply(revisions, gaps=None, flagged=("C1", "C4")):
    return apply_revision(round0(), LLMRevision(revisions=revisions, gaps=gaps or []),
                          PACKED, flagged_ids=list(flagged), usage=Usage(),
                          sub_questions=SUB_QUESTIONS)


# --- choosing what to revise ---------------------------------------------

def test_flagged_ids_partial_and_unsupported_by_default():
    assert flagged_claim_ids(round0(), REPORT) == ["C1", "C4"]


def test_flagged_ids_configurable_labels():
    assert flagged_claim_ids(round0(), REPORT, revise_labels=["unsupported"]) == ["C4"]


def test_stale_report_rejected():
    stale = REPORT.model_copy(update={"revision": 1})
    with pytest.raises(StaleCheckReport):
        flagged_claim_ids(round0(), stale)


def test_should_revise_respects_limit():
    assert should_revise({"draft": round0(), "check_report": REPORT})
    done = round0().model_copy(update={"revision": 1})
    assert not should_revise({"draft": done, "check_report": REPORT})
    clean = check_report(C1="supported", C2="supported", C4="supported", C5="supported")
    assert not should_revise({"draft": round0(), "check_report": clean})


# --- applying the patch -----------------------------------------------------

def test_unflagged_claims_unchanged():
    before = {c.claim_id: c.model_dump() for c in round0().all_claims()}
    after = apply([
        LLMClaimRevision(claim_id="C1", action="revise",
                         text="Grounding lowered unsupported statements.", evidence_ids=["E1"]),
        LLMClaimRevision(claim_id="C4", action="delete"),
    ])
    for c in after.all_claims():
        if c.claim_id not in ("C1", "C4"):
            assert c.model_dump() == before[c.claim_id]


def test_revise_keeps_id_and_updates_text():
    d = apply([LLMClaimRevision(claim_id="C1", action="revise",
                                text="Grounding lowered unsupported statements.", evidence_ids=["E1"])],
              flagged=["C1"])
    c1 = d.all_claims()[0]
    assert (c1.claim_id, c1.text) == ("C1", "Grounding lowered unsupported statements.")
    assert d.revision == 1 and d.revision_report.revised == ["C1"]


def test_recite_only_keeps_wording():
    d = apply([LLMClaimRevision(claim_id="C4", action="revise", text="", evidence_ids=["E3", "E2"])],
              flagged=["C4"])
    c4 = next(c for c in d.all_claims() if c.claim_id == "C4")
    assert c4.text == "ALCE uses citation-graph traversal."
    assert c4.evidence_ids == ["E3", "E2"]
    assert "E2" in d.evidence


def test_delete_removes_claim_without_renumbering():
    d = apply([LLMClaimRevision(claim_id="C4", action="delete")], flagged=["C4"])
    assert [c.claim_id for c in d.all_claims()] == ["C1", "C2", "C3", "C5"]
    assert d.revision_report.deleted == ["C4"]


def test_empty_section_dropped_but_section_ids_kept():
    d = apply([LLMClaimRevision(claim_id="C1", action="delete"),
               LLMClaimRevision(claim_id="C2", action="delete")], flagged=["C1", "C2"])
    assert [s.section_id for s in d.sections] == ["S2"]


def test_edit_to_unflagged_claim_ignored():
    d = apply([LLMClaimRevision(claim_id="C2", action="delete"),
               LLMClaimRevision(claim_id="C1", action="delete")], flagged=["C1"])
    assert "C2" in [c.claim_id for c in d.all_claims()]
    assert d.revision_report.ignored == ["C2"]


def test_flagged_claim_without_revision_kept_and_reported():
    d = apply([LLMClaimRevision(claim_id="C1", action="delete")])
    assert "C4" in [c.claim_id for c in d.all_claims()]
    assert d.revision_report.unrevised == ["C4"]


def test_invented_id_in_revision_dropped_and_counted():
    d = apply([LLMClaimRevision(claim_id="C1", action="revise", text="x.", evidence_ids=["E1", "E77"])],
              flagged=["C1"])
    assert d.all_claims()[0].evidence_ids == ["E1"]
    assert d.validation.invalid_reference_rate == 0.5


def test_new_gap_added_once():
    d = apply([LLMClaimRevision(claim_id="C4", action="delete")],
              gaps=["SQ2: no passage describes ALCE's method."], flagged=["C4"])
    assert sum("SQ2" in g for g in d.gaps) == 1
    assert sum("SQ3" in g for g in d.gaps) == 1  # round-0 gap carried over


# --- through the graph and the pipeline node ---------------------------------

def pipeline_state():
    return {"query_id": QUERY_ID, "query": QUERY,
            "sub_questions": SUB_QUESTIONS, "evidence": EVIDENCE}


def test_two_rounds_through_pipeline_node_with_stub():
    node = make_writer_node(build_writer_graph(stub_generator))
    state = pipeline_state()
    r0 = node(state)
    state.update(draft=r0["draft"], check_report=CheckReport(
        query_id=QUERY_ID, revision=0,
        check_results=[CheckResult(claim_id="C1", label="unsupported")]))
    r1 = node(state)
    assert r1["draft"].revision == 1
    assert "C1" not in [c.claim_id for c in r1["draft"].all_claims()]  # stub deletes
    state["draft"] = r1["draft"]
    assert node(state) == {}  # limit reached: Writer does not run again


def test_llm_revision_prompt_and_schema():
    llm = FakeChatModel([LLMRevision(revisions=[
        LLMClaimRevision(claim_id="C1", action="revise", text="Grounding lowered unsupported statements.",
                         evidence_ids=["E1"])])])
    graph = build_writer_graph(make_llm_generator(llm))
    out = graph.invoke({**pipeline_state(), "mode": "revise", "prior_draft": round0(),
                        "check_report": REPORT})
    assert llm.schemas == [LLMRevision]
    system, user = llm.calls[0][0][1], llm.calls[0][1][1]
    assert "REVISING" in system and "ONLY that evidence" in system
    assert "C1: verdict partial" in user and "note for C1" in user
    assert "C2: verdict" not in user  # supported claims are not sent as flags
    assert out["draft"].revision_report.unrevised == ["C4"]


def test_nothing_flagged_skips_llm_call():
    llm = FakeChatModel([])
    clean = check_report(C1="supported", C2="supported", C4="supported", C5="supported")
    out = build_writer_graph(make_llm_generator(llm)).invoke(
        {**pipeline_state(), "mode": "revise", "prior_draft": round0(), "check_report": clean})
    assert llm.calls == []
    assert out["draft"].revision == 1 and out["draft"].usage.total_tokens == 0
