"""Renderer: Draft -> ScholarQA-CS2 answer JSON."""

import json
import re

import pytest

from litreview.schemas import EvidenceSpan, LLMClaim, LLMDraft, LLMSection, SubQuestion, Usage
from litreview.writer.packer import pack_evidence
from litreview.writer.renderer import attach_markers, render_sqa, to_sqa_json
from litreview.writer.validator import validate_draft

SQS = [SubQuestion(sq_id="SQ1", text="q1"), SubQuestion(sq_id="SQ2", text="q2")]
EV = [
    EvidenceSpan(corpus_id="101", title="Grounding Paper", text="Span A from 101.", offsets=(0, 10), sq_id="SQ1"),
    EvidenceSpan(corpus_id="101", title="Grounding Paper", text="Span B from 101.", offsets=(50, 60), sq_id="SQ1"),
    EvidenceSpan(corpus_id="202", title="Graph Paper", text="Span from 202.", offsets=(0, 10), sq_id="SQ2"),
]
PACKED = pack_evidence(SQS, EV)  # E1, E2 = paper 101; E3 = paper 202


def draft(sections, gaps=None):
    llm = LLMDraft(sections=sections, gaps=gaps or [])
    return validate_draft(llm, PACKED, query_id="q", revision=0, usage=Usage(), sub_questions=SQS)


D = draft([
    LLMSection(title="Grounding", sq_ids=["SQ1"], claims=[
        LLMClaim(text="Grounding helps.", type="claim", evidence_ids=["E1"]),
        LLMClaim(text="It also helps in another way.", type="claim", evidence_ids=["E2", "E3"]),
        LLMClaim(text="Next, graphs.", type="transition"),
    ]),
    LLMSection(title="Graphs", sq_ids=["SQ2"], claims=[
        LLMClaim(text="Graphs raise recall", type="claim", evidence_ids=["E3"]),
    ]),
], gaps=["SQ3: nothing on self-consistency."])


def test_attach_markers():
    assert attach_markers("A result.", ["[1]", "[2]"]) == "A result [1][2]."
    assert attach_markers("No period", ["[1]"]) == "No period [1]"
    assert attach_markers('Called "robust."', ["[1]"]) == 'Called "robust [1]."'
    assert attach_markers("Plain.", []) == "Plain."


def test_section_text_and_markers():
    s1 = render_sqa(D).sections[0]
    assert s1.text == "Grounding helps [1]. It also helps in another way [1][2]. Next, graphs."


def test_same_paper_one_id_with_both_snippets():
    s1 = render_sqa(D).sections[0]
    c1 = next(c for c in s1.citations if c.id == "[1]")
    assert c1.title == "Grounding Paper"
    assert c1.snippets == ["Span A from 101.", "Span B from 101."]


def test_numbering_shared_across_sections():
    s2 = render_sqa(D).sections[1]
    assert s2.text == "Graphs raise recall [2]"
    assert [c.id for c in s2.citations] == ["[2]"]


def test_every_citation_id_appears_in_its_section_text():
    for sec in render_sqa(D).sections:
        for c in sec.citations:
            assert c.id in sec.text


def test_every_marker_in_text_has_a_citation_entry():
    for sec in render_sqa(D).sections:
        used = set(re.findall(r"\[\d+\]", sec.text))
        assert used == {c.id for c in sec.citations}


def test_leftover_eid_markers_removed():
    d = draft([LLMSection(title="T", sq_ids=["SQ1"], claims=[
        LLMClaim(text="Grounding helps [E1].", type="claim", evidence_ids=["E1"])])])
    assert render_sqa(d).sections[0].text == "Grounding helps [1]."


def test_gaps_excluded_by_default_and_included_on_request():
    assert [s.title for s in render_sqa(D).sections] == ["Grounding", "Graphs"]
    with_gaps = render_sqa(D, include_gaps=True).sections[-1]
    assert with_gaps.text == "nothing on self-consistency."
    assert with_gaps.citations == []


def test_writer_error_never_rendered():
    d = draft([], gaps=["WRITER_ERROR: bad json"])
    assert render_sqa(d, include_gaps=True).sections == []


def test_json_shape():
    out = json.loads(to_sqa_json(D))
    assert set(out) == {"sections"}
    assert set(out["sections"][0]) == {"title", "text", "citations"}
    assert set(out["sections"][0]["citations"][0]) == {"id", "title", "snippets"}


def test_validates_against_official_astabench_schema():
    """Runs only if astabench is installed (pip install astabench)."""
    sqa = pytest.importorskip("astabench.types.sqa")
    model = getattr(sqa, "SQAResponse", None) or getattr(sqa, "SQAResponseWithTable")
    model.model_validate(json.loads(to_sqa_json(D)))
