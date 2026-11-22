from litreview.writer.packer import format_evidence_block, pack_evidence
from litreview.schemas import SubQuestion

from tests.writer.mock_data import EVIDENCE, SUB_QUESTIONS, span


def test_duplicates_and_contained_spans_removed():
    packed = pack_evidence(SUB_QUESTIONS, EVIDENCE)
    assert packed.dropped_duplicates == 2
    assert len(packed.spans) == 4


def test_sub_question_tags_merged_on_duplicate():
    packed = pack_evidence(SUB_QUESTIONS, EVIDENCE)
    first = packed.spans[0]
    assert first.corpus_id == "101"
    assert first.sq_ids == ["SQ1", "SQ2"]


def test_eids_sequential_and_grouped_by_sub_question():
    packed = pack_evidence(SUB_QUESTIONS, EVIDENCE)
    assert [s.eid for s in packed.spans] == ["E1", "E2", "E3", "E4"]
    assert [s.sq_ids[0] for s in packed.spans] == ["SQ1", "SQ1", "SQ2", "SQ2"]


def test_packing_is_deterministic():
    a = pack_evidence(SUB_QUESTIONS, EVIDENCE)
    b = pack_evidence(SUB_QUESTIONS, EVIDENCE)
    assert a.model_dump() == b.model_dump()


def test_empty_sub_question_reported_as_gap():
    packed = pack_evidence(SUB_QUESTIONS, EVIDENCE)
    assert packed.gaps == ["SQ3"]


def test_longer_span_replaces_contained_one():
    ev = [span("9", "SQ1", "short inner text", (10, 20)),
          span("9", "SQ1", "a much longer outer passage with short inner text inside", (0, 50))]
    packed = pack_evidence(SUB_QUESTIONS[:1], ev)
    assert len(packed.spans) == 1
    assert packed.spans[0].offsets == (0, 50)


def test_budget_round_robin_does_not_starve_a_sub_question():
    sqs = [SubQuestion(sq_id="A", text="a"), SubQuestion(sq_id="B", text="b")]
    long = "x " * 400  # ~200 tokens each
    ev = [span(f"a{i}", "A", long + str(i), (0, 800)) for i in range(5)]
    ev.append(span("b0", "B", long + "b", (0, 800)))
    packed = pack_evidence(sqs, ev, max_tokens=450)  # room for about two spans
    primaries = [s.sq_ids[0] for s in packed.spans]
    assert "A" in primaries and "B" in primaries
    assert packed.dropped_for_budget == 4


def test_evidence_block_lists_ids_and_gaps():
    packed = pack_evidence(SUB_QUESTIONS, EVIDENCE)
    block = format_evidence_block(packed, SUB_QUESTIONS)
    assert "[E1] Paper 101 (Results) [also relevant to: SQ2]" in block
    assert "## SQ3:" in block
    assert "(no evidence retrieved for this sub-question)" in block
