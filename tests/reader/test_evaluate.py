from litreview.reader.evaluate import (
    RelevanceJudge, candidates_for, load_evalset, load_papers, reciprocal_rank, score_query,
    sub_questions_of,
)
from litreview.reader.passages import body_text, dedup_candidates
from litreview.schemas import EvidenceSpan, RankedPaper
from tests.reader.fakes import FakeJudgeLLM


def span(cid, text="x", a=0):
    return EvidenceSpan(corpus_id=cid, title="t", text=text, offsets=(a, a + len(text)), sq_id="SQ1")


def paper(cid, rank):
    return RankedPaper(corpus_id=cid, title="t", rank=rank, score=0.0, sq_ids=["SQ1"])


def test_reciprocal_rank():
    assert reciprocal_rank([False, True, True]) == 0.5
    assert reciprocal_rank([False, False]) == 0.0
    assert reciprocal_rank([]) == 0.0


def test_score_query():
    ev = [span("A"), span("A", a=5), span("B"), span("C")]
    labels = ["irrelevant", "relevant", "partial", "irrelevant"]
    ranked = [paper("C", 1), paper("A", 2), paper("B", 3), paper("D", 4)]
    s = score_query("q", ev, labels, ranked, {"tokens": 10, "tool_calls": 3, "seconds": 1.5})
    assert s.precision == 0.25 and s.precision_soft == 0.5
    assert s.mrr == 0.5                       # first relevant span is 2nd
    assert s.paper_mrr == 0.5                 # A (rank 2) is the first paper with a relevant span
    assert abs(s.paper_p3 - 1 / 3) < 1e-9
    assert s.tokens == 10 and s.tool_calls == 3


def test_score_query_empty():
    s = score_query("q", [], [], [], {})
    assert s.precision is None and s.mrr == 0.0 and s.paper_p3 is None


def test_judge_caches_labels(tmp_path):
    cache = tmp_path / "judge.json"
    j = RelevanceJudge(FakeJudgeLLM(), cache_path=str(cache), batch=2)
    q = "retrieval reduces hallucination"
    spans = [span("A", "retrieval reduces hallucination a lot"), span("B", "pasta recipes"),
             span("C", "hallucination is common")]
    labels = j.label(q, spans + spans[:1])
    assert [l["label"] for l in labels] == ["relevant", "irrelevant", "partial", "relevant"]
    assert j.calls == 2                       # 3 distinct spans, batches of 2
    j2 = RelevanceJudge(FakeJudgeLLM(), cache_path=str(cache))
    assert j2.label(q, spans) == labels[:3] and j2.calls == 0


# ---------------------------------------------------------------- fixtures

def test_fixture_papers_are_well_formed():
    papers = load_papers()
    assert len(papers) == 10
    for cid, p in papers.items():
        assert cid.isdigit() and p["title"] and p["abstract"]
        assert len(p["sections"]) >= 5
        pos = 0
        for s in p["sections"]:
            assert s["start"] == pos and s["end"] == pos + len(s["text"])
            pos = s["end"] + 2


def test_evalset_uses_every_paper_with_duplicates():
    papers, items = load_papers(), load_evalset()
    used = set()
    for item in items:
        cands = candidates_for(item, papers)
        sq_ids = {sq.sq_id for sq in sub_questions_of(item)}
        assert {c.sq_id for c in cands} == sq_ids
        merged, sqs = dedup_candidates(cands)
        assert len(merged) < len(cands)           # every query has a cross-SQ duplicate
        for c in merged.values():
            assert body_text(c)
        used |= set(merged)
    assert used == set(papers)
