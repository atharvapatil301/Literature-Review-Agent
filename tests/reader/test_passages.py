from litreview.reader.passages import CHUNK_CHARS, body_text, chunk_paper, dedup_candidates
from litreview.schemas import CandidatePaper
from tests.reader.mock_data import make_candidates


def test_dedup_indexes_papers_and_sub_questions_in_rank_order():
    papers, sqs = dedup_candidates(make_candidates())
    assert list(papers) == ["1001", "1002", "1003"]
    assert sqs == {"1001": ["SQ1", "SQ2"], "1002": ["SQ2"], "1003": ["SQ1"]}
    assert papers["1001"].sections               # full text kept


def test_dedup_tolerates_a_repeated_paper():
    a = CandidatePaper(corpus_id="1", title="t", sq_ids=["SQ1"], score=0.9)          # no text
    b = make_candidates()[0].model_copy(update={"corpus_id": "1", "sq_ids": ["SQ2", "SQ1"], "score": 0.1})
    papers, sqs = dedup_candidates([a, b])
    assert len(papers) == 1 and sqs["1"] == ["SQ1", "SQ2"]
    assert papers["1"].score == 0.9 and papers["1"].sections    # first copy kept, text filled in


def test_chunk_offsets_point_into_body_text():
    for paper in dedup_candidates(make_candidates())[0].values():
        body = body_text(paper)
        passages = chunk_paper(paper)
        assert passages
        for p in passages:
            a, b = p.offsets
            assert body[a:b] == p.text
            assert len(p.text) <= CHUNK_CHARS
            assert p.title == paper.title and p.corpus_id == paper.corpus_id


def test_chunks_cover_every_section_end_to_end():
    paper = make_candidates()[0]
    passages = chunk_paper(paper)
    for sec in paper.sections:
        mine = [p for p in passages if p.section == sec.heading]
        assert mine[0].offsets[0] == sec.start
        assert mine[-1].offsets[1] == sec.end
        for x, y in zip(mine, mine[1:]):           # contiguous or overlapping, never a gap
            assert y.offsets[0] <= x.offsets[1] + 1


def test_long_sentence_is_split_at_words():
    text = "word " * 600
    paper = CandidatePaper(corpus_id="9", title="t", sq_ids=["SQ1"],
                           sections=[{"heading": "1", "text": text, "start": 0, "end": len(text)}])
    passages = chunk_paper(paper, size=200, overlap=0)
    assert len(passages) > 5 and all(len(p.text) <= 200 for p in passages)


def test_abstract_only_paper_gives_one_passage():
    p = CandidatePaper(corpus_id="7", title="t", abstract="An abstract.", sq_ids=["SQ1"])
    (only,) = chunk_paper(p)
    assert only.section == "Abstract" and only.text == "An abstract."
    assert chunk_paper(CandidatePaper(corpus_id="8", title="t", sq_ids=["SQ1"])) == []
