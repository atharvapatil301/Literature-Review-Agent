import pytest

from litreview.reader.passages import body_text, dedup_candidates
from litreview.reader.retrieval import Retriever, bm25_ranking, get_evidence, rrf
from tests.reader.fakes import FakeEmbedder, FakeReranker
from tests.reader.mock_data import make_candidates


def papers():
    return list(dedup_candidates(make_candidates())[0].values())


def retriever():
    return Retriever(embedder=FakeEmbedder(), reranker=FakeReranker())


def test_rrf_sums_reciprocal_ranks():
    fused = dict(rrf([["a", "b", "c"], ["b", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert [x for x, _ in rrf([["a", "b", "c"], ["b", "a"]])][-1] == "c"


def test_bm25_prefers_matching_words():
    docs = ["pasta recipes and cooking", "retrieval reduces hallucination", "unrelated text"]
    assert bm25_ranking("hallucination retrieval", docs)[0] == 1


@pytest.mark.parametrize("strategy", ["lexical", "dense", "hybrid", "hybrid+rerank"])
def test_get_evidence_returns_valid_passages(strategy):
    ps = papers()
    bodies = {p.corpus_id: body_text(p) for p in ps}
    out = get_evidence("retrieval reduces hallucination", ps, k=4, strategy=strategy, retriever=retriever())
    assert 0 < len(out) <= 4
    for p in out:
        assert bodies[p.corpus_id][p.offsets[0]:p.offsets[1]] == p.text
    assert out[0].corpus_id != "1003"           # the cooking paper never wins
    assert [p.score for p in out] == sorted((p.score for p in out), reverse=True)


def test_lexical_needs_no_backends():
    r = Retriever(embedder=None, reranker=None)
    out = get_evidence("hallucination", papers(), k=2, strategy="lexical", retriever=r)
    assert len(out) == 2 and r.calls == {"embed": 0, "rerank": 0}


def test_reranker_reads_original_query_and_pool():
    rr = FakeReranker()
    r = Retriever(embedder=FakeEmbedder(), reranker=rr)
    get_evidence("hallucination", papers(), k=3, pool=6, strategy="hybrid+rerank",
                 extra_queries=["factual errors", "unsupported claims"], retriever=r)
    (query, n_docs, top_n), = rr.calls
    assert query == "hallucination" and n_docs == 6 and top_n == 3


def test_extra_queries_add_rankings():
    emb = FakeEmbedder()
    r = Retriever(embedder=emb, reranker=FakeReranker())
    get_evidence("hallucination", papers(), strategy="dense", extra_queries=["recipes"], retriever=r)
    assert len(emb.calls) == 2                  # one embedding call per query


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        get_evidence("x", papers(), strategy="magic", retriever=retriever())


def test_embeddings_are_cached():
    emb = FakeEmbedder()
    r = Retriever(embedder=emb, reranker=FakeReranker())
    get_evidence("hallucination", papers(), strategy="dense", retriever=r)
    get_evidence("hallucination", papers(), strategy="dense", retriever=r)
    assert len(emb.calls) == 1


def test_fair_pool_gives_each_group_a_share():
    from litreview.reader.retrieval import fair_pool

    ranked = list(range(10))
    groups = ["A"] * 8 + ["B", "C"]          # A dominates the ranking
    pool = fair_pool(ranked, groups, size=6)
    assert {groups[i] for i in pool} == {"A", "B", "C"}
    assert pool == sorted(pool)              # original order kept
    assert len(pool) == 6                    # leftover slots filled from A


def test_rerank_pool_contains_every_paper():

    class Spy(FakeReranker):
        def rerank(self, query, documents, top_n):
            self.docs = documents
            return super().rerank(query, documents, top_n)

    spy = Spy()
    r = Retriever(embedder=FakeEmbedder(), reranker=spy)
    get_evidence("retrieval hallucination", papers(), k=3, pool=6, retriever=r)
    titles = {d.split("\n")[0] for d in spy.docs}
    assert len(titles) == 3                  # all three papers reach the reranker
