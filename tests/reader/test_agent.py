import re

from litreview.reader import build_reader_graph, make_reader_node, run_reader
from litreview.reader.prompts import SubQuestionVerdict, SufficiencyReport
from litreview.reader.retrieval import Retriever
from tests.reader.fakes import FakeEmbedder, FakeReaderLLM, FakeReranker
from tests.reader.mock_data import QUERY, SUB_QUESTIONS, make_candidates


def retriever():
    return Retriever(embedder=FakeEmbedder(), reranker=FakeReranker())


def run(llm=None, sub_questions=SUB_QUESTIONS, **kw):
    graph = build_reader_graph(llm, retriever(), **{"k": 3, **kw})
    return run_reader(graph, QUERY, make_candidates(), sub_questions, "q1")


def test_pipeline_without_llm():
    out = run()
    dedup = out["trace"][0]
    assert dedup["duplicates_removed"] == 0 and dedup["papers"] == 3   # KG agent already merged them
    assert {p.corpus_id for p in out["ranked_papers"]} == {"1001", "1002", "1003"}
    assert [p.rank for p in out["ranked_papers"]] == [1, 2, 3]
    assert out["ranked_papers"][-1].corpus_id == "1003"          # the cooking paper sinks
    rag = next(p for p in out["ranked_papers"] if p.corpus_id == "1001")
    assert rag.sq_ids == ["SQ1", "SQ2"]
    for e in out["evidence"]:
        assert e.sq_id in {"SQ1", "SQ2"} and e.title
    # SQ2's spans come only from papers retrieved for SQ2
    assert {e.corpus_id for e in out["evidence"] if e.sq_id == "SQ2"} <= {"1001", "1002"}
    # 2 get_evidence calls (one per SQ) + 2 for ranking; no LLM
    assert out["tool_calls"] == 4 and out["llm_calls"] == 0 and out["tokens"] == 0


def test_evidence_follows_paper_rank():
    out = run()
    rank = {p.corpus_id: p.rank for p in out["ranked_papers"]}
    ranks = [rank[e.corpus_id] for e in out["evidence"]]
    assert ranks == sorted(ranks)
    assert sum(p.n_spans for p in out["ranked_papers"]) == len(out["evidence"])


def test_no_sub_questions_falls_back_to_sq0():
    out = run(sub_questions=[])
    assert out["evidence"] and {e.sq_id for e in out["evidence"]} == {"SQ0"}


def _ids(text, sq):
    block = re.search(rf"## {sq}:.*?(?=\n## |\Z)", text, re.S).group(0)
    return re.findall(r"\[(P\d+)\]", block)


def test_sufficiency_loop_drops_and_searches_again():
    def round1(text):   # SQ1 fine; SQ2 insufficient, first passage off topic
        return SufficiencyReport(verdicts=[
            SubQuestionVerdict(sq_id="SQ1", sufficient=True),
            SubQuestionVerdict(sq_id="SQ2", sufficient=False, off_topic=_ids(text, "SQ2")[:1],
                               rewrites=["NLI entailment of generated claims"]),
        ])

    def round2(text):
        assert "## SQ1" not in text                               # only the pending SQ is re-checked
        return SufficiencyReport(verdicts=[SubQuestionVerdict(sq_id="SQ2", sufficient=True)])

    llm = FakeReaderLLM([round1, round2])
    out = run(llm)
    steps = [t["step"] for t in out["trace"]]
    assert steps == ["dedup", "retrieve", "judge", "retrieve", "judge", "rank"]
    second = out["trace"][3]
    assert second["stronger"] and second["per_sq"][0]["rewrites"] == ["NLI entailment of generated claims"]
    assert out["llm_calls"] == 2 and out["tokens"] == 240
    assert out["tool_calls"] == 2 + 1 + 2


def test_off_topic_spans_never_reach_the_writer():
    dropped = {}

    def judge(text):
        # drop every passage from the acknowledgements section
        block_ids = re.findall(r"\[(P\d+)\] [^|]+\| Acknowledgements", text)
        dropped["ids"] = block_ids
        return SufficiencyReport(verdicts=[
            SubQuestionVerdict(sq_id=s, sufficient=True, off_topic=block_ids) for s in ("SQ1", "SQ2")])

    out = run(FakeReaderLLM([judge]), k=10, max_per_paper=10)
    assert dropped["ids"]                                         # there was something to drop
    assert all(e.section != "Acknowledgements" for e in out["evidence"])


def test_round_cap_stops_the_loop():
    never = lambda text: SufficiencyReport(verdicts=[  # noqa: E731
        SubQuestionVerdict(sq_id=s, sufficient=False, rewrites=["more"]) for s in ("SQ1", "SQ2")])
    out = run(FakeReaderLLM([never]), max_rounds=3)
    assert [t["step"] for t in out["trace"]].count("retrieve") == 3
    assert out["evidence"]                                        # keeps what it has


def test_unparseable_judge_keeps_everything():
    out_ok = run()
    out = run(FakeReaderLLM([lambda text: None]))
    assert out["trace"][2].get("error")
    assert len(out["evidence"]) == len(out_ok["evidence"])
    assert out["llm_calls"] == 2                                  # tried twice


def test_pipeline_node_writes_shared_keys():
    node = make_reader_node(build_reader_graph(None, retriever()))
    update = node({"query_id": "q1", "query": QUERY, "sub_questions": SUB_QUESTIONS,
                   "candidates": make_candidates()})
    assert set(update) == {"evidence", "read_papers", "budget_used"}
    assert update["budget_used"] == {"tokens": 0, "tool_calls": 4}
    assert len(update["read_papers"]) == 3


def test_cap_per_paper_keeps_order_and_limit():
    from litreview.reader.agent import cap_per_paper
    from litreview.schemas import Passage

    def p(cid, i):
        return Passage(corpus_id=cid, title="t", text="x", offsets=(i, i + 1), score=1 - i / 10)

    ranked = [p("A", 0), p("A", 1), p("A", 2), p("B", 3), p("A", 4), p("C", 5)]
    out = cap_per_paper(ranked, k=4, cap=2)
    assert [(x.corpus_id, x.offsets[0]) for x in out] == [("A", 0), ("A", 1), ("B", 3), ("C", 5)]


def test_no_paper_fills_a_sub_question():
    out = run(k=5)                            # default cap: MAX_PER_PAPER = 3
    for sq in ("SQ1", "SQ2"):
        per = {}
        for e in out["evidence"]:
            if e.sq_id == sq:
                per[e.corpus_id] = per.get(e.corpus_id, 0) + 1
        assert per and max(per.values()) <= 3
