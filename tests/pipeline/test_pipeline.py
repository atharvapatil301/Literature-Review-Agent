"""Offline tests for the pipeline graph and its date filter."""

from litreview.pipeline import build_pipeline, drop_after_cutoff
from litreview.schemas import CandidatePaper, CheckReport, SubQuestion
from tests.checker.mock_data import make_mock_draft


def candidate(corpus_id: str) -> CandidatePaper:
    return CandidatePaper(corpus_id=corpus_id, title=f"Paper {corpus_id}", sq_ids=["SQ1"])


class FakeS2:
    def __init__(self, dates: dict):
        self._dates = dates
        self.calls: list[list[str]] = []

    def dates(self, ids):
        self.calls.append(list(ids))
        return self._dates


def nodes(*, candidates, reader=None, writer=None, checker=None):
    """The four stubs a graph test needs; each test overrides what it inspects."""
    return dict(
        planner_node=lambda s: {"sub_questions": [SubQuestion(sq_id="SQ1", text="q")]},
        kg_node=lambda s: {"candidates": candidates},
        reader_node=reader or (lambda s: {"evidence": [], "read_papers": []}),
        writer_node=writer or (lambda s: {"draft": make_mock_draft(), "draft_history": [make_mock_draft()]}),
        checker_node=checker or (lambda s: {}),
    )


def test_drop_after_cutoff_keeps_undated_and_drops_the_cutoff_period():
    cands = [candidate("1"), candidate("2"), candidate("3")]
    kept, counts = drop_after_cutoff(
        cands, {"1": "2025-04-30", "2": "2025-05-01"}, "2025-05"
    )
    assert [c.corpus_id for c in kept] == ["1", "3"]
    assert counts == {"kept": 2, "dropped": 1, "unknown": 1}

    kept, counts = drop_after_cutoff([candidate("1")], {"1": "2025-05-31"}, "2025-06-01")
    assert counts == {"kept": 1, "dropped": 0, "unknown": 0}


def test_pipeline_filters_before_the_reader():
    seen = {}
    s2 = FakeS2({"1": "2024-01-01", "2": "2025-05-01"})

    def reader(state):
        seen["candidates"] = [c.corpus_id for c in state["candidates"]]
        return {}

    g = build_pipeline(
        s2=s2, **nodes(candidates=[candidate("1"), candidate("2")], reader=reader)
    )
    out = g.invoke({"query_id": "q1", "query": "q", "insertion_date": "2025-05"})

    assert seen["candidates"] == ["1"]
    assert out["date_filter_counts"] == {"kept": 1, "dropped": 1, "unknown": 0}
    assert s2.calls == [["1", "2"]]
    assert out["draft"].query_id == "mock_checker_001"


def test_pipeline_without_a_cutoff_skips_the_s2_call():
    s2 = FakeS2({})
    g = build_pipeline(s2=s2, **nodes(candidates=[candidate("1")]))
    out = g.invoke({"query_id": "q1", "query": "q"})

    assert s2.calls == []
    assert out["date_filter_counts"] == {"kept": 1, "dropped": 0, "unknown": 0}


def test_pipeline_revises_once_then_stops():
    drafts, checks = [], []

    def writer(state):
        draft = make_mock_draft().model_copy(update={"revision": len(drafts)})
        drafts.append(draft)
        return {"draft": draft, "draft_history": [draft]}

    def checker(state):
        report = CheckReport(query_id="q1", revision=state["draft"].revision, check_results=[])
        grant = not checks
        checks.append(report)
        return {
            "check_report": report,
            "check_history": [report],
            "revision_count": 1,
        }

    g = build_pipeline(s2=FakeS2({}), **nodes(candidates=[candidate("1")], writer=writer, checker=checker))
    out = g.invoke({"query_id": "q1", "query": "q"})

    assert len(drafts) == 2
    assert out["draft"].revision == 1
    assert out["revision_count"] == 1
    assert len(out["check_history"]) == 2
