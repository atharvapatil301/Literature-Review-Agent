"""Offline tests for the ScholarQA-CS2 answer solver's pure parts."""

import asyncio
import json

import pytest

from litreview.pipeline.bench import parse_variant, run_answer, run_find_papers
from litreview.schemas import CandidatePaper, SubQuestion
from tests.checker.mock_data import make_mock_draft


class FakeGraph:
    def __init__(self, out):
        self.out = out
        self.state = None

    def invoke(self, state):
        self.state = state
        return self.out


def test_parse_variant():
    assert parse_variant("multi_kg") is True
    assert parse_variant("multi_nokg") is False
    with pytest.raises(NotImplementedError):
        parse_variant("single_kg")
    with pytest.raises(ValueError):
        parse_variant("multi")


def test_run_answer_returns_sqa_json_and_log_metadata():
    graph = FakeGraph({
        "draft": make_mock_draft(),
        "candidates": [CandidatePaper(corpus_id="1", title="P", sq_ids=["SQ1"])],
        "budget_used": {"tokens": 5, "tool_calls": 2},
        "date_filter_counts": {"kept": 1, "dropped": 0, "unknown": 0},
    })

    completion, metadata = asyncio.run(
        run_answer(graph, query="q", query_id="case_1", insertion_date="2025-05")
    )

    assert json.loads(completion)["sections"][0]["title"] == "Retrieval quality"
    assert metadata["budget_used"] == {"tokens": 5, "tool_calls": 2}
    assert metadata["candidates"][0]["corpus_id"] == "1"
    assert metadata["date_filter_counts"]["kept"] == 1
    assert graph.state == {"query_id": "case_1", "query": "q", "insertion_date": "2025-05"}


def test_run_answer_without_a_draft_raises():
    with pytest.raises(RuntimeError):
        asyncio.run(run_answer(FakeGraph({}), query="q", query_id="case_1"))


class FakeS2:
    def __init__(self, dates):
        self._dates = dates
        self.calls = 0
        self.cache_stats = {"hits": 0, "misses": 0}

    def dates(self, ids):
        self.calls += 1
        return self._dates


def test_run_find_papers_builds_the_envelope_and_sums_the_budget():
    def planner(state):
        return {
            "sub_questions": [SubQuestion(sq_id="SQ1", text="q")],
            "budget_used": {"tokens": 10, "tool_calls": 0},
        }

    def kg(state):
        return {
            "candidates": [
                CandidatePaper(corpus_id="1", title="T", abstract="A", sq_ids=["SQ1"]),
                CandidatePaper(corpus_id="2", title="T2", abstract="A2", sq_ids=["SQ1"]),
            ],
            "budget_used": {"tokens": 20, "tool_calls": 3},
        }

    s2 = FakeS2({"1": "2024-01-01", "2": "2025-06-01"})
    out, metadata = asyncio.run(
        run_find_papers(
            planner, kg, s2, query="q", query_id="case_1",
            insertion_date="2025-06", depth=5,
        )
    )

    assert [r["paper_id"] for r in json.loads(out)["output"]["results"]] == ["1"]
    assert metadata["budget_used"] == {"tokens": 30, "tool_calls": 3}
    assert metadata["date_filter_counts"]["dropped"] == 1
    assert metadata["candidates"][0]["corpus_id"] == "1"


def test_run_find_papers_skips_the_date_lookup_without_a_cutoff():
    s2 = FakeS2({})
    out, _ = asyncio.run(run_find_papers(
        lambda state: {},
        lambda state: {"candidates": [CandidatePaper(corpus_id="1", title="T", sq_ids=["SQ1"])]},
        s2,
        query="q",
        query_id="case_1",
    ))

    assert s2.calls == 0
    assert json.loads(out)["output"]["results"][0]["paper_id"] == "1"


def test_solver_file_loads_the_way_inspect_loads_it():
    """Inspect imports a --solver path as a top-level module, so relative imports fail."""
    pytest.importorskip("inspect_ai")
    from pathlib import Path

    from inspect_ai._util.module import load_module

    path = Path(__file__).resolve().parents[2] / "src/litreview/pipeline/bench.py"
    module = load_module(path)

    assert getattr(module.answer, "name", None) or module.answer
