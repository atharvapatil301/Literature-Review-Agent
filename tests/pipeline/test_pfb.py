"""Offline tests for the PaperFindingBench adapter."""

import json

import pytest

from litreview.pipeline.pfb import to_pfb_output
from litreview.schemas import CandidatePaper


def paper(corpus_id, title="T", abstract="A"):
    return CandidatePaper(corpus_id=corpus_id, title=title, abstract=abstract, sq_ids=["SQ1"])


def test_output_preserves_order_dedups_and_caps_depth():
    out, counts = to_pfb_output(
        [paper("1"), paper("2"), paper("1"), paper("3")],
        {"1": "2024-05-02", "2": "2023-01-01", "3": None},
        depth=2,
    )

    assert [r["paper_id"] for r in out["output"]["results"]] == ["1", "2"]
    assert out["output"]["results"][0]["markdown_evidence"] == "T (2024). A"
    assert counts == {"kept": 3, "dropped": 0, "unknown": 0, "returned": 2}


def test_cutoff_runs_before_the_depth_cap():
    out, counts = to_pfb_output(
        [paper("1"), paper("2"), paper("3")],
        {"1": "2025-06-01", "2": "2024-01-01", "3": "2025-07-01"},
        insertion_date="2025-06",
        depth=10,
    )

    assert [r["paper_id"] for r in out["output"]["results"]] == ["2"]
    assert counts["dropped"] == 2
    assert counts["returned"] == 1


def test_evidence_without_a_year_or_abstract():
    out, _ = to_pfb_output([paper("1", title="T", abstract=None)], {"1": None})

    assert out["output"]["results"][0]["markdown_evidence"] == "T."


def test_output_validates_against_the_astabench_envelope():
    datamodel = pytest.importorskip("astabench.evals.paper_finder.datamodel")
    out, _ = to_pfb_output([paper("1")], {"1": "2024-01-01"})

    datamodel.ExpectedAgentOutput(**json.loads(json.dumps(out))["output"])
