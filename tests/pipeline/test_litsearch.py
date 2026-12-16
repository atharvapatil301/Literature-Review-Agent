"""Offline tests for the LitSearch task's scorer and sample mapping."""

import json

import pytest

from litreview.pipeline.litsearch import CORPUS_IDS, recalls, to_sample


def envelope(*ids):
    return json.dumps({
        "output": {"results": [
            {"paper_id": str(i), "markdown_evidence": "x"} for i in ids
        ]}
    })


def test_recalls_drops_ids_outside_the_corpus():
    out = recalls(envelope(1, 999, 2), gold=["2"], corpus={"1", "2"})

    assert out == {"recall_at_5": 1.0, "recall_at_20": 1.0}


def test_recalls_respects_the_rank_cutoffs():
    out = recalls(envelope(1, 2, 3, 4, 5, 6), gold=["6"], corpus={str(i) for i in range(1, 7)})

    assert out == {"recall_at_5": 0.0, "recall_at_20": 1.0}


def test_invalid_answers_score_zero():
    zero = {"recall_at_5": 0.0, "recall_at_20": 0.0}

    assert recalls("not json", ["1"], {"1"}) == zero
    assert recalls(envelope(1), [], {"1"}) == zero


def test_to_sample_maps_the_dataset_fields():
    sample = to_sample({
        "query": "q",
        "corpusids": [5],
        "specificity": 1,
        "query_set": "manual_icl",
    })

    assert sample.input == "q"
    assert sample.target == ["5"]
    assert sample.metadata == {"raw_query": "q", "specificity": 1, "query_set": "manual_icl"}


def test_corpus_file_has_every_corpus_paper():
    if not CORPUS_IDS.exists():
        pytest.skip("data/litsearch_corpus_ids.txt is not built in this checkout")
    assert len(CORPUS_IDS.read_text().split()) == 64183
