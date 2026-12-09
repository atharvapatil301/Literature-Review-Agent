import pytest

import claims
import config

SECTION_TYPES = ["abstract", "introduction", "method", "experiment", "conclusion"]
CUE_SENTENCES = {
    "contribution": "We propose a novel attention model for graphs.",
    "finding": "Results show that the model outperforms all baselines.",
    "limitation": "A limitation of this approach is its memory cost.",
    "future_work": "In future work we plan to extend it to video.",
}
ALLOWED = {
    "contribution": {"abstract", "introduction"},
    "finding": {"abstract", "experiment", "conclusion"},
    "limitation": {"experiment", "conclusion"},
    "future_work": {"conclusion"},
}


@pytest.mark.parametrize("claim_type", list(CUE_SENTENCES))
@pytest.mark.parametrize("section_type", SECTION_TYPES)
def test_cues_fire_only_in_their_sections(claim_type, section_type):
    found = claim_type in claims.claim_candidates(CUE_SENTENCES[claim_type], section_type)
    assert found is (section_type in ALLOWED[claim_type])


def test_sentence_without_cue_has_no_candidates():
    assert claims.claim_candidates("The cat sat on the mat.", "conclusion") == []


def test_one_sentence_can_match_two_types():
    s = "We propose X, which outperforms Y."
    assert sorted(claims.claim_candidates(s, "abstract")) == ["contribution", "finding"]


class FakeNLI:
    """Entailment (column 1) is looked up per hypothesis; the other columns are decoys."""

    def __init__(self, entail_by_type):
        self.by_hypothesis = {config.HYPOTHESES[t]: p for t, p in entail_by_type.items()}
        self.calls = []

    def predict(self, pairs, apply_softmax, batch_size):
        assert apply_softmax
        self.calls.append(pairs)
        return [[0.99, self.by_hypothesis[h], 0.98] for _, h in pairs]


@pytest.mark.parametrize("score, kept", [(0.69, False), (0.70, True), (0.71, True)])
def test_threshold_boundary(score, kept):
    out = claims.classify_claims(FakeNLI({"finding": score}), [("s", ["finding"])], batch_size=64)
    assert out == ([("finding", score)] if kept else [None])


def test_argmax_type_wins_and_only_entailment_column_counts():
    nli = FakeNLI({"contribution": 0.75, "finding": 0.9})
    assert claims.classify_claims(nli, [("s", ["finding", "contribution"])], batch_size=64) == [("finding", 0.9)]
    assert claims.classify_claims(nli, [("s", ["contribution", "finding"])], batch_size=64) == [("finding", 0.9)]


def test_one_predict_call_for_many_sentences():
    nli = FakeNLI({"finding": 0.8, "limitation": 0.2})
    out = claims.classify_claims(nli, [("a", ["finding"]), ("b", ["limitation"]), ("c", ["finding"])], batch_size=64)
    assert out == [("finding", 0.8), None, ("finding", 0.8)]
    assert len(nli.calls) == 1


def test_no_items_means_no_model_call():
    nli = FakeNLI({})
    assert claims.classify_claims(nli, [], batch_size=64) == []
    assert nli.calls == []


def test_scores_stay_aligned_when_sentences_have_several_types():
    nli = FakeNLI({"contribution": 0.75, "finding": 0.9, "limitation": 0.8})
    items = [("a", ["contribution", "finding"]), ("b", ["limitation"])]
    assert claims.classify_claims(nli, items, batch_size=64) == [("finding", 0.9), ("limitation", 0.8)]


def test_space_limitations_is_not_a_limitation_claim():
    assert claims.claim_candidates("The curves are not plotted due to space limitations.", "experiment") == []
    assert claims.claim_candidates("A limitation of this approach is its memory cost.", "experiment") == ["limitation"]
