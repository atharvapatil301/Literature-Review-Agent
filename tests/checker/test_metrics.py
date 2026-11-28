import pytest

from litreview.checker.checker import CitationChecker
from litreview.checker.metrics import aggregate, cohen_kappa, compute_query_metrics, confusion_matrix
from litreview.checker.verifier import OverlapVerifier
from litreview.schemas import CheckReport, Draft, Usage, ValidationReport

from tests.checker.mock_data import make_mock_draft


def test_kappa_hand_computed():
    # po = 0.75; pe = 0.5*0.25 + 0.5*0.75 = 0.5 -> kappa = 0.5
    assert cohen_kappa(list("aabb"), list("abbb")) == pytest.approx(0.5)


def test_kappa_three_way_known_value():
    a = ["s", "s", "p", "p", "u", "u", "s", "u", "p", "s"]
    b = ["s", "p", "p", "p", "u", "s", "s", "u", "u", "s"]
    # po = 0.7; both marginals s4 p3 u3 -> pe = 0.34
    assert cohen_kappa(a, b) == pytest.approx((0.7 - 0.34) / (1 - 0.34))


def test_kappa_edge_cases():
    assert cohen_kappa(list("abcab"), list("abcab")) == pytest.approx(1.0)
    assert cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)
    assert cohen_kappa(list("aaa"), list("aaa")) == 1.0
    assert cohen_kappa(list("ab"), list("ba")) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_confusion_matrix():
    labels = ["supported", "partial", "unsupported"]
    m = confusion_matrix(["supported", "partial", "partial"], ["supported", "supported", "unsupported"], labels)
    assert m == [[1, 0, 0], [1, 0, 1], [0, 0, 0]]


def test_mock_metrics():
    draft = make_mock_draft()
    m = compute_query_metrics(draft, CitationChecker(OverlapVerifier()).check(draft))
    assert m.citation_recall == pytest.approx(2 / 5)       # C1, C6 of C1, C3, C4, C5, C6
    assert m.citation_precision == pytest.approx(4 / 5)    # E1 s, E2 p, E3 u, E4 p, E5 p
    assert m.invalid_ref_rate == pytest.approx(1 / 6)      # Writer's raw-output rate
    assert m.n_uncited_claims == 1 and m.judge_errors == 0 and m.judge_calls == 6


def test_aggregate_skips_undefined_rates():
    draft = make_mock_draft()
    m1 = compute_query_metrics(draft, CitationChecker(OverlapVerifier()).check(draft))
    empty = Draft(query_id="q2", revision=0, sections=[], evidence={}, validation=ValidationReport(), usage=Usage())
    m2 = compute_query_metrics(empty, CheckReport(query_id="q2", revision=0, check_results=[]))
    agg = aggregate([m1, m2])
    assert agg["n_queries"] == 2
    assert agg["citation_recall"] == pytest.approx(0.4)
    assert agg["invalid_ref_rate_micro"] == pytest.approx(1 / 6)
    assert agg["n_factual_claims"] == 5
