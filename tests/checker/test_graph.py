import pytest

from litreview.checker.checker import CitationChecker
from litreview.checker.graph import build_demo_graph, make_checker_node, route_after_check
from litreview.checker.verifier import OverlapVerifier

from tests.checker.mock_data import INTENDED_LABELS, make_mock_draft
from tests.checker.mock_writer import mock_writer_revise, noop_writer


class CountingChecker(CitationChecker):
    def __init__(self):
        super().__init__(OverlapVerifier())
        self.n = 0

    def check(self, draft):
        self.n += 1
        return super().check(draft)


def run(writer, draft=None, node_kwargs=None, **state):
    draft = draft or make_mock_draft()
    checker = CountingChecker()
    graph = build_demo_graph(checker, writer, start_with_writer=False, **(node_kwargs or {}))
    final = graph.invoke({"query_id": draft.query_id, "draft": draft, "draft_history": [draft], **state})
    return checker, final


def labels(report):
    return {r.claim_id: r.label for r in report.check_results}


def test_one_revision_then_done():
    checker, final = run(mock_writer_revise)
    assert checker.n == 2 and final["revision_count"] == 1
    assert len(final["check_history"]) == 2 and len(final["draft_history"]) == 2
    assert route_after_check(final) == "done"


def test_cap_holds_with_writer_that_changes_nothing():
    checker, final = run(noop_writer)
    assert checker.n == 2 and final["revision_count"] == 1


def test_cap_holds_when_writer_resets_revision_and_counter():
    def sneaky(state):
        d = state["draft"].model_copy(update={"revision": 0})
        return {"draft": d, "draft_history": [d], "revision_count": 0}

    checker, _ = run(sneaky)
    assert checker.n == 2


def test_round0_preserved():
    _, final = run(mock_writer_revise)
    r0, r1 = final["check_history"]
    assert labels(r0) == INTENDED_LABELS and r0.revision == 0
    assert labels(r1) == {"C1": "supported", "C3": "supported", "C6": "supported"} and r1.revision == 1
    assert final["check_report"] is r1
    assert final["draft_history"][0].revision == 0


def test_mock_writer_keeps_unflagged_claim_ids_and_text():
    _, final = run(mock_writer_revise)
    r0_draft, r1_draft = final["draft_history"]
    assert [c.claim_id for c in r1_draft.all_claims()] == ["C1", "C2", "C3", "C6"]
    assert r1_draft.all_claims()[0].text == r0_draft.all_claims()[0].text


def test_token_budget_reached_by_this_check_skips_revision():
    # 6 overlap-judge calls report 0 tokens, so a budget already at the limit blocks revision
    checker, final = run(mock_writer_revise, node_kwargs={"token_budget": 1000}, budget_used={"tokens": 1000})
    assert checker.n == 1 and final["revision_count"] == 0


def test_already_revised_draft_not_revised_again():
    checker, _ = run(mock_writer_revise, draft=make_mock_draft().model_copy(update={"revision": 1}))
    assert checker.n == 1


def test_budget_used_reports_tokens_and_judge_calls():
    node = make_checker_node(CitationChecker(OverlapVerifier()))
    update = node({"draft": make_mock_draft()})
    assert set(update) == {"check_report", "check_history", "revision_count", "budget_used"}
    assert update["budget_used"]["tool_calls"] == update["check_report"].judge_calls == 6
    assert update["revision_count"] == 1


@pytest.mark.parametrize("state, expected", [
    ({"check_history": [1], "revision_count": 1}, "revise"),
    ({"check_history": [1, 2], "revision_count": 1}, "done"),
    ({"check_history": [1], "revision_count": 0}, "done"),
    ({}, "done"),
])
def test_route_after_check(state, expected):
    assert route_after_check(state) == expected
