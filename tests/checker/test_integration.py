"""Checker wired to the team's real Writer through PipelineState: draft mode, the
checker, the Writer's revise mode (stub generator: deletes every flagged claim), and
the checker again."""

import pytest

from litreview.checker.checker import CitationChecker
from litreview.checker.graph import build_demo_graph, make_checker_node, route_after_check
from litreview.checker.metrics import metrics_from_state
from litreview.writer import should_revise
from litreview.writer.graph import build_writer_graph, make_writer_node
from litreview.writer.stub_generator import stub_generator

from tests.checker.fakes import ScriptedVerifier
from tests.writer.mock_data import EVIDENCE, QUERY, QUERY_ID, SUB_QUESTIONS

PIPELINE_INPUT = {"query_id": QUERY_ID, "query": QUERY, "sub_questions": SUB_QUESTIONS, "evidence": EVIDENCE}


def judge_paper_101_unsupported():
    # The stub writes "<title> reports relevant findings." -- flag the claim about Paper 101.
    return ScriptedVerifier(lambda claim, spans: "unsupported" if "101" in claim else "supported")


def run_pipeline():
    verifier = judge_paper_101_unsupported()
    writer_node = make_writer_node(build_writer_graph(stub_generator))
    final = build_demo_graph(CitationChecker(verifier), writer_node).invoke(dict(PIPELINE_INPUT))
    return final, verifier


def test_writer_checker_loop_end_to_end():
    final, verifier = run_pipeline()
    d0, d1 = final["draft_history"]
    r0, r1 = final["check_history"]
    assert (d0.revision, d1.revision) == (0, 1) and (r0.revision, r1.revision) == (0, 1)
    assert final["revision_count"] == 1
    assert [r.label for r in r0.check_results] == ["unsupported", "supported"]
    assert d1.revision_report.flagged == ["C1"] and d1.revision_report.deleted == ["C1"]
    assert [(r.claim_id, r.label) for r in r1.check_results] == [("C2", "supported")]
    assert len(verifier.calls) == 3  # 2 claims in round 0, 1 in round 1


def test_unflagged_claims_keep_their_ids_after_revision():
    final, _ = run_pipeline()
    d0, d1 = final["draft_history"]
    survivor = d0.all_claims()[1]
    assert [(c.claim_id, c.text) for c in d1.all_claims()] == [(survivor.claim_id, survivor.text)]


def test_budget_used_sums_writer_and_checker():
    final, _ = run_pipeline()
    writer_tokens = sum(d.usage.total_tokens for d in final["draft_history"])
    checker_tokens = sum(r.usage.total_tokens for r in final["check_history"])
    assert final["budget_used"]["tokens"] == writer_tokens + checker_tokens
    assert final["budget_used"]["tool_calls"] == 3


def test_round0_metrics_from_state():
    final, _ = run_pipeline()
    m = metrics_from_state(final)
    assert m.n_factual_claims == 2 and m.citation_recall == pytest.approx(0.5)


@pytest.mark.parametrize("flag_101", [True, False])
def test_route_after_check_agrees_with_writer_should_revise(flag_101):
    """The pipeline sketch in DOCUMENTATION.md routes with the Writer's should_revise;
    with default revise labels both routers must make the same choice in every round."""
    verifier = ScriptedVerifier(lambda c, s: "unsupported" if flag_101 and "101" in c else "supported")
    writer = make_writer_node(build_writer_graph(stub_generator))
    checker = make_checker_node(CitationChecker(verifier))
    state = dict(PIPELINE_INPUT, check_history=[])
    decisions = []
    for _ in range(2):  # round 0, then at most one revision round
        state["draft"] = writer(state).get("draft", state.get("draft"))
        c = checker(state)
        state.update(check_report=c["check_report"], revision_count=c["revision_count"],
                     check_history=state["check_history"] + c["check_history"])
        mine, theirs = route_after_check(state), ("revise" if should_revise(state) else "done")
        assert mine == theirs
        decisions.append(mine)
        if mine == "done":
            break
    assert decisions == (["revise", "done"] if flag_101 else ["done"])
