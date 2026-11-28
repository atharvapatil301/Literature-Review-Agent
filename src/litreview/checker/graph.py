"""The Citation checker as a node of the team pipeline (litreview.state.PipelineState).

    g.add_node("citation_checker", make_checker_node(checker))
    g.add_edge("writer", "citation_checker")
    g.add_conditional_edges("citation_checker", route_after_check,
                            {"revise": "writer", "done": "final_answer"})

State keys
----------
Read:   draft, check_history, revision_count, budget_used
Write:  check_report    latest CheckReport (the Writer reads it in revise mode)
        check_history   [CheckReport], appended every round; [0] = round 0 (metrics)
        revision_count  +1 when a revision is granted
        budget_used     {"tokens": judge tokens, "tool_calls": judge calls}

Routing: route_after_check and the Writer's litreview.writer.should_revise make the
same choice with the default revise labels (tested in test_integration.py); use either.
route_after_check also respects token_budget.

Revision cap
------------
At most `max_revisions` (default 1) revisions, enforced here whatever the Writer
does: a revision is refused once any of revision_count, draft.revision or the
number of earlier check rounds reaches the cap.
"""

from typing import Callable, Literal, Optional

from ..schemas import Draft
from ..state import PipelineState
from .checker import CitationChecker

MAX_REVISIONS = 1


def make_checker_node(
    checker: CitationChecker,
    *,
    max_revisions: int = MAX_REVISIONS,
    token_budget: Optional[int] = None,
) -> Callable[[PipelineState], dict]:
    """Wrap a CitationChecker as a pipeline node.

    token_budget: per-query token limit. If budget_used["tokens"] (including this
    check) reaches it, no revision is requested. Round 0 is always checked, because
    the metrics need it. (A separate "budget_exhausted" state flag would be dropped by
    LangGraph, since it is not a PipelineState key, so the limit is passed here.)
    """

    def citation_checker_node(state: PipelineState) -> dict:
        draft = state["draft"]
        draft = draft if isinstance(draft, Draft) else Draft.model_validate(draft)
        report = checker.check(draft)

        earlier_rounds = len(state.get("check_history") or [])
        revision_count = state.get("revision_count", 0)
        tokens_used = (state.get("budget_used") or {}).get("tokens", 0) + report.usage.total_tokens
        exhausted = token_budget is not None and tokens_used >= token_budget
        already_revised = max(revision_count, draft.revision, earlier_rounds)
        grant = bool(report.flagged()) and not exhausted and already_revised < max_revisions

        return {
            "check_report": report,
            "check_history": [report],
            "revision_count": revision_count + int(grant),
            "budget_used": {"tokens": report.usage.total_tokens, "tool_calls": report.judge_calls},
        }

    return citation_checker_node


def route_after_check(state: PipelineState) -> Literal["revise", "done"]:
    """Conditional edge after the checker node.

    "revise" only if the checker granted a revision in the round that just ran:
    a grant raises revision_count to the number of check rounds so far.
    """
    rounds = len(state.get("check_history") or [])
    revision_count = state.get("revision_count", 0)
    granted_now = rounds > 0 and revision_count == rounds
    return "revise" if granted_now else "done"


def build_demo_graph(checker: CitationChecker, writer_node: Callable, *, start_with_writer: bool = True,
                     **node_kwargs):
    """Minimal pipeline for demos/tests: [writer ->] checker -> (revise -> writer -> checker) | END.

    writer_node: the real make_writer_node(...) or a stand-in with the same contract.
    With start_with_writer=False, pass the round-0 draft in the initial state
    as {"draft": d, "draft_history": [d]}.
    """
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(PipelineState)
    g.add_node("writer", writer_node)
    g.add_node("citation_checker", make_checker_node(checker, **node_kwargs))
    g.add_edge(START, "writer" if start_with_writer else "citation_checker")
    g.add_edge("writer", "citation_checker")
    g.add_conditional_edges("citation_checker", route_after_check, {"revise": "writer", "done": END})
    return g.compile()
