"""The Writer as a LangGraph subgraph.

    START -> pack_evidence -> generate -> validate_citations -> END   (draft mode)
                                      \\-> apply_revision     -> END   (revise mode)

build_writer_graph() returns the compiled subgraph.
make_writer_node() wraps it as a single node for the team's pipeline graph.

The generator is injected, so the same graph runs with the stub or a real LLM,
and tests never need an API key.
"""

import logging
import time
from typing import Callable, Iterable

from langgraph.graph import END, START, StateGraph

from ..schemas import LLMRevision, SubQuestion, Usage
from ..state import PipelineState, WriterState
from .packer import pack_evidence
from .revision import (
    DEFAULT_REVISE_LABELS,
    MAX_REVISIONS,
    apply_revision,
    flagged_claim_ids,
)
from .validator import validate_draft

log = logging.getLogger(__name__)

Generator = Callable[[WriterState], tuple]


def build_writer_graph(
    generator: Generator,
    max_evidence_tokens: int = 12_000,
    revise_labels: Iterable[str] = DEFAULT_REVISE_LABELS,
):
    """max_evidence_tokens: the Writer's fixed evidence budget. Keep it identical
    across all four conditions. revise_labels: checker labels that trigger a
    revision (pending the team decision on 'partial')."""
    revise_labels = tuple(revise_labels)

    def pack_node(state: WriterState) -> dict:
        sub_questions = state.get("sub_questions") or [
            SubQuestion(sq_id="SQ0", text=state["query"])  # planner gave nothing
        ]
        # Deterministic: re-packing in revise mode gives the same E-IDs as round 0.
        packed = pack_evidence(sub_questions, state.get("evidence") or [],
                               max_tokens=max_evidence_tokens)
        update = {"packed": packed, "sub_questions": sub_questions}
        if state.get("mode") == "revise":
            prior, report = state.get("prior_draft"), state.get("check_report")
            if prior is None or report is None:
                raise ValueError("Revise mode needs prior_draft and check_report.")
            update["flagged_ids"] = flagged_claim_ids(prior, report, revise_labels)
        return update

    def generate_node(state: WriterState) -> dict:
        revising = state.get("mode") == "revise"
        if revising and not state.get("flagged_ids"):
            # nothing to fix: skip the LLM call entirely
            return {"llm_revision": LLMRevision(revisions=[]), "llm_usage": Usage()}
        start = time.perf_counter()
        output, usage = generator(state)
        usage.latency_s = round(time.perf_counter() - start, 3)
        key = "llm_revision" if revising else "llm_draft"
        return {key: output, "llm_usage": usage}

    def validate_node(state: WriterState) -> dict:
        return {"draft": validate_draft(
            state["llm_draft"], state["packed"],
            query_id=state["query_id"], revision=0, usage=state["llm_usage"],
            sub_questions=state["sub_questions"],
        )}

    def revise_node(state: WriterState) -> dict:
        return {"draft": apply_revision(
            state["prior_draft"], state["llm_revision"], state["packed"],
            flagged_ids=state["flagged_ids"], usage=state["llm_usage"],
            sub_questions=state["sub_questions"],
        )}

    def route(state: WriterState) -> str:
        return "apply_revision" if state.get("mode") == "revise" else "validate_citations"

    g = StateGraph(WriterState)
    g.add_node("pack_evidence", pack_node)
    g.add_node("generate", generate_node)
    g.add_node("validate_citations", validate_node)
    g.add_node("apply_revision", revise_node)
    g.add_edge(START, "pack_evidence")
    g.add_edge("pack_evidence", "generate")
    g.add_conditional_edges("generate", route, {
        "validate_citations": "validate_citations",
        "apply_revision": "apply_revision",
    })
    g.add_edge("validate_citations", END)
    g.add_edge("apply_revision", END)
    return g.compile()


def make_writer_node(writer_graph) -> Callable[[PipelineState], dict]:
    """Wrap the compiled subgraph as one node of the team pipeline.

    Calling the subgraph inside a function (instead of adding it as a node
    directly) keeps the Writer's internal keys out of the shared state.
    Revise mode is chosen automatically when a draft and a check report exist.
    """

    def writer_node(state: PipelineState) -> dict:
        prior = state.get("draft")
        is_revision = prior is not None and state.get("check_report") is not None
        if is_revision and prior.revision >= MAX_REVISIONS:
            log.warning("Revision limit reached for %s; Writer not run again.",
                        state.get("query_id"))
            return {}
        out = writer_graph.invoke({
            "query_id": state["query_id"],
            "query": state["query"],
            "sub_questions": state.get("sub_questions") or [],
            "evidence": state.get("evidence") or [],
            "mode": "revise" if is_revision else "draft",
            "prior_draft": prior if is_revision else None,
            "check_report": state.get("check_report") if is_revision else None,
        })
        draft = out["draft"]
        return {
            "draft": draft,
            "draft_history": [draft],  # round-0 draft is kept for the metrics
            "budget_used": {"tokens": draft.usage.total_tokens, "tool_calls": 0},
        }

    return writer_node
