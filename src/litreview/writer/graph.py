"""The Writer as a LangGraph subgraph:  START -> pack -> generate -> validate -> END

build_writer_graph() returns the compiled subgraph.
make_writer_node() wraps it as a single node for the team's pipeline graph.

The generator is injected, so the same graph runs with the stub today and the
real LLM generator later, and tests never need an API key.
"""

import time
from typing import Callable

from langgraph.graph import END, START, StateGraph

from .packer import pack_evidence
from ..schemas import LLMDraft, SubQuestion, Usage
from ..state import PipelineState, WriterState
from .validator import validate_draft

Generator = Callable[[WriterState], tuple[LLMDraft, Usage]]


def build_writer_graph(generator: Generator, max_evidence_tokens: int = 12_000):
    """max_evidence_tokens is the Writer's fixed share of the budget for evidence.
    Keep it identical across all four experimental conditions."""

    def pack_node(state: WriterState) -> dict:
        sub_questions = state.get("sub_questions") or [
            SubQuestion(sq_id="SQ0", text=state["query"])  # planner gave nothing
        ]
        packed = pack_evidence(sub_questions, state.get("evidence") or [],
                               max_tokens=max_evidence_tokens)
        return {"packed": packed, "sub_questions": sub_questions}

    def generate_node(state: WriterState) -> dict:
        start = time.perf_counter()
        llm_draft, usage = generator(state)
        usage.latency_s = round(time.perf_counter() - start, 3)
        return {"llm_draft": llm_draft, "llm_usage": usage}

    def validate_node(state: WriterState) -> dict:
        draft = validate_draft(
            state["llm_draft"],
            state["packed"],
            query_id=state["query_id"],
            revision=0 if state.get("mode", "draft") == "draft" else 1,
            usage=state["llm_usage"],
            sub_questions=state["sub_questions"],
        )
        return {"draft": draft}

    g = StateGraph(WriterState)
    g.add_node("pack_evidence", pack_node)
    g.add_node("generate_draft", generate_node)
    g.add_node("validate_citations", validate_node)
    g.add_edge(START, "pack_evidence")
    g.add_edge("pack_evidence", "generate_draft")
    g.add_edge("generate_draft", "validate_citations")
    g.add_edge("validate_citations", END)
    return g.compile()


def make_writer_node(writer_graph) -> Callable[[PipelineState], dict]:
    """Wrap the compiled subgraph as one node of the team pipeline.

    Calling the subgraph inside a function (instead of adding it as a node
    directly) keeps the Writer's internal keys out of the shared state.
    """

    def writer_node(state: PipelineState) -> dict:
        is_revision = (
            state.get("draft") is not None and state.get("check_report") is not None
        )
        out = writer_graph.invoke({
            "query_id": state["query_id"],
            "query": state["query"],
            "sub_questions": state.get("sub_questions") or [],
            "evidence": state.get("evidence") or [],
            "mode": "revise" if is_revision else "draft",
            "prior_draft": state.get("draft") if is_revision else None,
            "check_report": state.get("check_report") if is_revision else None,
        })
        draft = out["draft"]
        return {
            "draft": draft,
            "draft_history": [draft],  # round-0 draft is kept for the metrics
            "budget_used": {"tokens": draft.usage.total_tokens, "tool_calls": 0},
        }

    return writer_node
