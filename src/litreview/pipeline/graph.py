"""The multi-agent pipeline: Planner -> KG agent -> date filter -> Reader ->
Writer -> Citation checker (one revision).

Node functions are passed in so tests can use stand-ins and so the only
difference between the KG and non-KG variants stays inside the KG graph
(`use_kg`). Build the real nodes with make_planner_node, make_kg_node,
make_reader_node, make_writer_node and make_checker_node.
"""

from typing import Callable

from langgraph.graph import END, START, StateGraph

from ..checker.graph import route_after_check
from ..state import PipelineState
from .dates import make_date_filter_node


def build_pipeline(
    *,
    planner_node: Callable[[PipelineState], dict],
    kg_node: Callable[[PipelineState], dict],
    reader_node: Callable[[PipelineState], dict],
    writer_node: Callable[[PipelineState], dict],
    checker_node: Callable[[PipelineState], dict],
    s2,
):
    g = StateGraph(PipelineState)
    g.add_node("planner", planner_node)
    g.add_node("kg", kg_node)
    g.add_node("date_filter", make_date_filter_node(s2))
    g.add_node("reader", reader_node)
    g.add_node("writer", writer_node)
    g.add_node("checker", checker_node)

    g.add_edge(START, "planner")
    g.add_edge("planner", "kg")
    g.add_edge("kg", "date_filter")
    g.add_edge("date_filter", "reader")
    g.add_edge("reader", "writer")
    g.add_edge("writer", "checker")
    g.add_conditional_edges("checker", route_after_check, {"revise": "writer", "done": END})
    return g.compile()
