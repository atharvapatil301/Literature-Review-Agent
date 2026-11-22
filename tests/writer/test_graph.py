from litreview.writer.graph import build_writer_graph, make_writer_node
from litreview.state import add_budget
from litreview.writer.stub_generator import stub_generator

from tests.writer.mock_data import EVIDENCE, QUERY, QUERY_ID, SUB_QUESTIONS

PIPELINE_STATE = {
    "query_id": QUERY_ID, "query": QUERY,
    "sub_questions": SUB_QUESTIONS, "evidence": EVIDENCE,
}


def test_writer_graph_end_to_end_with_stub():
    graph = build_writer_graph(stub_generator)
    out = graph.invoke({**PIPELINE_STATE, "mode": "draft"})
    draft = out["draft"]
    assert draft.revision == 0
    assert len(draft.sections) == 2              # SQ1 and SQ2 have evidence
    assert draft.validation.invalid_reference_rate == 0.0
    assert any("SQ3" in g for g in draft.gaps)


def test_pipeline_wrapper_returns_only_shared_keys():
    node = make_writer_node(build_writer_graph(stub_generator))
    update = node(PIPELINE_STATE)
    assert set(update) == {"draft", "draft_history", "budget_used"}
    assert update["draft_history"] == [update["draft"]]
    assert update["budget_used"]["tokens"] > 0


def test_missing_sub_questions_fall_back_to_query():
    graph = build_writer_graph(stub_generator)
    out = graph.invoke({**PIPELINE_STATE, "sub_questions": [], "mode": "draft",
                        "evidence": [e.model_copy(update={"sq_id": "SQ0"}) for e in EVIDENCE]})
    assert out["draft"].sections[0].sq_ids == ["SQ0"]


def test_budget_reducer_sums():
    assert add_budget({"tokens": 10, "tool_calls": 2}, {"tokens": 5}) == {"tokens": 15, "tool_calls": 2}
