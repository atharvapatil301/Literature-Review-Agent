"""Offline tests for the planner cache."""

from litreview.pipeline.cache import cached_plan
from litreview.schemas import SubQuestion, Usage


def test_cached_plan_reuses_the_first_result(tmp_path):
    calls = []

    def plan_fn(query):
        calls.append(query)
        return [SubQuestion(sq_id="SQ1", text="sub")], Usage(input_tokens=7, output_tokens=3)

    first = cached_plan(plan_fn, "query", tmp_path)
    second = cached_plan(plan_fn, "query", tmp_path)

    assert calls == ["query"]
    assert [sq.text for sq in first[0]] == ["sub"]
    assert second[1].total_tokens == 10


def test_cached_plan_plans_again_for_a_new_query(tmp_path):
    calls = []

    def plan_fn(query):
        calls.append(query)
        return [], Usage()

    cached_plan(plan_fn, "a", tmp_path)
    cached_plan(plan_fn, "b", tmp_path)

    assert calls == ["a", "b"]
