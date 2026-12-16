"""Disk caches for A1: planner sub-questions and HTTP responses.

The cached planner returns the first run's token usage too, so the second arm's
`budget_used` stays comparable even though it made no LLM call.
"""

import hashlib
import json
from pathlib import Path
from typing import Callable

from ..planner import plan
from ..schemas import SubQuestion, Usage
from ..state import PipelineState


def cached_plan(
    plan_fn: Callable[[str], tuple[list[SubQuestion], Usage]],
    query: str,
    cache_dir: str | Path,
) -> tuple[list[SubQuestion], Usage]:
    path = Path(cache_dir) / f"{hashlib.sha1(query.encode('utf-8')).hexdigest()}.json"
    try:
        data = json.loads(path.read_text())
        return [SubQuestion(**sq) for sq in data["sub_questions"]], Usage(**data["usage"])
    except (OSError, ValueError, KeyError):
        pass
    sub_questions, usage = plan_fn(query)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "query": query,
        "sub_questions": [sq.model_dump() for sq in sub_questions],
        "usage": usage.model_dump(),
    }))
    tmp.replace(path)
    return sub_questions, usage


def make_cached_planner_node(llm, cache_dir: str | Path) -> Callable[[PipelineState], dict]:
    """The planner node with a per-query cache, so both arms see the same sub-questions."""
    def planner_node(state: PipelineState) -> dict:
        sub_questions, usage = cached_plan(lambda q: plan(llm, q), state["query"], cache_dir)
        return {
            "sub_questions": sub_questions,
            "budget_used": {"tokens": usage.total_tokens, "tool_calls": 0},
        }

    return planner_node
