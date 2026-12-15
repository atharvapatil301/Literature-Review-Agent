"""Planner: one structured LLM call that splits a research question into sub-questions."""

import logging
from typing import Callable

from ..schemas import SubQuestion, Usage
from ..state import PipelineState
from .prompts import PLANNER_INSTRUCTIONS, PlanOutput

log = logging.getLogger(__name__)

MAX_SUB_QUESTIONS = 3


def _clean(texts: list[str]) -> list[str]:
    """Strip, drop blanks and case-insensitive duplicates, then cap the list.

    Cleaning runs before the cap so dropped entries never use up a slot.
    """
    seen: set[str] = set()
    cleaned: list[str] = []
    for text in texts:
        text = text.strip()
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            cleaned.append(text)
    return cleaned[:MAX_SUB_QUESTIONS]


def plan(llm, query: str) -> tuple[list[SubQuestion], Usage]:
    """Return up to 3 sub-questions with code-assigned IDs and the tokens used.

    A reply that does not parse gives an empty list (downstream falls back to
    SQ0); there is no retry. LLM exceptions propagate.
    """
    structured = llm.with_structured_output(PlanOutput, include_raw=True)
    result = structured.invoke([("system", PLANNER_INSTRUCTIONS), ("human", query)])

    meta = getattr(result.get("raw"), "usage_metadata", None) or {}
    usage = Usage(
        input_tokens=meta.get("input_tokens") or 0,
        output_tokens=meta.get("output_tokens") or 0,
    )

    parsed = result.get("parsed")
    error = result.get("parsing_error")
    if parsed is None or error is not None:
        log.warning("Planner reply did not parse (%s); returning no sub-questions", error)
        return [], usage

    texts = _clean(parsed.sub_questions)
    return [SubQuestion(sq_id=f"SQ{i}", text=t) for i, t in enumerate(texts, start=1)], usage


def make_planner_node(llm) -> Callable[[PipelineState], dict]:
    """Wrap `plan` as one node of the pipeline graph."""

    def planner_node(state: PipelineState) -> dict:
        sub_questions, usage = plan(llm, state["query"])
        return {
            "sub_questions": sub_questions,
            "budget_used": {"tokens": usage.total_tokens, "tool_calls": 0},
        }

    return planner_node
