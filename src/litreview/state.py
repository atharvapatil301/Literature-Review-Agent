"""LangGraph state definitions.

PipelineState is a PROPOSAL for the team's shared run state (the bottom row of
the architecture diagram). Only the keys the Writer touches matter to us; agree
on the rest with the team.

WriterState is private to the Writer subgraph. The parent pipeline never sees
its internal keys (packed, llm_draft, ...) because the Writer is wrapped in a
plain node function (see graph.make_writer_node).
"""

import operator
from typing import Annotated, Literal, Optional, TypedDict

from .schemas import (
    CheckReport,
    Draft,
    EvidenceSpan,
    LLMDraft,
    LLMRevision,
    PackedEvidence,
    SubQuestion,
    Usage,
)


def add_budget(current: Optional[dict], update: Optional[dict]) -> dict:
    """Reducer: every agent returns the tokens/tool calls it used; LangGraph sums them."""
    current = current or {}
    update = update or {}
    keys = set(current) | set(update)
    return {k: current.get(k, 0) + update.get(k, 0) for k in keys}


class PipelineState(TypedDict, total=False):
    query_id: str
    query: str
    budget_used: Annotated[dict, add_budget]  # {"tokens": int, "tool_calls": int}
    sub_questions: list[SubQuestion]          # by Planner
    candidates: list                          # by Search agent
    ranked_candidates: list                   # by Graph agent (KG only)
    evidence: list[EvidenceSpan]              # by Reader
    draft: Optional[Draft]                    # by Writer (latest)
    draft_history: Annotated[list[Draft], operator.add]  # by Writer (every revision)
    check_report: Optional[CheckReport]       # by Citation checker (latest)
    check_history: Annotated[list[CheckReport], operator.add]  # by Citation checker (every round;
                                              # [0] is round 0, which the faithfulness metrics use)
    revision_count: int                       # by Citation checker


class WriterState(TypedDict, total=False):
    # --- inputs, copied in from PipelineState ---
    query_id: str
    query: str
    sub_questions: list[SubQuestion]
    evidence: list[EvidenceSpan]
    mode: Literal["draft", "revise"]
    prior_draft: Optional[Draft]          # revise mode only
    check_report: Optional[CheckReport]   # revise mode only
    # --- internal ---
    packed: PackedEvidence
    flagged_ids: list[str]        # revise mode: claims to fix
    llm_draft: LLMDraft           # draft mode
    llm_revision: LLMRevision     # revise mode
    llm_usage: Usage
    # --- output ---
    draft: Draft
