"""LangGraph state definitions.

PipelineState is a PROPOSAL for the team's shared run state (the bottom row of
the architecture diagram). Only the keys the Writer touches matter to us; agree
on the rest with the team.

WriterState and ReaderState are private to their subgraphs. The parent pipeline never sees
its internal keys (packed, llm_draft, ...) because the Writer is wrapped in a
plain node function (see graph.make_writer_node).
"""

import operator
from typing import Annotated, Literal, Optional, TypedDict

from .schemas import (
    CandidatePaper,
    CheckReport,
    Draft,
    EvidenceSpan,
    LLMDraft,
    LLMRevision,
    PackedEvidence,
    Passage,
    RankedPaper,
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
    candidates: list[CandidatePaper]          # by KG agent (both conditions), ranked; the Reader reads these
    insertion_date: Optional[str]              # benchmark cutoff ("2025-05" or "2025-06-01"); the date filter drops candidates on/after it
    date_filter_counts: dict                   # by date filter: kept / dropped / unknown, for the run log
    read_papers: list[RankedPaper]            # by Reader: deduplicated, re-ranked to the query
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


class ReaderState(TypedDict, total=False):
    # --- inputs, copied in from PipelineState ---
    query_id: str
    query: str
    sub_questions: list[SubQuestion]
    candidates: list[CandidatePaper]
    # --- internal ---
    papers: dict[str, CandidatePaper]     # corpus_id -> paper
    paper_sqs: dict[str, list[str]]       # corpus_id -> every sq_id it was found for
    passages: dict[str, list[Passage]]    # sq_id -> evidence kept so far, best first
    pending: list[str]                    # sq_ids still to retrieve for
    rewrites: dict[str, list[str]]        # sq_id -> extra queries for the stronger search
    attempts: int                         # retrieve rounds done
    trace: Annotated[list[dict], operator.add]
    tokens: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    llm_calls: Annotated[int, operator.add]
    # --- output ---
    ranked_papers: list[RankedPaper]
    evidence: list[EvidenceSpan]
