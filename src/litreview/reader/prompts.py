"""Prompt and output schema for the Reader's one LLM step: the sufficiency check."""

from pydantic import BaseModel, Field

from ..schemas import Passage, SubQuestion

SUFFICIENCY_INSTRUCTIONS = """You check the evidence a literature-review system retrieved \
before a writer uses it.

You get a research question, its sub-questions, and for each sub-question the passages \
retrieved from candidate papers, each with an ID like P3.

For each sub-question:
1. List in off_topic the IDs of passages that are NOT about the research question or the \
sub-question: e.g. acknowledgements, implementation trivia, or a different topic that only \
shares words. Keep a passage if it describes, evaluates, motivates or limits something the \
sub-question asks about, even partly. Do not remove a passage only because another one is better.
2. Set sufficient to true if the passages you keep let a writer answer the sub-question with \
citations. Set it to false if they are missing, off target, or cover only a small part of it.
3. If not sufficient, write up to 3 rewrites: alternative search queries with the vocabulary a \
paper would use for the missing part (method names, task names, technical terms). Otherwise \
leave rewrites empty.

Judge only from the passages shown. Return one entry per sub-question."""


class SubQuestionVerdict(BaseModel):
    sq_id: str
    sufficient: bool
    off_topic: list[str] = Field(default_factory=list,
                                 description="IDs (e.g. 'P3') of passages unrelated to the question.")
    rewrites: list[str] = Field(default_factory=list,
                                description="Up to 3 alternative search queries; only if not sufficient.")


class SufficiencyReport(BaseModel):
    verdicts: list[SubQuestionVerdict]


def build_sufficiency_message(query: str, sub_questions: list[SubQuestion],
                              passages: dict[str, list[tuple[str, Passage]]]) -> str:
    """passages: sq_id -> [(pid, passage)] for the sub-questions to check."""
    lines = [f"Research question: {query}", ""]
    for sq in sub_questions:
        if sq.sq_id not in passages:
            continue
        lines.append(f"## {sq.sq_id}: {sq.text}")
        items = passages[sq.sq_id]
        if not items:
            lines.append("(no passages retrieved)")
        for pid, p in items:
            lines.append(f"[{pid}] {p.title} | {p.section or '-'}\n{p.text}")
        lines.append("")
    return "\n".join(lines)
