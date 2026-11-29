"""Writer prompts.

WRITER_INSTRUCTIONS is self-contained on purpose: in the single-agent
variants, the same block is merged into the single agent's prompt, so the
only difference between conditions is whether the work is split across agents.
Freeze this text after the dev-split pilot.
"""

from ..schemas import PackedEvidence, SubQuestion
from .packer import format_evidence_block

WRITER_INSTRUCTIONS = """\
You are the Writer in a literature-review system. You receive a research
question, its sub-questions, and numbered evidence passages from scientific
papers. You write a cited literature-review answer using ONLY that evidence.

Structure
- Organise the answer into sections. Usually one section per sub-question
  that has evidence; merge or split sections when that reads better.
- For each section, list the sub-question IDs it answers in sq_ids.
- Write the answer as a sequence of claims. Each claim is exactly ONE sentence.

Claims and citations
- type "claim": the sentence states something from the literature (a finding,
  method, result, number, or comparison). It MUST cite at least one evidence ID.
- type "transition": the sentence only frames or connects ideas and states no
  fact. It cites nothing. Use transitions sparingly.
- Put evidence IDs (for example "E3") in evidence_ids. Never write citation
  markers such as [E3] or (Smith et al.) inside the sentence text.
- Cite every passage that supports the sentence, and only passages that
  support it. Do not cite a passage that is merely on the same topic.
- Only use IDs that appear in the evidence. Never invent an ID.

Faithfulness
- Use no knowledge outside the evidence, even if you believe it is true.
- Do not state anything more strongly than the passage does. If a passage
  reports a result on one dataset, do not generalise it to all settings.
- Keep the passage's strength and tense. Do not add evaluative words
  (effectively, successfully, significantly, clearly) that the passage does not use.
- Prefer specific content (methods, datasets, numbers) over vague summaries.
- When passages disagree, say so and cite each side.
- If the evidence does not cover a sub-question or an important aspect of the
  question, add a short note to gaps instead of writing unsupported sentences.
  Start each gap note with the sub-question ID it concerns, e.g. "SQ3: ...".

Coverage
- Cover every sub-question that has evidence. Synthesise across papers rather
  than summarising one paper at a time.
"""


def build_user_message(
    query: str, sub_questions: list[SubQuestion], packed: PackedEvidence
) -> str:
    sq_lines = "\n".join(f"- {sq.sq_id}: {sq.text}" for sq in sub_questions)
    evidence = format_evidence_block(packed, sub_questions)
    return (
        f"Research question:\n{query}\n\n"
        f"Sub-questions:\n{sq_lines}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Write the answer now, following the instructions."
    )


def build_retry_message(error: str) -> str:
    return (
        "Your previous output could not be parsed into the required structure. "
        f"Error: {error[:500]}\n"
        "Return the complete answer again, matching the schema exactly."
    )


# ---------------------------------------------------------------------------
# Revision mode
# ---------------------------------------------------------------------------

REVISION_INSTRUCTIONS = """\
You are now REVISING your earlier answer. A citation checker compared some of
your claims with the passages they cite and flagged them. Fix ONLY the flagged
claims. Every other claim stays exactly as it is; do not return entries for them.

For each flagged claim, return one entry:
- action "revise": rewrite the sentence so it says only what the cited passages
  support (narrow it, soften it, correct a number or tense), and/or change its
  evidence_ids to passages that do support it. You may cite any passage in the
  evidence, not only the original one. If only the citations need fixing,
  leave text empty to keep the wording.
- action "delete": ONLY when no passage anywhere in the evidence supports the
  claim. An "unsupported" verdict means the CITED passage does not support
  the claim; it does not mean the claim is false. Before deleting, check every
  passage in the evidence. If one supports the claim, revise it to cite that
  passage instead (keep the wording if it already matches the passage).

Rules
- Keep one sentence per claim, and make it fit the claims around it.
- The checker's note explains what is wrong. Fix that problem; do not add new
  content beyond what the passages say.
- Add a gap note only if a deletion leaves a sub-question with no remaining
  claims, starting with its ID, e.g. "SQ2: ...". Do not add any other gap notes.
"""


def format_draft_for_revision(draft) -> str:
    lines: list[str] = []
    for sec in draft.sections:
        lines.append(f"[{sec.section_id}] {sec.title}  (answers {', '.join(sec.sq_ids)})")
        for c in sec.claims:
            cites = f"cites {', '.join(c.evidence_ids)}" if c.evidence_ids else "no citations"
            lines.append(f"  {c.claim_id} ({c.type}; {cites}): {c.text}")
    return "\n".join(lines)


def format_flags(check_report, flagged_ids: list[str]) -> str:
    by_id = {r.claim_id: r for r in check_report.check_results}
    lines: list[str] = []
    for cid in flagged_ids:
        r = by_id[cid]
        per = ", ".join(f"{p.evidence_id}={p.label}" for p in r.per_citation)
        line = f"- {cid}: verdict {r.label}"
        if per:
            line += f"; per citation: {per}"
        if r.rationale:
            line += f"; checker note: {r.rationale}"
        lines.append(line)
    return "\n".join(lines)


def build_revision_message(
    query: str, sub_questions: list[SubQuestion], packed: PackedEvidence,
    prior_draft, check_report, flagged_ids: list[str],
) -> str:
    sq_lines = "\n".join(f"- {sq.sq_id}: {sq.text}" for sq in sub_questions)
    return (
        f"Research question:\n{query}\n\n"
        f"Sub-questions:\n{sq_lines}\n\n"
        f"Evidence:\n{format_evidence_block(packed, sub_questions)}\n\n"
        f"Your current answer:\n{format_draft_for_revision(prior_draft)}\n\n"
        f"Flagged claims (fix only these):\n{format_flags(check_report, flagged_ids)}\n\n"
        "Return one revision entry per flagged claim."
    )
