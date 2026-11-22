"""A fake generator so the Writer graph runs end to end before the real LLM
prompt exists (that comes in the next step).

Any generator must have this signature:
    generator(state: WriterState) -> tuple[LLMDraft, Usage]

The stub writes one section per sub-question that has evidence, with one
claim citing the first span for it, and reports a gap for the rest.
"""

from .packer import estimate_tokens, format_evidence_block
from ..schemas import LLMClaim, LLMDraft, LLMSection, Usage
from ..state import WriterState


def stub_generator(state: WriterState) -> tuple[LLMDraft, Usage]:
    if state.get("mode") == "revise":
        raise NotImplementedError("Revision mode is built in a later step.")

    packed = state["packed"]
    sub_questions = state["sub_questions"]
    sections: list[LLMSection] = []
    gaps: list[str] = []

    for sq in sub_questions:
        spans = [s for s in packed.spans if s.sq_ids[0] == sq.sq_id]
        if not spans:
            gaps.append(f"{sq.sq_id}: no evidence available.")
            continue
        first = spans[0]
        sections.append(LLMSection(
            title=sq.text,
            sq_ids=[sq.sq_id],
            claims=[LLMClaim(
                text=f"{first.title} reports relevant findings.",
                type="claim",
                evidence_ids=[first.eid],
            )],
        ))

    prompt_tokens = estimate_tokens(format_evidence_block(packed, sub_questions))
    return LLMDraft(sections=sections, gaps=gaps), Usage(
        input_tokens=prompt_tokens, output_tokens=50 * len(sections)
    )
