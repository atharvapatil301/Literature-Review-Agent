"""Stand-in Writer nodes with the same contract as litreview.writer.make_writer_node
(returns draft, draft_history, budget_used). Demo/test only."""

import re

from litreview.schemas import Draft


def _first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return parts[0] if parts else text


def mock_writer_revise(state) -> dict:
    """Revise as agreed with the Writer owner: partial claims are rewritten (here: restating
    their cited spans), unsupported ones deleted, all other claims keep their ID and text."""
    draft: Draft = state["draft"]
    labels = {r.claim_id: r.label for r in state["check_report"].check_results}
    new = draft.model_copy(deep=True)
    for section in new.sections:
        kept = []
        for claim in section.claims:
            label = labels.get(claim.claim_id)
            if label == "unsupported":
                continue
            if label == "partial":
                claim.text = " ".join(_first_sentence(new.evidence[e].text) for e in claim.evidence_ids)
            kept.append(claim)
        section.claims = kept
    new.sections = [s for s in new.sections if s.claims]
    new.revision = draft.revision + 1
    new.validation.uncited_claims = [c.claim_id for c in new.all_claims() if c.type == "claim" and not c.evidence_ids]
    return {"draft": new, "draft_history": [new], "budget_used": {"tokens": 100, "tool_calls": 0}}


def noop_writer(state) -> dict:
    """A misbehaving Writer that changes nothing, not even draft.revision."""
    return {"draft": state["draft"], "draft_history": [state["draft"]], "budget_used": {"tokens": 0}}
