"""Revision mode: fix only the claims the Citation checker flagged.

The LLM does NOT rewrite the whole draft. It returns a patch (LLMRevision):
one entry per flagged claim, either 'revise' or 'delete'. Plain code then
applies the patch to the previous draft. That gives us guarantees an LLM
cannot: unflagged claims keep their exact ID, text and citations, and claim
IDs are never renumbered, so the checker's round-1 results line up with
round 0.

Also here:
  - flagged_claim_ids(): which claims to send back (labels are configurable,
    pending the team decision on whether 'partial' counts);
  - should_revise(): a routing helper for the pipeline's conditional edge
    after the checker, enforcing the one-revision limit.
"""

import logging
from typing import Iterable

from ..schemas import (
    CheckReport,
    Claim,
    Draft,
    LLMRevision,
    PackedEvidence,
    RevisionReport,
    Section,
    SubQuestion,
    Usage,
    ValidationReport,
)
from .validator import (
    build_evidence_map,
    finalize_report,
    merge_gaps,
    resolve_citations,
    settle_type,
)

log = logging.getLogger(__name__)

MAX_REVISIONS = 1
DEFAULT_REVISE_LABELS = ("partial", "unsupported")


class StaleCheckReport(ValueError):
    """The check report does not belong to the draft being revised."""


def flagged_claim_ids(
    prior: Draft, report: CheckReport,
    revise_labels: Iterable[str] = DEFAULT_REVISE_LABELS,
) -> list[str]:
    if report.query_id != prior.query_id or report.revision != prior.revision:
        raise StaleCheckReport(
            f"Check report is for {report.query_id} rev {report.revision}, "
            f"but the draft is {prior.query_id} rev {prior.revision}."
        )
    labels = set(revise_labels)
    in_draft = [c.claim_id for c in prior.all_claims()]
    flagged = {r.claim_id for r in report.check_results if r.label in labels}
    unknown = flagged - set(in_draft)
    if unknown:
        log.warning("Check report flags claims not in the draft: %s", sorted(unknown))
    return [cid for cid in in_draft if cid in flagged]  # draft order


def should_revise(
    state: dict, revise_labels: Iterable[str] = DEFAULT_REVISE_LABELS
) -> bool:
    """For the pipeline: route checker -> writer only if this returns True."""
    draft, report = state.get("draft"), state.get("check_report")
    if draft is None or report is None or draft.revision >= MAX_REVISIONS:
        return False
    try:
        return bool(flagged_claim_ids(draft, report, revise_labels))
    except StaleCheckReport:
        return False


def apply_revision(
    prior: Draft,
    llm_revision: LLMRevision,
    packed: PackedEvidence,
    *,
    flagged_ids: list[str],
    usage: Usage,
    sub_questions: list[SubQuestion] | None = None,
) -> Draft:
    valid = packed.by_eid
    flagged = set(flagged_ids)
    report = ValidationReport()
    rev = RevisionReport(flagged=list(flagged_ids))

    patch = {}
    for r in llm_revision.revisions:
        cid = r.claim_id.strip()
        if cid not in flagged:
            rev.ignored.append(cid)
        elif cid not in patch:  # first entry wins if the LLM repeats a claim
            patch[cid] = r

    sections: list[Section] = []
    for sec in prior.sections:
        claims: list[Claim] = []
        for c in sec.claims:
            if c.claim_id not in flagged:
                claims.append(c.model_copy(deep=True))
                continue
            r = patch.get(c.claim_id)
            if r is None:
                rev.unrevised.append(c.claim_id)
                claims.append(c.model_copy(deep=True))
                continue
            if r.action == "delete":
                rev.deleted.append(c.claim_id)
                continue
            kept = resolve_citations(r.evidence_ids, valid, c.claim_id, report)
            claims.append(Claim(
                claim_id=c.claim_id,
                text=r.text.strip() or c.text,  # empty text = re-cite only
                type=settle_type(r.type, kept, c.claim_id, report),
                evidence_ids=kept,
            ))
            rev.revised.append(c.claim_id)
        if claims:
            sections.append(Section(
                section_id=sec.section_id, title=sec.title,
                sq_ids=list(sec.sq_ids), claims=claims,
            ))

    finalize_report(report, sections)
    return Draft(
        query_id=prior.query_id,
        revision=prior.revision + 1,
        sections=sections,
        evidence=build_evidence_map(sections, valid, fallback=prior.evidence),
        gaps=merge_gaps(prior.gaps, llm_revision.gaps, packed.gaps, sub_questions),
        validation=report,
        usage=usage,
        revision_report=rev,
    )
