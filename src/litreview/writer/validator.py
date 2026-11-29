"""Citation validator: the last stage of the Writer. Plain code, no LLM.

It checks STRUCTURE, not meaning:
  - every cited ID exists in the packed evidence (invented IDs are removed
    from the draft but RECORDED, and the invalid-reference rate is computed
    on the raw LLM output, before cleanup);
  - every factual claim has at least one citation (uncited ones are listed);
  - a 'transition' that carries citations is reclassified as a 'claim', so the
    checker verifies it instead of silently skipping it.

It also assigns stable IDs (S1.., C1..) and resolves E-IDs to full evidence,
producing the Draft object that is handed to the Citation checker.
Whether a span SUPPORTS a claim is the checker's job, not this module's.

The helpers (resolve_citations, settle_type, build_evidence_map) are shared
with revision.py so the first draft and the revision are checked identically.
"""

import re
from typing import Optional

from ..schemas import (
    Claim,
    ClaimType,
    Draft,
    DroppedCitation,
    EvidenceRef,
    LLMDraft,
    PackedEvidence,
    PackedSpan,
    Section,
    SubQuestion,
    Usage,
    ValidationReport,
)

_EID_RE = re.compile(r"^\[?\s*e\s*(\d+)\s*\]?$", re.IGNORECASE)


def normalize_eid(raw: str) -> str:
    """'[e3]', ' E3 ', 'e 3' -> 'E3'. Anything else is returned stripped, unchanged.

    This only fixes formatting. An ID that is well-formed but does not exist
    (e.g. 'E99') is still counted as invalid.
    """
    m = _EID_RE.match(raw.strip())
    return f"E{int(m.group(1))}" if m else raw.strip()


def resolve_citations(
    raw_ids: list[str], valid: dict[str, PackedSpan], claim_id: str,
    report: ValidationReport,
) -> list[str]:
    """Keep IDs that exist (deduplicated, in order); record the rest."""
    kept: list[str] = []
    for raw in raw_ids:
        report.raw_citation_count += 1
        eid = normalize_eid(raw)
        if eid not in valid:
            report.dropped_ids.append(DroppedCitation(claim_id=claim_id, evidence_id=raw))
            continue
        if eid not in kept:
            kept.append(eid)
    return kept


def settle_type(
    claim_type: ClaimType, kept: list[str], claim_id: str, report: ValidationReport
) -> ClaimType:
    if claim_type == "transition" and kept:
        report.reclassified_transitions.append(claim_id)
        return "claim"
    return claim_type


def finalize_report(report: ValidationReport, sections: list[Section]) -> None:
    report.uncited_claims = [
        c.claim_id for s in sections for c in s.claims
        if c.type == "claim" and not c.evidence_ids
    ]
    if report.raw_citation_count:
        report.invalid_reference_rate = len(report.dropped_ids) / report.raw_citation_count


def build_evidence_map(
    sections: list[Section], valid: dict[str, PackedSpan],
    fallback: Optional[dict[str, EvidenceRef]] = None,
) -> dict[str, EvidenceRef]:
    """Resolved evidence for every cited E-ID, in E-ID order."""
    cited: dict[str, EvidenceRef] = {}
    for s in sections:
        for c in s.claims:
            for eid in c.evidence_ids:
                if eid in valid:
                    span = valid[eid]
                    cited[eid] = EvidenceRef(
                        corpus_id=span.corpus_id, title=span.title, section=span.section,
                        offsets=span.offsets, text=span.text,
                    )
                elif fallback and eid in fallback:
                    cited[eid] = fallback[eid]
    return {eid: cited[eid] for eid in sorted(cited, key=lambda e: int(e[1:]))}


def merge_gaps(
    existing: list[str], new: list[str], packer_gaps: list[str],
    sub_questions: Optional[list[SubQuestion]] = None,
) -> list[str]:
    gaps: list[str] = []
    for g in [*existing, *new]:
        g = g.strip()
        if g and g not in gaps:
            gaps.append(g)
    sq_text = {sq.sq_id: sq.text for sq in (sub_questions or [])}
    for sq_id in packer_gaps:
        if not any(sq_id in g for g in gaps):
            note = f"No evidence retrieved for {sq_id}"
            if sq_id in sq_text:
                note += f": {sq_text[sq_id]}"
            gaps.append(note)
    return gaps


def validate_draft(
    llm_draft: LLMDraft,
    packed: PackedEvidence,
    *,
    query_id: str,
    revision: int,
    usage: Usage,
    sub_questions: Optional[list[SubQuestion]] = None,
) -> Draft:
    valid = packed.by_eid
    report = ValidationReport()
    sections: list[Section] = []
    claim_no = 0

    for llm_section in llm_draft.sections:
        claims: list[Claim] = []
        for llm_claim in llm_section.claims:
            claim_no += 1
            claim_id = f"C{claim_no}"
            kept = resolve_citations(llm_claim.evidence_ids, valid, claim_id, report)
            claim_type = settle_type(llm_claim.type, kept, claim_id, report)
            claims.append(Claim(
                claim_id=claim_id, text=llm_claim.text.strip(),
                type=claim_type, evidence_ids=kept,
            ))
        if claims:  # drop empty sections
            sections.append(Section(
                section_id=f"S{len(sections) + 1}", title=llm_section.title,
                sq_ids=list(llm_section.sq_ids), claims=claims,
            ))

    finalize_report(report, sections)
    return Draft(
        query_id=query_id, revision=revision, sections=sections,
        evidence=build_evidence_map(sections, valid),
        gaps=merge_gaps([], llm_draft.gaps, packed.gaps, sub_questions),
        validation=report, usage=usage,
    )
