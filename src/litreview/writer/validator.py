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
"""

import re
from typing import Optional

from ..schemas import (
    Claim,
    Draft,
    DroppedCitation,
    EvidenceRef,
    LLMDraft,
    PackedEvidence,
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
    cited: dict[str, EvidenceRef] = {}
    claim_no = 0

    for llm_section in llm_draft.sections:
        claims: list[Claim] = []
        for llm_claim in llm_section.claims:
            claim_no += 1
            claim_id = f"C{claim_no}"

            kept: list[str] = []
            for raw in llm_claim.evidence_ids:
                report.raw_citation_count += 1
                eid = normalize_eid(raw)
                if eid not in valid:
                    report.dropped_ids.append(
                        DroppedCitation(claim_id=claim_id, evidence_id=raw)
                    )
                    continue
                if eid not in kept:
                    kept.append(eid)

            claim_type = llm_claim.type
            if claim_type == "transition" and kept:
                claim_type = "claim"
                report.reclassified_transitions.append(claim_id)
            if claim_type == "claim" and not kept:
                report.uncited_claims.append(claim_id)

            for eid in kept:
                span = valid[eid]
                cited[eid] = EvidenceRef(
                    corpus_id=span.corpus_id, title=span.title, section=span.section,
                    offsets=span.offsets, text=span.text,
                )

            claims.append(Claim(
                claim_id=claim_id, text=llm_claim.text.strip(),
                type=claim_type, evidence_ids=kept,
            ))

        if claims:  # drop empty sections
            sections.append(Section(
                section_id=f"S{len(sections) + 1}", title=llm_section.title,
                sq_ids=list(llm_section.sq_ids), claims=claims,
            ))

    if report.raw_citation_count:
        report.invalid_reference_rate = (
            len(report.dropped_ids) / report.raw_citation_count
        )

    # gaps: what the LLM reported, plus sub-questions the packer found empty
    gaps = [g.strip() for g in llm_draft.gaps if g.strip()]
    sq_text = {sq.sq_id: sq.text for sq in (sub_questions or [])}
    for sq_id in packed.gaps:
        note = f"No evidence retrieved for {sq_id}"
        if sq_id in sq_text:
            note += f": {sq_text[sq_id]}"
        if not any(sq_id in g for g in gaps):
            gaps.append(note)

    # keep the evidence map in E-ID order for readability
    ordered = {eid: cited[eid] for eid in sorted(cited, key=lambda e: int(e[1:]))}

    return Draft(
        query_id=query_id, revision=revision, sections=sections,
        evidence=ordered, gaps=gaps, validation=report, usage=usage,
    )
