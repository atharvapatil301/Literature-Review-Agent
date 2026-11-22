"""Evidence packer: the first stage of the Writer. Plain code, no LLM.

Steps, in order:
  1. Deduplicate spans (exact repeats, identical text, or a span contained in a
     longer span from the same paper). Merge the sub-question tags.
  2. Group spans by their primary sub-question, keeping the Reader's order.
  3. Trim to a token budget with round-robin selection, so no sub-question is
     starved because another one had many long spans.
  4. Assign short IDs E1, E2, ... in final order.

The packer is deterministic: the same input always gives the same E-IDs.
That matters because the revision pass re-packs the same evidence and the
checker's results refer to the E-IDs from the first pass.
"""

import re
from collections import OrderedDict
from typing import Optional

from ..schemas import EvidenceSpan, PackedEvidence, PackedSpan, SubQuestion

CHARS_PER_TOKEN = 4  # rough, model-agnostic estimate; swap in a real tokenizer later


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _span_cost(span: PackedSpan) -> int:
    # text plus the header line "[E12] Title (Section)" shown in the prompt
    header = f"[E000] {span.title} ({span.section or ''})"
    return estimate_tokens(span.text) + estimate_tokens(header)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _contains(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _add_sq(span: PackedSpan, sq_ids: list[str]) -> None:
    for sq in sq_ids:
        if sq not in span.sq_ids:
            span.sq_ids.append(sq)


def deduplicate(evidence: list[EvidenceSpan]) -> tuple[list[PackedSpan], int]:
    """Return unique spans (eid not yet assigned) and the number removed."""
    kept: list[PackedSpan] = []
    seen_text: dict[str, PackedSpan] = {}
    removed = 0

    for ev in evidence:
        norm = _normalize(ev.text)
        candidate = PackedSpan(
            eid="", corpus_id=ev.corpus_id, title=ev.title, section=ev.section,
            text=ev.text, offsets=tuple(ev.offsets), sq_ids=[ev.sq_id],
        )

        # identical text (also catches exact repeats)
        if norm in seen_text:
            _add_sq(seen_text[norm], candidate.sq_ids)
            removed += 1
            continue

        merged = False
        for existing in kept:
            if existing.corpus_id != candidate.corpus_id:
                continue
            if _contains(existing.offsets, candidate.offsets):
                # new span is inside one we already have
                _add_sq(existing, candidate.sq_ids)
                merged = True
                break
            if _contains(candidate.offsets, existing.offsets):
                # new span is the longer one: upgrade in place, keep position
                seen_text.pop(_normalize(existing.text), None)
                existing.text = candidate.text
                existing.offsets = candidate.offsets
                existing.section = candidate.section
                _add_sq(existing, candidate.sq_ids)
                seen_text[norm] = existing
                merged = True
                break

        if merged:
            removed += 1
            continue

        kept.append(candidate)
        seen_text[norm] = candidate

    return kept, removed


def _group_by_sub_question(
    spans: list[PackedSpan], sub_questions: list[SubQuestion]
) -> "OrderedDict[str, list[PackedSpan]]":
    groups: "OrderedDict[str, list[PackedSpan]]" = OrderedDict(
        (sq.sq_id, []) for sq in sub_questions
    )
    for span in spans:
        primary = span.sq_ids[0]
        groups.setdefault(primary, []).append(span)  # unknown sq_ids go last
    return groups


def _round_robin_select(
    groups: "OrderedDict[str, list[PackedSpan]]", max_tokens: int
) -> tuple[set[int], int, int]:
    """Pick spans one per group per round until the budget is used.

    Returns (ids of selected span objects, tokens used, number dropped).
    A span that does not fit is skipped, but smaller later spans may still fit.
    """
    queues = {sq: list(spans) for sq, spans in groups.items()}
    selected: set[int] = set()
    used = 0
    dropped = 0
    while any(queues.values()):
        for sq in groups:
            if not queues[sq]:
                continue
            span = queues[sq].pop(0)
            cost = _span_cost(span)
            if used + cost <= max_tokens:
                selected.add(id(span))
                used += cost
            else:
                dropped += 1
    return selected, used, dropped


def pack_evidence(
    sub_questions: list[SubQuestion],
    evidence: list[EvidenceSpan],
    max_tokens: int = 12_000,
) -> PackedEvidence:
    unique, n_dupes = deduplicate(evidence)
    groups = _group_by_sub_question(unique, sub_questions)
    selected, used, n_budget = _round_robin_select(groups, max_tokens)

    final: list[PackedSpan] = []
    for spans in groups.values():
        for span in spans:
            if id(span) in selected:
                final.append(span)
    for i, span in enumerate(final, start=1):
        span.eid = f"E{i}"

    covered = {sq for span in final for sq in span.sq_ids}
    gaps = [sq.sq_id for sq in sub_questions if sq.sq_id not in covered]

    return PackedEvidence(
        spans=final,
        gaps=gaps,
        dropped_duplicates=n_dupes,
        dropped_for_budget=n_budget,
        est_tokens=used,
    )


def format_evidence_block(
    packed: PackedEvidence, sub_questions: list[SubQuestion]
) -> str:
    """Render packed evidence as the text block the LLM sees.

    Spans appear under their primary sub-question. Sub-questions with no
    evidence are listed explicitly so the model knows to report a gap.
    """
    sq_text: dict[str, Optional[str]] = {sq.sq_id: sq.text for sq in sub_questions}
    by_primary: "OrderedDict[str, list[PackedSpan]]" = OrderedDict(
        (sq.sq_id, []) for sq in sub_questions
    )
    for span in packed.spans:
        by_primary.setdefault(span.sq_ids[0], []).append(span)

    lines: list[str] = []
    for sq_id, spans in by_primary.items():
        lines.append(f"## {sq_id}: {sq_text.get(sq_id) or '(unlisted sub-question)'}")
        if not spans:
            lines.append("(no evidence retrieved for this sub-question)")
        for span in spans:
            where = f" ({span.section})" if span.section else ""
            also = [s for s in span.sq_ids[1:]]
            also_txt = f" [also relevant to: {', '.join(also)}]" if also else ""
            lines.append(f"[{span.eid}] {span.title}{where}{also_txt}")
            lines.append(span.text.strip())
        lines.append("")
    return "\n".join(lines).strip()
