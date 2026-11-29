"""Render a Draft into the answer format of AstaBench's ScholarQA-CS2 task.

Target format (from the AstaBench paper/docs and Ai2's example outputs):

    {"sections": [
        {"title": "...",
         "text": "Claim one [1]. Claim two [1][2].",
         "citations": [
             {"id": "[1]", "title": "Paper title", "snippets": ["verbatim excerpt", ...]}
         ]}
    ]}

Rules the scorer relies on:
  - every citation "id" appears exactly in that section's "text";
  - "snippets" are verbatim excerpts from the cited paper. The citation-precision
    judge uses them, and a citation without a quote gets only half credit.
    Our evidence spans are exactly that, so we pass them through unchanged.

Citation IDs are per PAPER, numbered by first appearance across the whole
report ([1], [2], ...), so the same paper keeps the same number in every
section. Each section lists only the papers it cites, with only the spans it
used from them.

Gap notes are kept in the Draft for analysis but left out of the answer by
default: they are not answer content, and the answer-precision judge may count
them as irrelevant paragraphs.
"""

import json
import re
from typing import Optional

from pydantic import BaseModel

from ..schemas import Draft
from .llm_generator import WRITER_ERROR_PREFIX


class SQACitation(BaseModel):
    id: str
    title: Optional[str] = None
    snippets: list[str]


class SQASection(BaseModel):
    title: str
    text: str
    citations: list[SQACitation]


class SQAResponse(BaseModel):
    sections: list[SQASection]


_END_PUNCT = re.compile(r"([.!?]+[\"')\]]*)\s*$")
_LEFTOVER_EID = re.compile(r"\s*\[\s*E\d+(?:\s*,\s*E\d+)*\s*\]", re.IGNORECASE)
_SQ_PREFIX = re.compile(r"^\s*SQ\d+\s*:\s*")


def attach_markers(sentence: str, markers: list[str]) -> str:
    """'A result.' + ['[1]', '[2]'] -> 'A result [1][2].'"""
    sentence = sentence.strip()
    if not markers:
        return sentence
    tag = "".join(markers)
    m = _END_PUNCT.search(sentence)
    if m:
        return f"{sentence[:m.start()].rstrip()} {tag}{m.group(1)}"
    return f"{sentence} {tag}"


def render_sqa(draft: Draft, include_gaps: bool = False) -> SQAResponse:
    paper_ids: dict[str, str] = {}  # corpus_id -> "[n]", shared across sections
    sections: list[SQASection] = []

    for sec in draft.sections:
        sentences: list[str] = []
        cites: dict[str, SQACitation] = {}  # corpus_id -> citation, in order of use
        for claim in sec.claims:
            markers: list[str] = []
            for eid in claim.evidence_ids:
                ref = draft.evidence.get(eid)
                if ref is None:
                    continue
                cid = paper_ids.setdefault(ref.corpus_id, f"[{len(paper_ids) + 1}]")
                if cid not in markers:
                    markers.append(cid)
                cit = cites.setdefault(
                    ref.corpus_id, SQACitation(id=cid, title=ref.title, snippets=[])
                )
                snippet = ref.text.strip()
                if snippet and snippet not in cit.snippets:
                    cit.snippets.append(snippet)
            # defensive: remove any [E3]-style markers the model wrote into the text
            text = _LEFTOVER_EID.sub("", claim.text)
            sentences.append(attach_markers(text, markers))
        if sentences:
            sections.append(SQASection(
                title=sec.title, text=" ".join(sentences), citations=list(cites.values()),
            ))

    if include_gaps:
        notes = [_SQ_PREFIX.sub("", g).strip() for g in draft.gaps
                 if not g.startswith(WRITER_ERROR_PREFIX)]
        notes = [n if n.endswith((".", "!", "?")) else n + "." for n in notes if n]
        if notes:
            sections.append(SQASection(
                title="Limitations of the available evidence",
                text=" ".join(notes), citations=[],
            ))

    return SQAResponse(sections=sections)


def to_sqa_dict(draft: Draft, include_gaps: bool = False) -> dict:
    return render_sqa(draft, include_gaps).model_dump()


def to_sqa_json(draft: Draft, include_gaps: bool = False, indent: Optional[int] = None) -> str:
    return json.dumps(to_sqa_dict(draft, include_gaps), indent=indent, ensure_ascii=False)
