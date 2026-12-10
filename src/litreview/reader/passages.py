"""Candidate papers -> deduplicated papers -> passages.

Two pure functions, no I/O:

  dedup_candidates  the Graph agent returns one record per (paper, sub-question),
                    so a paper found for two sub-questions arrives twice. Keep one
                    copy, remember every sq_id it came from.
  chunk_paper       split each section into passages of about CHUNK_CHARS,
                    cut at sentence ends, overlapping by about OVERLAP_CHARS.
                    Offsets point into the paper's body text, so
                    body_text(paper)[start:end] == passage.text.
"""

import re

from ..schemas import CandidatePaper, Passage

CHUNK_CHARS = 1000
OVERLAP_CHARS = 150

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"'])")


def dedup_candidates(candidates: list[CandidatePaper]) -> tuple[dict[str, CandidatePaper], dict[str, list[str]]]:
    """Returns (corpus_id -> paper, corpus_id -> sq_ids in first-seen order).

    The copy kept is the one with the highest retriever score; if a later
    copy carries full text and the kept one does not, its sections are used.
    """
    papers: dict[str, CandidatePaper] = {}
    sqs: dict[str, list[str]] = {}
    for c in candidates:
        cid = str(c.corpus_id)
        if cid not in papers:
            papers[cid], sqs[cid] = c, [c.sq_id]
            continue
        if c.sq_id not in sqs[cid]:
            sqs[cid].append(c.sq_id)
        kept = papers[cid]
        best = c if c.score > kept.score else kept
        sections = best.sections or kept.sections or c.sections
        abstract = best.abstract or kept.abstract or c.abstract
        papers[cid] = best.model_copy(update={"sections": sections, "abstract": abstract})
    return papers, sqs


def body_text(paper: CandidatePaper) -> str:
    """The text that offsets point into: sections joined by blank lines."""
    return "\n\n".join(s.text for s in paper.sections)


def _sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence in text."""
    spans, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(a, b) for a, b in spans if b > a]


def _windows(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Group sentences into windows of about `size` chars; a sentence longer
    than `size` is cut at word boundaries."""
    pieces: list[tuple[int, int]] = []
    for a, b in _sentences(text):
        while b - a > size:
            cut = text.rfind(" ", a, a + size)
            cut = cut if cut > a else a + size
            pieces.append((a, cut))
            a = cut + 1 if text[cut:cut + 1] == " " else cut
        pieces.append((a, b))

    windows, i = [], 0
    while i < len(pieces):
        j, start = i, pieces[i][0]
        while j + 1 < len(pieces) and pieces[j + 1][1] - start <= size:
            j += 1
        windows.append((start, pieces[j][1]))
        if j + 1 >= len(pieces):
            break
        # Step back over trailing sentences that fit in the overlap.
        nxt = j + 1
        while nxt - 1 > i and pieces[j][1] - pieces[nxt - 1][0] <= overlap:
            nxt -= 1
        i = nxt
    return windows


def chunk_paper(paper: CandidatePaper, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[Passage]:
    """Passages of one paper. A paper with no sections yields its abstract as
    one passage (section 'Abstract', offsets into the abstract)."""
    if not paper.sections:
        if not paper.abstract:
            return []
        return [Passage(corpus_id=paper.corpus_id, title=paper.title, section="Abstract",
                        text=paper.abstract, offsets=(0, len(paper.abstract)))]
    out = []
    for sec in paper.sections:
        for a, b in _windows(sec.text, size, overlap):
            out.append(Passage(corpus_id=paper.corpus_id, title=paper.title, section=sec.heading,
                               text=sec.text[a:b], offsets=(sec.start + a, sec.start + b)))
    return out
