"""PaperFindingBench adapter (roadmap 4.2): candidates -> the scored JSON envelope.

One depth cap, applied after the date filter, identical for both arms and for
LitSearch. Evidence is title + year + abstract in both arms, so the judge sees
the same kind of text whether the paper came from the KG or Semantic Scholar.
"""

from ..schemas import CandidatePaper
from .dates import drop_after_cutoff


def evidence(paper: CandidatePaper, date: str | None) -> str:
    head = f"{paper.title} ({date[:4]})." if date else f"{paper.title}."
    return f"{head} {paper.abstract}".strip() if paper.abstract else head


def to_pfb_output(
    candidates: list[CandidatePaper],
    dates: dict[str, str | None],
    *,
    insertion_date: str | None = None,
    depth: int = 30,
) -> tuple[dict, dict]:
    """Return ({"output": {"results": [...]}}, counts) with order preserved."""
    seen: set[str] = set()
    unique = []
    for paper in candidates:
        if paper.corpus_id not in seen:
            seen.add(paper.corpus_id)
            unique.append(paper)

    if insertion_date:
        kept, counts = drop_after_cutoff(unique, dates, insertion_date)
    else:
        kept, counts = unique, {"kept": len(unique), "dropped": 0, "unknown": 0}

    results = [
        {"paper_id": paper.corpus_id, "markdown_evidence": evidence(paper, dates.get(paper.corpus_id))}
        for paper in kept[:depth]
    ]
    return {"output": {"results": results}}, {**counts, "returned": len(results)}
