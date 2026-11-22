"""Hand-built inputs covering the edge cases the Writer must handle."""

from litreview.schemas import EvidenceSpan, SubQuestion

QUERY_ID = "mock_001"
QUERY = "What methods reduce hallucinated citations in retrieval-augmented LLMs?"

SUB_QUESTIONS = [
    SubQuestion(sq_id="SQ1", text="Which retrieval strategies reduce fabricated citations?"),
    SubQuestion(sq_id="SQ2", text="How is citation quality evaluated?"),
    SubQuestion(sq_id="SQ3", text="What do self-consistency checks catch?"),  # no evidence
]


def span(cid, sq, text, offsets, title=None, section="Results"):
    return EvidenceSpan(corpus_id=cid, title=title or f"Paper {cid}", section=section,
                        text=text, offsets=offsets, sq_id=sq)


EVIDENCE = [
    span("101", "SQ1", "Grounding generation in retrieved full text lowered unsupported statements.", (0, 80)),
    # exact repeat of the span above, retrieved again for SQ2
    span("101", "SQ2", "Grounding generation in retrieved full text lowered unsupported statements.", (0, 80)),
    # contained inside the first span (same paper, offsets inside 0-80)
    span("101", "SQ1", "retrieved full text lowered unsupported", (20, 60)),
    span("102", "SQ1", "Citation-graph traversal increased recall of relevant papers.", (100, 160)),
    span("201", "SQ2", "ALCE measures citation recall and precision using an NLI model.", (5, 70)),
    span("202", "SQ2", "Generative search engines fully supported about half their sentences.", (300, 370)),
]
