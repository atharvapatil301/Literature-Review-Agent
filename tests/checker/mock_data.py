"""A hand-built round-0 Draft covering every case the checker must handle.

Made-up text (no real paper quotes). Intended labels:
  C1 supported (single citation)       C2 transition (skipped)
  C3 partial (overgeneralised)         C4 unsupported (off-target span; E9 was dropped by the Writer)
  C5 uncited factual claim             C6 each span partial alone, supported together (joint call)
"""

from litreview.schemas import (
    Claim, Draft, DroppedCitation, EvidenceRef, Section, Usage, ValidationReport,
)


def _ev(cid, title, text, offsets, section="Results"):
    return EvidenceRef(corpus_id=cid, title=title, section=section, offsets=offsets, text=text)


def make_mock_draft() -> Draft:
    return Draft(
        query_id="mock_checker_001",
        revision=0,
        sections=[
            Section(section_id="S1", title="Retrieval quality", sq_ids=["SQ1"], claims=[
                Claim(claim_id="C1", type="claim", evidence_ids=["E1"],
                      text="DenseRet-X improved top-10 retrieval recall from 61.2% to 74.5% on the SciQ-Mock benchmark."),
                Claim(claim_id="C2", type="transition", evidence_ids=[],
                      text="We next turn to how retrieval quality affects the answers that are generated."),
            ]),
            Section(section_id="S2", title="Answer faithfulness", sq_ids=["SQ2"], claims=[
                Claim(claim_id="C3", type="claim", evidence_ids=["E2"],
                      text="Citation-aware decoding reduces hallucinated statements in all scientific domains."),
                Claim(claim_id="C4", type="claim", evidence_ids=["E3"],
                      text="Graph-based retrieval doubles end-to-end answer accuracy over dense retrievers on multi-hop questions."),
                Claim(claim_id="C5", type="claim", evidence_ids=[],
                      text="Most deployed literature-review assistants rely on proprietary language models."),
            ]),
            Section(section_id="S3", title="Efficiency", sq_ids=["SQ3"], claims=[
                Claim(claim_id="C6", type="claim", evidence_ids=["E4", "E5"],
                      text="Span-level caching cut reader latency by 40% and reduced token usage by 25%."),
            ]),
        ],
        evidence={
            "E1": _ev("900000001", "DenseRet-X: A Mock Dense Retriever for Scientific QA",
                      "On the SciQ-Mock benchmark, DenseRet-X improved top-10 retrieval recall from 61.2% to 74.5% "
                      "compared with the BM25 baseline.", (1043, 1201)),
            "E2": _ev("900000002", "Citation-Aware Decoding (fictional)",
                      "In our biomedical experiments, citation-aware decoding reduced hallucinated statements by 18% "
                      "relative to standard decoding. Other domains were not evaluated.", (2210, 2388), "Experiments"),
            "E3": _ev("900000003", "Expanding Retrieval with a Citation Graph (fictional)",
                      "Adding citation-graph expansion increased the number of distinct venues among the papers "
                      "returned from 4.1 to 6.3 per query.", (512, 640), "Analysis"),
            "E4": _ev("900000004", "Caching Strategies for Reader Agents (fictional)",
                      "Span-level caching cut median reader latency by 40% in our pipeline.", (880, 955)),
            "E5": _ev("900000004", "Caching Strategies for Reader Agents (fictional)",
                      "With span-level caching enabled, total token usage was reduced by 25% per query.", (956, 1030)),
        },
        gaps=["SQ4: no evidence available."],
        validation=ValidationReport(
            raw_citation_count=6,
            dropped_ids=[DroppedCitation(claim_id="C4", evidence_id="E9")],
            uncited_claims=["C5"],
            invalid_reference_rate=1 / 6,
        ),
        usage=Usage(input_tokens=1200, output_tokens=300),
    )


INTENDED_LABELS = {"C1": "supported", "C3": "partial", "C4": "unsupported", "C5": "unsupported", "C6": "supported"}
