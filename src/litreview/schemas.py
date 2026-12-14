"""Shared data contracts for the Writer agent.

Everything that crosses an agent boundary is defined here, so the Reader,
Writer and Citation checker all import the same definitions.

Three groups of models:
  1. Inputs the Writer reads (from the Planner and Reader), and the
     candidate papers the Reader reads (from the Search / Graph agent).
  2. What the LLM is asked to produce (LLMDraft) - no IDs, no evidence map.
  3. What the Writer hands on (Draft) and what the checker sends back.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

ClaimType = Literal["claim", "transition"]
SupportLabel = Literal["supported", "partial", "unsupported"]


# ---------------------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------------------

class SubQuestion(BaseModel):
    """Produced by the Planner."""
    sq_id: str
    text: str


class PaperSection(BaseModel):
    """One section of a paper's full text (an S2ORC / KG :Section)."""
    heading: str
    text: str
    start: int  # character offsets of `text` in the paper's body text
    end: int


class CandidatePaper(BaseModel):
    """Produced by the Search / Graph agent; read by the Reader.

    PROPOSAL (Reader): agree the final fields with the Search and Graph agent
    owners. One record per (paper, sub-question) it was retrieved for, so the
    same corpus_id can appear several times; the Reader deduplicates.
    """
    corpus_id: str
    title: str
    abstract: Optional[str] = None
    sq_id: str                                   # the sub-question it was retrieved for
    score: float = 0.0                           # retriever's score (higher is better)
    source: Literal["search_corpus", "kg_expand"] = "search_corpus"
    edge_path: list[str] = Field(default_factory=list)  # kg_expand only, e.g. ["s2:1", "CITES", "s2:2"]
    sections: list[PaperSection] = Field(default_factory=list)  # full text; empty = abstract only


class Passage(BaseModel):
    """What the get_evidence tool returns: one passage of one paper, scored
    against the query it was asked. The Reader turns kept passages into
    EvidenceSpans by adding the sub-question ID."""
    corpus_id: str
    title: str
    section: Optional[str] = None
    text: str
    offsets: tuple[int, int]  # into the paper's body text (sections joined by "\n\n")
    score: float = 0.0        # reranker relevance, or fused rank score without a reranker

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.corpus_id, self.offsets[0], self.offsets[1])


class RankedPaper(BaseModel):
    """Produced by the Reader: deduplicated candidates re-ranked against the main query."""
    corpus_id: str
    title: str
    rank: int                  # 1 = most relevant
    score: float               # fused (RRF) score of the two signals below
    sq_ids: list[str]          # every sub-question the paper was retrieved for
    passage_score: float = 0.0   # best passage's relevance to the main query
    abstract_score: float = 0.0  # title + abstract relevance to the main query
    n_spans: int = 0             # evidence spans kept from this paper


class EvidenceSpan(BaseModel):
    """Produced by the Reader. One passage from one paper."""
    corpus_id: str
    title: str
    section: Optional[str] = None
    text: str
    offsets: tuple[int, int]
    sq_id: str  # the sub-question this span was retrieved for


class PackedSpan(BaseModel):
    """An EvidenceSpan after packing: deduplicated and given a short local ID."""
    eid: str  # "E1", "E2", ...
    corpus_id: str
    title: str
    section: Optional[str] = None
    text: str
    offsets: tuple[int, int]
    sq_ids: list[str]  # first entry is the primary sub-question


class PackedEvidence(BaseModel):
    spans: list[PackedSpan]
    gaps: list[str] = Field(default_factory=list)  # sq_ids left with no evidence
    dropped_duplicates: int = 0
    dropped_for_budget: int = 0
    est_tokens: int = 0

    @property
    def by_eid(self) -> dict[str, PackedSpan]:
        return {s.eid: s for s in self.spans}

class CandidatePassage(BaseModel):
    """A text passage from one candidate paper, for the Reader."""
    section: Optional[str] = None      # "abstract" for abstract passages
    text: str
    offsets: tuple[int, int]           # KG chunk start/end; abstract = (0, len)


class Candidate(BaseModel):
    """Produced by the KG agent. One paper for the Reader, ranked."""
    corpus_id: str                     # S2ORC corpus id, no "s2:" prefix
    title: str
    sq_ids: list[str]                  # first entry is the primary sub-question
    score: float                       # reciprocal rank fusion over all sub-question lists
    paths: list[str] = Field(default_factory=list)   # "paper_ft", "cites<-s2:123", "s2_search", ...
    passages: list[CandidatePassage] = Field(default_factory=list)  # abstract passage first, if any



# ---------------------------------------------------------------------------
# 2. What the LLM returns (structured output schema)
# ---------------------------------------------------------------------------

class LLMClaim(BaseModel):
    text: str = Field(description="Exactly one sentence.")
    type: ClaimType = Field(
        description="'claim' if the sentence states a fact from the literature; "
                    "'transition' if it only frames or connects and states no fact."
    )
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="IDs from the evidence block (e.g. 'E3') that support this sentence.",
    )


class LLMSection(BaseModel):
    title: str
    sq_ids: list[str] = Field(description="Sub-question IDs this section answers.")
    claims: list[LLMClaim]


class LLMDraft(BaseModel):
    sections: list[LLMSection]
    gaps: list[str] = Field(
        default_factory=list,
        description="Aspects of the question the evidence does not cover. "
                    "Start each note with the sub-question ID, e.g. 'SQ3: ...'.",
    )


class LLMClaimRevision(BaseModel):
    claim_id: str = Field(description="ID of a FLAGGED claim, e.g. 'C7'.")
    action: Literal["revise", "delete"] = Field(
        description="'revise' to rewrite and/or re-cite the claim; "
                    "'delete' if no passage supports it."
    )
    text: str = Field(
        default="",
        description="The new sentence (revise only). Leave empty to keep the "
                    "old wording and change only the citations.",
    )
    type: ClaimType = "claim"
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Evidence IDs supporting the revised sentence (revise only).",
    )


class LLMRevision(BaseModel):
    revisions: list[LLMClaimRevision] = Field(
        description="Exactly one entry per flagged claim. No entries for other claims."
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="New gaps created by deletions. Start each note with the "
                    "sub-question ID, e.g. 'SQ3: ...'.",
    )


# ---------------------------------------------------------------------------
# 3. Writer output (the contract with the Citation checker)
# ---------------------------------------------------------------------------

class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class Claim(BaseModel):
    claim_id: str  # "C1", "C2", ...
    text: str
    type: ClaimType
    evidence_ids: list[str]


class Section(BaseModel):
    section_id: str  # "S1", "S2", ...
    title: str
    sq_ids: list[str]
    claims: list[Claim]


class EvidenceRef(BaseModel):
    """Resolved evidence for one E-ID, so the checker needs no extra lookup."""
    corpus_id: str
    title: str
    section: Optional[str] = None
    offsets: tuple[int, int]
    text: str


class DroppedCitation(BaseModel):
    claim_id: str
    evidence_id: str  # the ID the LLM wrote that did not resolve


class ValidationReport(BaseModel):
    raw_citation_count: int = 0  # citations in the raw LLM output
    dropped_ids: list[DroppedCitation] = Field(default_factory=list)
    uncited_claims: list[str] = Field(default_factory=list)  # claim_ids
    reclassified_transitions: list[str] = Field(default_factory=list)
    invalid_reference_rate: float = 0.0  # computed on the RAW output


class RevisionReport(BaseModel):
    """What the revision pass did. Only present on revision >= 1."""
    flagged: list[str] = Field(default_factory=list)    # claim_ids sent for revision
    revised: list[str] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)
    unrevised: list[str] = Field(default_factory=list)  # flagged, but LLM returned nothing
    ignored: list[str] = Field(default_factory=list)    # LLM tried to edit unflagged claims


class Draft(BaseModel):
    query_id: str
    revision: int  # 0 = first draft, 1 = after the single revision
    sections: list[Section]
    evidence: dict[str, EvidenceRef]  # only E-IDs that are actually cited
    gaps: list[str] = Field(default_factory=list)
    validation: ValidationReport
    usage: Usage  # this pass only (round 0, or the revision call)
    revision_report: Optional[RevisionReport] = None

    def all_claims(self) -> list[Claim]:
        return [c for s in self.sections for c in s.claims]


# ---------------------------------------------------------------------------
# Citation checker output (owned by the checker, defined here so both sides agree)
# ---------------------------------------------------------------------------

class CitationCheck(BaseModel):
    """Does this one span, ON ITS OWN, support the claim? (citation precision)"""
    evidence_id: str
    label: SupportLabel
    rationale: str = ""
    judge_error: bool = False  # judge output unparseable -> label defaulted to "unsupported"


class CheckResult(BaseModel):
    claim_id: str
    label: SupportLabel  # do all cited spans together support the claim? (citation recall)
    per_citation: list[CitationCheck] = Field(default_factory=list)
    rationale: str = ""
    judge_error: bool = False  # True if any judge call for this claim failed to parse


class CheckReport(BaseModel):
    query_id: str
    revision: int
    check_results: list[CheckResult]  # one per factual claim, uncited ones included
    skipped_transitions: list[str] = Field(default_factory=list)  # claim_ids, for spot-checks
    missing_evidence_ids: list[str] = Field(default_factory=list)  # cited but absent from Draft.evidence
    judge_calls: int = 0   # LLM judge calls made (reported as tool calls in budget_used)
    judge_errors: int = 0  # judge calls whose output could not be parsed
    usage: Usage = Field(default_factory=Usage)

    def flagged(self) -> list[CheckResult]:
        return [r for r in self.check_results if r.label != "supported"]
