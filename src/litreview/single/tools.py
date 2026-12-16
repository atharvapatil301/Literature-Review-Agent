"""The single agent's tools. Each one runs the multi-agent arm's own code.

  search_kg                KG agent: kg_search_node -> enrich_node -> format_node (KG arm only)
  search_semantic_scholar  KG agent: api_search_node -> enrich_node -> format_node
  get_evidence             Reader: get_evidence + cap_per_paper, the stronger search on a retry
  verify_citation          Citation checker: CitationChecker with the same LLMVerifier judge

What the multi-agent arm does with an LLM call between these steps (parsing a
sub-question into keywords, grading hits, the sufficiency check, writing,
revising) the single agent does in its own reasoning, following the same role
instructions (see prompts.py).

Both search tools apply the pipeline's date filter (drop_after_cutoff) before
the agent sees any result, and every tool counts its tool calls the way the
multi-agent nodes do, so budget_used is comparable across arms.
"""

import logging
from typing import Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..checker.checker import CitationChecker
from ..kg.graph import api_search_node, enrich_node, format_node, kg_search_node
from ..kg.prompts import ParsedItem
from ..pipeline.dates import drop_after_cutoff
from ..reader.agent import MAX_PER_PAPER, cap_per_paper
from ..reader.retrieval import DEFAULT_STRATEGY, K, POOL, get_evidence
from ..schemas import (
    CandidatePaper, Claim, Draft, EvidenceRef, Section, SubQuestion, Usage, ValidationReport,
)
from .session import ResearchSession, UnknownSubQuestion

log = logging.getLogger(__name__)

TOP_K = 20             # results per search, as the KG agent's top_k default
PREVIEW_CHARS = 300    # abstract characters shown per search result


# ---------------------------------------------------------------- argument schemas

class KGSearchArgs(BaseModel):
    sub_question: str = Field(description="The sub-question this search serves: its full text "
                                          "the first time, or its ID (e.g. SQ1) after that.")
    keywords: str = Field(description="A short keyword phrase to search for.")
    entities: list[str] = Field(default_factory=list,
                                description="Method, dataset, task, metric or model names; may be empty.")


class S2SearchArgs(BaseModel):
    sub_question: str = Field(description="The sub-question this search serves: its full text "
                                          "the first time, or its ID (e.g. SQ1) after that.")
    keywords: str = Field(description="A short keyword phrase to search for.")


class EvidenceArgs(BaseModel):
    sub_question: str = Field(description="The sub-question to read for: its ID (e.g. SQ1) or full text.")
    corpus_ids: list[str] = Field(
        default_factory=list,
        description="Corpus IDs of the relevant papers to read. Empty = every paper found for this sub-question.",
    )
    extra_queries: list[str] = Field(
        default_factory=list,
        description="Up to 3 rewrites for a second, stronger read when the first passages were not sufficient.",
    )


class VerifyArgs(BaseModel):
    claim: str = Field(description="One sentence of your draft, without citation markers.")
    evidence_ids: list[str] = Field(description="The evidence IDs cited for it, e.g. ['E3', 'E5'].")


# ---------------------------------------------------------------- formatting

def _preview(text: Optional[str], n: int = PREVIEW_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


SEARCH_FAILED = ("Semantic Scholar did not answer this search (rate limit or outage), so it "
                 "returned nothing; this says nothing about whether such papers exist. Do not "
                 "retry it with other keywords. Continue with the papers you already have, or "
                 "report the sub-question as a gap.")


def format_search_results(sq: SubQuestion, papers: list[CandidatePaper], dropped: int,
                          failed: bool = False) -> str:
    if failed and not papers:
        return f'Results for {sq.sq_id} ("{sq.text}"): {SEARCH_FAILED}'
    head = f'Results for {sq.sq_id} ("{sq.text}"): {len(papers)} papers'
    if dropped:
        head += f" ({dropped} published after the benchmark cutoff were removed)"
    lines = [head + "."]
    for i, p in enumerate(papers, start=1):
        text = "full text available" if p.sections else "abstract only"
        lines.append(f"{i}. [corpus_id {p.corpus_id}] {p.title} ({text})")
        if p.abstract:
            lines.append(f"   {_preview(p.abstract)}")
    if not papers:
        lines.append("No papers found. Try different keywords.")
    return "\n".join(lines)


def format_passages(sq: SubQuestion, spans) -> str:
    if not spans:
        return f"No passages found for {sq.sq_id}."
    lines = [f"Passages for {sq.sq_id} ({sq.text}):"]
    for s in spans:
        lines.append(f"[{s.eid}] {s.title} | {s.section or '-'}\n{s.text.strip()}")
    return "\n\n".join(lines)


# ---------------------------------------------------------------- the tools

def make_tools(
    session: ResearchSession,
    *,
    s2,
    arxiv,
    verifier,
    kg=None,
    use_kg: bool = False,
    retriever=None,
    strategy: str = DEFAULT_STRATEGY,
    top_k: int = TOP_K,
    k: int = K,
    pool: int = POOL,
) -> list[StructuredTool]:
    """The tools for one question. search_kg is included only when use_kg is True."""
    if use_kg and kg is None:
        raise ValueError("use_kg=True needs a knowledge-graph client.")
    checker = CitationChecker(verifier)

    def _failed_requests() -> int:
        return getattr(s2, "failed_requests", 0)

    def _finish(sq: SubQuestion, kg_hits=None, api_hits=None, failed: bool = False) -> str:
        """enrich -> format -> date filter -> record, exactly as after the KG agent's searches."""
        state = {
            "sub_questions": [sq],
            "kg_hits": {sq.sq_id: kg_hits} if kg_hits is not None else {},
            "api_hits": {sq.sq_id: api_hits} if api_hits is not None else {},
            "tool_calls": 0,
        }
        enriched = enrich_node(state, s2, arxiv)
        session.tool_calls += enriched.get("tool_calls", 0)
        state.update(enriched)
        candidates = format_node(state)["candidates"]
        dropped = 0
        if session.insertion_date and candidates:
            dates = s2.dates([c.corpus_id for c in candidates])
            candidates, counts = drop_after_cutoff(candidates, dates, session.insertion_date)
            session.add_date_counts(counts)
            dropped = counts["dropped"]
        else:
            session.add_date_counts({"kept": len(candidates)})
        return format_search_results(sq, session.add_candidates(candidates), dropped, failed)

    def search_kg(sub_question: str, keywords: str, entities: Optional[list[str]] = None) -> str:
        with session.lock:
            try:
                sq = session.sub_question(sub_question)
            except UnknownSubQuestion as e:
                return str(e)
            item = ParsedItem(sq_id=sq.sq_id, keywords=keywords or sq.text, entities=entities or [])
            out = kg_search_node({"parsed": {sq.sq_id: item}, "tool_calls": 0}, kg, top_k=top_k)
            session.tool_calls += out.get("tool_calls", 0)
            return _finish(sq, kg_hits=out["kg_hits"].get(sq.sq_id, []))

    def search_semantic_scholar(sub_question: str, keywords: str) -> str:
        with session.lock:
            try:
                sq = session.sub_question(sub_question)
            except UnknownSubQuestion as e:
                return str(e)
            item = ParsedItem(sq_id=sq.sq_id, keywords=keywords or sq.text)
            before = _failed_requests()
            out = api_search_node({"parsed": {sq.sq_id: item}, "tool_calls": 0}, s2, top_k=top_k)
            session.tool_calls += out.get("tool_calls", 0)
            failed = _failed_requests() > before
            if failed:
                session.failed_searches += 1
            return _finish(sq, api_hits=out["api_hits"].get(sq.sq_id, []), failed=failed)

    def get_evidence_tool(sub_question: str, corpus_ids: Optional[list[str]] = None,
                          extra_queries: Optional[list[str]] = None) -> str:
        with session.lock:
            try:
                sq = session.sub_question(sub_question)
            except UnknownSubQuestion as e:
                return str(e)
            ids = [str(c).strip() for c in corpus_ids or [] if str(c).strip()]
            unknown = [c for c in ids if c not in session.papers]
            if ids:
                papers = [session.papers[c] for c in ids if c in session.papers]
            else:
                papers = [p for p in session.papers.values() if sq.sq_id in p.sq_ids]
            if not papers:
                return (f"No papers to read for {sq.sq_id}. Search first, then pass corpus IDs "
                        "from the search results.")
            extra = [q for q in (extra_queries or []) if q.strip()][:3]
            cur_pool = pool * 2 if extra else pool   # the Reader's stronger search
            found = get_evidence(sq.text, papers, k=max(cur_pool, k), pool=cur_pool,
                                 strategy=strategy, extra_queries=extra, retriever=retriever)
            session.tool_calls += 1
            kept = cap_per_paper(sorted(found, key=lambda p: -p.score), k, MAX_PER_PAPER)
            text = format_passages(sq, session.add_passages(kept, sq.sq_id))
            if unknown:
                text += f"\n\n(Not found among your search results, skipped: {', '.join(unknown)})"
            return text

    def verify_citation(claim: str, evidence_ids: list[str]) -> str:
        with session.lock:
            ids = list(dict.fromkeys(str(e).strip().upper() for e in evidence_ids or []))
            missing = [e for e in ids if e not in session.spans]
            known = [e for e in ids if e in session.spans]
            if not known:
                return ("unsupported: none of these evidence IDs exist "
                        f"({', '.join(ids) or 'none given'}). Cite IDs returned by get_evidence.")
            evidence = {
                e: EvidenceRef(corpus_id=s.corpus_id, title=s.title, section=s.section,
                               offsets=s.offsets, text=s.text)
                for e in known for s in [session.spans[e]]
            }
            draft = Draft(
                query_id=session.query_id, revision=0,
                sections=[Section(section_id="S1", title="check", sq_ids=[],
                                  claims=[Claim(claim_id="C1", text=claim, type="claim", evidence_ids=known)])],
                evidence=evidence, validation=ValidationReport(), usage=Usage(),
            )
            report = checker.check(draft)
            session.add_judge_usage(report.usage, report.judge_calls)
            result = report.check_results[0]
            per = ", ".join(f"{c.evidence_id}={c.label}" for c in result.per_citation)
            text = f"{result.label} (per citation: {per})"
            if result.rationale:
                text += f". {result.rationale}"
            if missing:
                text += f" (Unknown IDs ignored: {', '.join(missing)})"
            return text

    tools = []
    if use_kg:
        tools.append(StructuredTool.from_function(
            func=search_kg, name="search_kg", args_schema=KGSearchArgs,
            description="Search the knowledge graph of computer-science papers for one sub-question. "
                        "Returns ranked papers with corpus IDs and abstracts; papers found here "
                        "usually have full text.",
        ))
    tools.append(StructuredTool.from_function(
        func=search_semantic_scholar, name="search_semantic_scholar", args_schema=S2SearchArgs,
        description="Search Semantic Scholar for one sub-question. Returns ranked papers with "
                    "corpus IDs and abstracts (abstract only, no full text).",
    ))
    tools.append(StructuredTool.from_function(
        func=get_evidence_tool, name="get_evidence", args_schema=EvidenceArgs,
        description="Read the papers found for one sub-question and return the passages most "
                    "relevant to it, each with an evidence ID (E1, E2, ...) to cite.",
    ))
    tools.append(StructuredTool.from_function(
        func=verify_citation, name="verify_citation", args_schema=VerifyArgs,
        description="Check whether the cited passages support one sentence of your draft. "
                    "Returns supported, partial or unsupported, per citation and overall, with a reason.",
    ))
    return tools
