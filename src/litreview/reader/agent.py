"""The Reader: candidate papers in, ranked papers and evidence spans out.

    dedup -> retrieve -> judge --(some sub-question insufficient, rounds left)--> retrieve
                           |
                           +--(all sufficient, or out of rounds)--> rank -> END

dedup     The Graph agent returns papers per sub-question, so one paper can
          arrive several times. Keep one copy and every sq_id it came with.
retrieve  For each pending sub-question, get_evidence over the papers retrieved
          for it; keep the best k passages, at most MAX_PER_PAPER (3) per paper. After a failed check, the stronger search adds the judge's
          rewrites as extra queries and doubles the rerank pool.
judge     One LLM call (the sufficiency check): drops off-topic passages and
          marks each sub-question sufficient or not, with rewrites if not.
          With llm=None this step is skipped (a pure retrieval pipeline).
rank      Re-rank the deduplicated papers against the MAIN query by fusing
          (RRF) two rankings: best passage relevance, and title+abstract
          relevance. Emit EvidenceSpans in paper-rank order.

budget_used: tokens from the LLM, tool_calls = get_evidence calls plus the
abstract rerank call.
"""

import logging
import time
from typing import Any, Callable, Optional

from langgraph.graph import END, START, StateGraph

from ..schemas import EvidenceSpan, Passage, RankedPaper, SubQuestion, Usage
from ..state import PipelineState, ReaderState
from .passages import dedup_candidates
from .prompts import SUFFICIENCY_INSTRUCTIONS, SufficiencyReport, build_sufficiency_message
from .retrieval import DEFAULT_STRATEGY, K, POOL, Retriever, default_retriever, get_evidence, rrf

log = logging.getLogger(__name__)

MAX_ROUNDS = 2          # retrieve rounds per sub-question: the first, plus one stronger search
# Passages one paper may take of a sub-question's k slots. 3 of 5: one long
# paper cannot fill a sub-question, but two strong papers can, without forcing
# in a third (with 2, most sub-questions had to take their off-topic candidate).
MAX_PER_PAPER = 3
RANK_POOL = 40          # passages scored against the main query when ranking papers
FALLBACK_SQ = "SQ0"     # the whole query, when the Planner gave no sub-questions


def _usage_from(raw_message) -> Usage:
    meta = getattr(raw_message, "usage_metadata", None) or {}
    return Usage(input_tokens=int(meta.get("input_tokens", 0) or 0),
                 output_tokens=int(meta.get("output_tokens", 0) or 0))


def cap_per_paper(passages: list[Passage], k: int, cap: int) -> list[Passage]:
    """Best-first, at most `cap` passages from any one paper, at most k in all.

    Without this, one long on-topic paper can fill every slot of a sub-question
    and a better paper gets no evidence at all."""
    out, per = [], {}
    for p in passages:
        if per.get(p.corpus_id, 0) < cap:
            out.append(p)
            per[p.corpus_id] = per.get(p.corpus_id, 0) + 1
            if len(out) == k:
                break
    return out


def _sub_questions(state: ReaderState) -> list[SubQuestion]:
    return state.get("sub_questions") or [SubQuestion(sq_id=FALLBACK_SQ, text=state["query"])]


def build_reader_graph(llm: Any = None, retriever: Optional[Retriever] = None, *,
                       strategy: str = DEFAULT_STRATEGY, k: int = K, pool: int = POOL,
                       max_rounds: int = MAX_ROUNDS, max_attempts: int = 2,
                       max_per_paper: int = MAX_PER_PAPER):
    """llm: a LangChain chat model for the sufficiency check (see litreview.llm),
    or None to skip it. retriever: backends for get_evidence (default: Cloudflare
    embeddings + Cohere rerank, from .env)."""
    judge_llm = llm.with_structured_output(SufficiencyReport, include_raw=True) if llm is not None else None

    def _retriever() -> Retriever:
        return retriever or default_retriever()

    # ------------------------------------------------------------------ nodes

    def dedup_node(state: ReaderState) -> dict:
        papers, paper_sqs = dedup_candidates(state.get("candidates") or [])
        sqs = _sub_questions(state)
        if not state.get("sub_questions"):          # no plan: every paper serves the whole query
            paper_sqs = {cid: [FALLBACK_SQ] for cid in papers}
        known = {sq.sq_id for sq in sqs}
        unknown = sorted({s for v in paper_sqs.values() for s in v} - known)
        n_in = len(state.get("candidates") or [])
        return {
            "papers": papers, "paper_sqs": paper_sqs,
            "pending": [sq.sq_id for sq in sqs], "passages": {}, "rewrites": {}, "attempts": 0,
            "trace": [{"step": "dedup", "candidates": n_in, "papers": len(papers),
                       "duplicates_removed": n_in - len(papers), "unknown_sq_ids": unknown}],
        }

    def retrieve_node(state: ReaderState) -> dict:
        papers, paper_sqs = state["papers"], state["paper_sqs"]
        passages = dict(state.get("passages") or {})
        stronger = state.get("attempts", 0) > 0
        text_of = {sq.sq_id: sq.text for sq in _sub_questions(state)}
        calls, steps = 0, []
        for sq_id in state.get("pending") or []:
            pool_papers = [p for cid, p in papers.items() if sq_id in paper_sqs.get(cid, [])]
            if not pool_papers:
                passages[sq_id] = []
                steps.append({"sq_id": sq_id, "papers": 0, "found": 0})
                continue
            extra = (state.get("rewrites") or {}).get(sq_id, []) if stronger else []
            cur_pool = pool * 2 if stronger else pool
            # Ask for the whole reranked pool, so the per-paper cap has
            # passages from other papers to fill the slots with.
            found = get_evidence(text_of[sq_id], pool_papers, k=max(cur_pool, k), strategy=strategy,
                                 pool=cur_pool, extra_queries=extra, retriever=_retriever())
            calls += 1
            # Keep what survived the last check, add the new finds, best first.
            merged = {p.key: p for p in passages.get(sq_id, [])}
            for p in found:
                if p.key not in merged or p.score > merged[p.key].score:
                    merged[p.key] = p
            passages[sq_id] = cap_per_paper(sorted(merged.values(), key=lambda p: -p.score),
                                            k, max_per_paper)
            steps.append({"sq_id": sq_id, "papers": len(pool_papers), "found": len(found),
                          "rewrites": extra})
        return {"passages": passages, "attempts": state.get("attempts", 0) + 1, "tool_calls": calls,
                "trace": [{"step": "retrieve", "round": state.get("attempts", 0) + 1,
                           "stronger": stronger, "per_sq": steps}]}

    def judge_node(state: ReaderState) -> dict:
        pending = state.get("pending") or []
        passages = dict(state.get("passages") or {})
        if judge_llm is None:
            return {"pending": [], "trace": [{"step": "judge", "skipped": True}]}

        # Number passages P1.. across the sub-questions being checked.
        numbered: dict[str, list[tuple[str, Passage]]] = {}
        n = 0
        for sq_id in pending:
            numbered[sq_id] = []
            for p in passages.get(sq_id, []):
                n += 1
                numbered[sq_id].append((f"P{n}", p))
        messages = [("system", SUFFICIENCY_INSTRUCTIONS),
                    ("human", build_sufficiency_message(state["query"], _sub_questions(state), numbered))]

        parsed, usage, err = None, Usage(), None
        for _ in range(max_attempts):
            result = judge_llm.invoke(messages)
            u = _usage_from(result.get("raw"))
            usage.input_tokens += u.input_tokens
            usage.output_tokens += u.output_tokens
            parsed = result.get("parsed")
            if parsed is not None and result.get("parsing_error") is None:
                break
            err = str(result.get("parsing_error") or "no parsed output")
            log.warning("Reader sufficiency check failed to parse: %s", err)
            parsed = None
        calls = {"tokens": usage.total_tokens, "llm_calls": max_attempts if parsed is None else 1}

        if parsed is None:   # keep everything, stop searching; visible in the trace
            return {"pending": [], **calls,
                    "trace": [{"step": "judge", "error": err[:300] if err else "unknown"}]}

        verdicts = {v.sq_id: v for v in parsed.verdicts}
        rewrites = dict(state.get("rewrites") or {})
        still, report = [], []
        for sq_id in pending:
            v = verdicts.get(sq_id)
            drop = set(v.off_topic) if v else set()
            kept = [p for pid, p in numbered[sq_id] if pid not in drop]
            dropped = [pid for pid, _ in numbered[sq_id] if pid in drop]
            passages[sq_id] = kept
            ok = v.sufficient if v else True
            has_papers = any(sq_id in s for s in state["paper_sqs"].values())
            if not ok and has_papers:
                still.append(sq_id)
                rewrites[sq_id] = [r for r in (v.rewrites if v else []) if r.strip()][:3]
            report.append({"sq_id": sq_id, "sufficient": ok, "kept": len(kept), "dropped": dropped,
                           "rewrites": v.rewrites if v else []})
        return {"passages": passages, "pending": still, "rewrites": rewrites, **calls,
                "trace": [{"step": "judge", "verdicts": report}]}

    def route(state: ReaderState) -> str:
        if state.get("pending") and state.get("attempts", 0) < max_rounds:
            return "retrieve"
        return "rank"

    def rank_node(state: ReaderState) -> dict:
        papers, paper_sqs = state["papers"], state["paper_sqs"]
        passages = state.get("passages") or {}
        ids = list(papers)
        if not ids:
            return {"ranked_papers": [], "evidence": [], "trace": [{"step": "rank", "papers": 0}]}
        r = _retriever()
        query = state["query"]

        # Signal 1: best passage of each paper against the main query.
        main = get_evidence(query, list(papers.values()), k=RANK_POOL, pool=RANK_POOL,
                            strategy=strategy, retriever=r)
        best: dict[str, float] = {}
        for p in main:
            best[p.corpus_id] = max(best.get(p.corpus_id, 0.0), p.score)
        by_passage = sorted((c for c in ids if c in best), key=lambda c: -best[c])

        # Signal 2: title + abstract against the main query.
        heads = [f"{papers[c].title}\n{papers[c].abstract or ''}" for c in ids]
        abstract = r.rank(query, heads, k=len(ids), pool=len(ids), strategy=strategy)
        abs_score = {ids[i]: s for i, s in abstract}
        by_abstract = [ids[i] for i, _ in abstract]

        fused = dict(rrf([by_passage, by_abstract]))
        order = sorted(ids, key=lambda c: (-fused.get(c, 0.0), ids.index(c)))

        spans_by_paper: dict[str, list[tuple[str, Passage]]] = {}
        sq_order = [sq.sq_id for sq in _sub_questions(state)]
        for sq_id in sq_order:
            for p in passages.get(sq_id, []):
                spans_by_paper.setdefault(p.corpus_id, []).append((sq_id, p))

        ranked, evidence = [], []
        for rank, cid in enumerate(order, 1):
            spans = sorted(spans_by_paper.get(cid, []), key=lambda t: -t[1].score)
            ranked.append(RankedPaper(
                corpus_id=cid, title=papers[cid].title, rank=rank, score=round(fused.get(cid, 0.0), 6),
                sq_ids=paper_sqs.get(cid, []), passage_score=round(best.get(cid, 0.0), 6),
                abstract_score=round(abs_score.get(cid, 0.0), 6), n_spans=len(spans)))
            evidence += [EvidenceSpan(corpus_id=p.corpus_id, title=p.title, section=p.section,
                                      text=p.text, offsets=p.offsets, sq_id=sq_id) for sq_id, p in spans]
        return {"ranked_papers": ranked, "evidence": evidence, "tool_calls": 2,
                "trace": [{"step": "rank", "papers": len(ranked), "spans": len(evidence),
                           "order": order}]}

    # ------------------------------------------------------------------ graph

    g = StateGraph(ReaderState)
    g.add_node("dedup", dedup_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("judge", judge_node)
    g.add_node("rank", rank_node)
    g.add_edge(START, "dedup")
    g.add_edge("dedup", "retrieve")
    g.add_edge("retrieve", "judge")
    g.add_conditional_edges("judge", route, {"retrieve": "retrieve", "rank": "rank"})
    g.add_edge("rank", END)
    return g.compile()


def run_reader(reader_graph, query: str, candidates, sub_questions=None, query_id: str = "") -> dict:
    """Run the Reader on its own. Returns the final ReaderState plus 'seconds'."""
    t = time.perf_counter()
    out = reader_graph.invoke({"query_id": query_id, "query": query,
                               "sub_questions": sub_questions or [], "candidates": candidates,
                               "tokens": 0, "tool_calls": 0, "llm_calls": 0})
    out["seconds"] = round(time.perf_counter() - t, 2)
    return out


def make_reader_node(reader_graph) -> Callable[[PipelineState], dict]:
    """Wrap the compiled subgraph as one node of the team pipeline. Reads the
    Graph agent's ranked_candidates (KG condition) or the Search agent's
    candidates, and writes evidence, read_papers and budget_used."""

    def reader_node(state: PipelineState) -> dict:
        candidates = state.get("ranked_candidates") or state.get("candidates") or []
        out = run_reader(reader_graph, state["query"], candidates,
                         state.get("sub_questions") or [], state.get("query_id", ""))
        return {
            "evidence": out.get("evidence", []),
            "read_papers": out.get("ranked_papers", []),
            "budget_used": {"tokens": out.get("tokens", 0), "tool_calls": out.get("tool_calls", 0)},
        }

    return reader_node

