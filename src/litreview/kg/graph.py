"""KG retrieval subgraph: parse, KG search, grade, API fallback, enrich, and RRF format."""

import logging
import math
import re
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ..schemas import Candidate, CandidatePassage, SubQuestion, Usage
from ..state import PipelineState
from .prompts import (
    GRADE_INSTRUCTIONS,
    PARSE_INSTRUCTIONS,
    GradeResult,
    ParsedItem,
    ParsedQuery,
    build_grade_message,
    build_parse_message,
    build_retry_message,
)

log = logging.getLogger(__name__)

SEED_K = 10
EXPAND_LIMIT = 50
MAX_DF = 500
COUPLED_NORM = 5
EXPAND_DECAY = 0.5
MAX_PASSAGES = 3
GRADE_ABSTRACT_CHARS = 600
MAX_TITLE_LOOKUPS = 20
RRF_K = 60

_DOI_PREFIX = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:)", re.I)
_ARXIV_VERSION = re.compile(r"v\d+$")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]")
_SPACES = re.compile(r"\s+")


class KGState(TypedDict, total=False):
    query: str
    sub_questions: list[SubQuestion]
    parsed: dict[str, ParsedItem]
    kg_hits: dict[str, list[dict]]
    low_sqs: list[str]
    api_hits: dict[str, list[dict]]
    candidates: list[Candidate]
    usage: Usage
    tool_calls: int


def _invoke_structured(llm, schema, instructions: str, user_message: str, usage: Usage):
    structured = llm.with_structured_output(schema, include_raw=True)
    messages = [("system", instructions), ("human", user_message)]
    for attempt in range(2):
        result = structured.invoke(messages)
        meta = getattr(result.get("raw"), "usage_metadata", None) or {}
        usage.input_tokens += meta.get("input_tokens") or 0
        usage.output_tokens += meta.get("output_tokens") or 0
        parsed = result.get("parsed")
        error = result.get("parsing_error")
        if parsed is not None and error is None:
            return parsed
        if attempt == 0:
            messages.append(("human", build_retry_message(str(error or "no parsed output"))))
    return None


def _copy_usage(state: KGState) -> Usage:
    prior = state.get("usage")
    return prior.model_copy() if prior is not None else Usage()


def parse_node(state: KGState, llm) -> KGState:
    query = state["query"]
    questions = state.get("sub_questions") or [SubQuestion(sq_id="SQ0", text=query)]
    usage = _copy_usage(state)
    parsed = _invoke_structured(
        llm, ParsedQuery, PARSE_INSTRUCTIONS, build_parse_message(query, questions), usage,
    )
    items = {item.sq_id: item for item in parsed.items} if parsed is not None else {}

    return {
        "sub_questions": questions,
        "parsed": {
            sq.sq_id: items.get(sq.sq_id) or ParsedItem(sq_id=sq.sq_id, keywords=sq.text)
            for sq in questions
        },
        "usage": usage,
    }


def _hit(row: dict, is_paper: bool, score: float, paths: list[str]) -> dict:
    work_id = row["work_id"]
    abstract = row.get("abstract")
    return {
        "work_id": work_id,
        "corpus_id": work_id.removeprefix("s2:") if is_paper else None,
        "title": row.get("title"),
        "abstract": abstract,
        "doi": row.get("doi"),
        "arxiv_id": row.get("arxiv_id"),
        "is_paper": is_paper,
        "kg_score": score,
        "paths": paths,
        "passages": (
            [CandidatePassage(section="abstract", text=abstract, offsets=(0, len(abstract)))]
            if abstract else []
        ),
    }


def _search(item: ParsedItem, kg, top_k: int) -> tuple[list[dict], int]:
    if top_k <= 0:
        return [], 0
    keywords = item.keywords.strip()
    names = [name for name in item.entities if name.strip()]
    calls = 0
    hits = {}
    if keywords:
        papers = kg.paper_seeds(keywords, SEED_K)
        calls += 1
        scale = max((row["score"] for row in papers), default=0) or 1
        for row in papers:
            hits[row["work_id"]] = _hit(row, True, row["score"] / scale, ["paper_ft"])
    if names:
        entities = kg.entity_seeds(names, MAX_DF, SEED_K)
        calls += 1
        for row in entities:
            paths = [f"entity_ft:{name}" for name in sorted(set(row["via"]))]
            hit = hits.get(row["work_id"])
            if hit is None:
                hits[row["work_id"]] = _hit(row, True, row["score"], paths)
            else:
                hit["kg_score"] = max(hit["kg_score"], row["score"])
                hit["paths"].extend(paths)
    if not hits:
        return [], calls

    # Expansion always uses the original seed scores, never an accumulated score.
    seed_scores = {work_id: hit["kg_score"] for work_id, hit in hits.items()}
    seed_ids = list(seed_scores)
    for edge in ("cites", "cited_by", "coupled", "concept"):
        rows = kg.expand(seed_ids, edge, EXPAND_LIMIT, coupled_norm=COUPLED_NORM, max_df=MAX_DF)
        calls += 1
        for row in rows:
            work_id = row["work_id"]
            if work_id not in hits:
                hits[work_id] = _hit(row, row["is_paper"], 0.0, [])
            hit = hits[work_id]
            hit["kg_score"] += EXPAND_DECAY * seed_scores[row["seed"]] * row["w"]
            hit["paths"].append(f"{edge}<-{row['seed']}")

    ranked = sorted(hits.values(), key=lambda hit: (-hit["kg_score"], hit["work_id"]))[:top_k]
    paper_ids = [hit["work_id"] for hit in ranked if hit["is_paper"]]
    if keywords and paper_ids:
        chunks = kg.passages(paper_ids, keywords, MAX_PASSAGES)
        calls += 1
        for chunk in chunks:
            hits[chunk["work_id"]]["passages"].append(CandidatePassage(
                section=chunk["section"], text=chunk["text"], offsets=(chunk["start"], chunk["end"]),
            ))
    return ranked, calls


def kg_search_node(state: KGState, kg, *, top_k: int) -> KGState:
    hits_by_sq = {}
    calls = state.get("tool_calls", 0)
    for sq_id, item in state["parsed"].items():
        hits_by_sq[sq_id], used = _search(item, kg, top_k)
        calls += used
    return {"kg_hits": hits_by_sq, "tool_calls": calls}


def grade_node(state: KGState, llm, *, min_relevant: int = 3) -> KGState:
    usage = _copy_usage(state)
    kg_hits = state.get("kg_hits") or {}
    filtered: dict[str, list[dict]] = {}
    low_sqs: list[str] = []

    for sq in state["sub_questions"]:
        hits = kg_hits.get(sq.sq_id, [])
        if not hits:
            filtered[sq.sq_id] = []
            low_sqs.append(sq.sq_id)
            continue
        verdict = _invoke_structured(
            llm,
            GradeResult,
            GRADE_INSTRUCTIONS,
            build_grade_message(sq, hits, GRADE_ABSTRACT_CHARS),
            usage,
        )
        if verdict is None:
            # CRAG ambiguous action: keep hits and also search external APIs.
            filtered[sq.sq_id] = list(hits)
            low_sqs.append(sq.sq_id)
            continue
        wanted = set(verdict.relevant)
        kept = [hit for i, hit in enumerate(hits, start=1) if f"P{i}" in wanted]
        filtered[sq.sq_id] = kept
        if sum(1 for hit in kept if hit.get("corpus_id")) < min_relevant:
            low_sqs.append(sq.sq_id)

    return {"kg_hits": filtered, "low_sqs": low_sqs, "usage": usage}


def api_search_node(state: KGState, s2, *, top_k: int = 20) -> KGState:
    parsed = state["parsed"]
    target_sqs = state["low_sqs"] if "low_sqs" in state else list(parsed)
    api_hits = dict(state.get("api_hits") or {})
    calls = state.get("tool_calls", 0)

    for sq_id in target_sqs:
        item = parsed[sq_id]
        raw_hits = s2.search(item.keywords, limit=top_k)
        calls += 1
        adapted = []
        for hit in raw_hits:
            abstract = hit.get("abstract")
            adapted.append({
                **hit,
                "paths": list(hit.get("paths") or hit.get("via") or ["s2_search"]),
                "passages": (
                    [CandidatePassage(section="abstract", text=abstract, offsets=(0, len(abstract)))]
                    if abstract else []
                ),
            })
        api_hits[sq_id] = adapted

    return {"api_hits": api_hits, "tool_calls": calls}


def route_after_parse(state: KGState, *, use_kg: bool) -> str:
    return "kg_search" if use_kg else "api_search"


def route_after_grade(state: KGState) -> str:
    return "api_search" if state.get("low_sqs") else "enrich"


def _norm_title(title: str) -> str:
    return _SPACES.sub(" ", _NON_ALNUM.sub("", title.lower())).strip()


def _strip_arxiv(arxiv_id: str | None) -> str | None:
    if not arxiv_id:
        return None
    cleaned = _ARXIV_VERSION.sub("", arxiv_id.strip())
    return cleaned or None


def _batch_id_for(hit: dict) -> str | None:
    work_id = hit.get("work_id") or ""
    doi = hit.get("doi") or (work_id.removeprefix("doi:") if work_id.startswith("doi:") else None)
    if doi:
        cleaned = _DOI_PREFIX.sub("", doi.strip()).lower()
        if cleaned:
            return f"DOI:{cleaned}"
    arxiv_id = _strip_arxiv(
        hit.get("arxiv_id") or (work_id.removeprefix("arxiv:") if work_id.startswith("arxiv:") else None)
    )
    return f"ARXIV:{arxiv_id}" if arxiv_id else None


def _with_abstract(hit: dict, abstract: str) -> dict:
    passages = list(hit.get("passages") or [])
    if not any(p.section == "abstract" for p in passages):
        passages.insert(0, CandidatePassage(section="abstract", text=abstract, offsets=(0, len(abstract))))
    return {**hit, "abstract": abstract, "passages": passages}


def enrich_node(state: KGState, s2, arxiv) -> KGState:
    calls = state.get("tool_calls", 0)
    kg_hits = {sq: [dict(h) for h in hits] for sq, hits in (state.get("kg_hits") or {}).items()}
    api_hits = {sq: [dict(h) for h in hits] for sq, hits in (state.get("api_hits") or {}).items()}

    batch_reqs: list[tuple[str, str]] = []
    title_reqs: list[tuple[str, str]] = []
    seen_works: set[str] = set()
    for hits in (*kg_hits.values(), *api_hits.values()):
        for hit in hits:
            wid = hit.get("work_id") or ""
            if hit.get("corpus_id") or wid in seen_works:
                continue
            seen_works.add(wid)
            if bid := _batch_id_for(hit):
                batch_reqs.append((wid, bid))
            elif (title := (hit.get("title") or "").strip()) and len(title_reqs) < MAX_TITLE_LOOKUPS:
                title_reqs.append((wid, title))

    resolved: dict[str, dict] = {}
    if batch_reqs:
        calls += math.ceil(len(batch_reqs) / 500)
        for (wid, _), res in zip(batch_reqs, s2.batch([bid for _, bid in batch_reqs])):
            if res and res.get("corpus_id"):
                resolved[wid] = res

    for wid, title in title_reqs:
        calls += 1
        res = s2.match_title(title)
        if res and res.get("corpus_id") and _norm_title(res.get("title") or "") == _norm_title(title):
            resolved[wid] = res

    def _apply_resolution(hit: dict) -> dict:
        if hit.get("corpus_id"):
            return hit
        res = resolved.get(hit.get("work_id") or "")
        if not res:
            return hit
        merged = {
            **hit,
            "corpus_id": res["corpus_id"],
            "title": hit.get("title") or res.get("title"),
            "doi": hit.get("doi") or res.get("doi"),
            "arxiv_id": _strip_arxiv(hit.get("arxiv_id") or res.get("arxiv_id")),
        }
        if not merged.get("abstract") and res.get("abstract"):
            merged = _with_abstract(merged, res["abstract"])
        return merged

    for sq in kg_hits:
        kg_hits[sq] = [_apply_resolution(h) for h in kg_hits[sq]]
    for sq in api_hits:
        api_hits[sq] = [_apply_resolution(h) for h in api_hits[sq]]

    arxiv_ids: list[str] = []
    seen_arxiv: set[str] = set()
    for hits in (*kg_hits.values(), *api_hits.values()):
        for hit in hits:
            if not hit.get("corpus_id") or hit.get("abstract"):
                continue
            if aid := _strip_arxiv(hit.get("arxiv_id")):
                if aid not in seen_arxiv:
                    seen_arxiv.add(aid)
                    arxiv_ids.append(aid)

    arxiv_abstracts: dict[str, str] = {}
    if arxiv_ids:
        calls += math.ceil(len(arxiv_ids) / 10)
        arxiv_abstracts = arxiv.abstracts(arxiv_ids)

    dropped = 0

    def _finalize(hits: list[dict]) -> list[dict]:
        nonlocal dropped
        kept = []
        for hit in hits:
            if not hit.get("corpus_id"):
                dropped += 1
                continue
            aid = _strip_arxiv(hit.get("arxiv_id"))
            if not hit.get("abstract") and aid and aid in arxiv_abstracts:
                hit = _with_abstract(hit, arxiv_abstracts[aid])
            kept.append(hit)
        return kept

    for sq in kg_hits:
        kg_hits[sq] = _finalize(kg_hits[sq])
    for sq in api_hits:
        api_hits[sq] = _finalize(api_hits[sq])

    if dropped:
        log.info("enrich dropped %d unresolved candidate(s)", dropped)
    return {"kg_hits": kg_hits, "api_hits": api_hits, "tool_calls": calls}


def format_node(state: KGState) -> KGState:
    kg_hits = state.get("kg_hits") or {}
    api_hits = state.get("api_hits") or {}
    sq_order = list(dict.fromkeys([
        *(sq.sq_id for sq in state.get("sub_questions") or []),
        *kg_hits,
        *api_hits,
    ]))

    merged: dict[str, dict] = {}
    for sq_id in sq_order:
        for lst in (kg_hits.get(sq_id, ()), api_hits.get(sq_id, ())):
            for rank, hit in enumerate(lst, start=1):
                cid = hit.get("corpus_id")
                if not cid:
                    continue
                entry = merged.setdefault(cid, {
                    "corpus_id": cid,
                    "title": hit.get("title") or "",
                    "score": 0.0,
                    "sq_ranks": {},
                    "paths": [],
                    "passages": [],
                    "_seen_passages": set(),
                })
                entry["score"] += 1.0 / (RRF_K + rank)
                if not entry["title"] and hit.get("title"):
                    entry["title"] = hit["title"]
                prev_rank = entry["sq_ranks"].get(sq_id)
                if prev_rank is None or rank < prev_rank:
                    entry["sq_ranks"][sq_id] = rank
                for path in hit.get("paths") or ():
                    if path not in entry["paths"]:
                        entry["paths"].append(path)
                for p in hit.get("passages") or ():
                    key = (p.section, p.offsets)
                    if key not in entry["_seen_passages"]:
                        entry["_seen_passages"].add(key)
                        entry["passages"].append(p)

    candidates = []
    for entry in merged.values():
        sq_ids = sorted(entry["sq_ranks"], key=lambda sid: (entry["sq_ranks"][sid], sid))
        passages = sorted(entry["passages"], key=lambda p: 0 if p.section == "abstract" else 1)
        candidates.append(Candidate(
            corpus_id=entry["corpus_id"],
            title=entry["title"],
            sq_ids=sq_ids,
            score=entry["score"],
            paths=entry["paths"],
            passages=passages,
        ))
    candidates.sort(key=lambda c: (-c.score, c.corpus_id))
    return {"candidates": candidates}


def build_kg_graph(
    llm,
    kg,
    s2,
    arxiv,
    use_kg: bool = True,
    top_k: int = 20,
    min_relevant: int = 3,
):
    g = StateGraph(KGState)
    g.add_node("parse", lambda s: parse_node(s, llm))
    g.add_node("kg_search", lambda s: kg_search_node(s, kg, top_k=top_k))
    g.add_node("grade", lambda s: grade_node(s, llm, min_relevant=min_relevant))
    g.add_node("api_search", lambda s: api_search_node(s, s2, top_k=top_k))
    g.add_node("enrich", lambda s: enrich_node(s, s2, arxiv))
    g.add_node("format", format_node)

    g.add_edge(START, "parse")
    g.add_conditional_edges(
        "parse",
        lambda s: route_after_parse(s, use_kg=use_kg),
        {"kg_search": "kg_search", "api_search": "api_search"},
    )
    g.add_edge("kg_search", "grade")
    g.add_conditional_edges(
        "grade",
        route_after_grade,
        {"api_search": "api_search", "enrich": "enrich"},
    )
    g.add_edge("api_search", "enrich")
    g.add_edge("enrich", "format")
    g.add_edge("format", END)
    return g.compile()


def make_kg_node(graph) -> Callable[[PipelineState], dict]:
    """Wrap the compiled KG subgraph as one node of the pipeline graph."""

    def kg_node(state: PipelineState) -> dict:
        out = graph.invoke({
            "query": state["query"],
            "sub_questions": state.get("sub_questions") or [],
        })
        usage = out.get("usage") or Usage()
        return {
            "candidates": out["candidates"],
            "budget_used": {
                "tokens": usage.total_tokens,
                "tool_calls": out.get("tool_calls", 0),
            },
        }

    return kg_node
