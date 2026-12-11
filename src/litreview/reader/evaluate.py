"""Scoring the Reader, in the style of DADA2/rag/evaluate.py.

The question every metric asks: are the passages the Reader pulled about the
MAIN research query? An LLM judge labels each returned span

    relevant    the passage is about what the query asks
    partial     related background, or about the topic only in part
    irrelevant  off topic

and only the returned spans are judged (no gold set, so no recall). From the
labels, per query:

  precision        share of returned spans labelled relevant
  precision_soft   share labelled relevant or partial
  mrr              1 / rank of the first relevant span, in the order the
                   Reader hands spans to the Writer (paper rank, then score)
  paper_p@3        of the 3 top-ranked papers, the share with a relevant span
  paper_mrr        1 / rank of the first paper with a relevant span

plus what the run cost: tokens, tool calls, LLM calls, retries (sub-questions
the agent searched again), seconds.

Judge verdicts are cached per (query, span), so comparing strategies that
return the same span judges it once.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from ..schemas import CandidatePaper, EvidenceSpan, PaperSection, RankedPaper, SubQuestion

Label = Literal["relevant", "partial", "irrelevant"]

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "reader" / "fixtures"


# ---------------------------------------------------------------- the eval set

def load_papers(path: Optional[str] = None) -> dict[str, dict]:
    """corpus_id -> paper record (title, abstract, sections) from papers.json."""
    data = json.loads(Path(path or FIXTURES / "papers.json").read_text(encoding="utf-8"))
    return {p["corpus_id"]: p for p in data}


def load_evalset(path: Optional[str] = None) -> list[dict]:
    return json.loads(Path(path or FIXTURES / "evalset.json").read_text(encoding="utf-8"))


def candidates_for(item: dict, papers: dict[str, dict]) -> list[CandidatePaper]:
    """The eval item's candidate list in the Graph agent's output shape:
    one CandidatePaper per (paper, sub-question), full text attached."""
    out = []
    for c in item["candidates"]:
        p = papers[c["corpus_id"]]
        out.append(CandidatePaper(
            corpus_id=p["corpus_id"], title=p["title"], abstract=p.get("abstract"),
            sq_id=c["sq_id"], score=c.get("score", 0.0), source=c.get("source", "search_corpus"),
            edge_path=c.get("edge_path", []),
            sections=[PaperSection(**s) for s in p["sections"]]))
    return out


def sub_questions_of(item: dict) -> list[SubQuestion]:
    return [SubQuestion(**sq) for sq in item.get("sub_questions", [])]


# ---------------------------------------------------------------- the judge

JUDGE_INSTRUCTIONS = """You grade passages that a literature-review system pulled from \
research papers to answer a research question.

For each passage, judge whether it is about what the research question asks:
- relevant: it describes, evaluates, compares or limits something the question asks about.
- partial: related background, or it touches the question only in passing.
- irrelevant: it is about something else (other topic, acknowledgements, setup trivia \
unrelated to the question), even if it shares words with the question.

Judge each passage on its own, from its text only. Return one entry per passage ID."""


class SpanLabel(BaseModel):
    span_id: str = Field(description="The passage ID, e.g. 'S3'.")
    label: Label
    reason: str = Field(default="", description="One short sentence.")


class SpanLabels(BaseModel):
    labels: list[SpanLabel]


def _span_key(query: str, span: EvidenceSpan) -> str:
    raw = f"{query}\x00{span.corpus_id}\x00{span.offsets[0]}\x00{span.offsets[1]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


class RelevanceJudge:
    """Labels spans against the main query in one structured LLM call per batch.

    cache_path: optional JSON file; labels persist across runs and strategies.
    """

    def __init__(self, llm: Any, cache_path: Optional[str] = None, batch: int = 15, pause: float = 0.0):
        self.llm = llm.with_structured_output(SpanLabels, include_raw=True)
        self.path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}
        self.batch, self.pause = batch, pause
        self.calls = self.errors = self.tokens = 0

    def _save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.cache, indent=1))

    def label(self, query: str, spans: Sequence[EvidenceSpan]) -> list[dict]:
        """[{label, reason}] per span, in order."""
        todo: list[EvidenceSpan] = []
        seen: set[str] = set()
        for s in spans:
            k = _span_key(query, s)
            if k not in self.cache and k not in seen:
                seen.add(k)
                todo.append(s)
        for start in range(0, len(todo), self.batch):
            chunk = todo[start:start + self.batch]
            body = "\n\n".join(f"[S{i}] {s.title} | {s.section or '-'}\n{s.text}"
                               for i, s in enumerate(chunk, 1))
            messages = [("system", JUDGE_INSTRUCTIONS),
                        ("human", f"Research question: {query}\n\nPassages:\n\n{body}")]
            result = self.llm.invoke(messages)
            self.calls += 1
            meta = getattr(result.get("raw"), "usage_metadata", None) or {}
            self.tokens += int(meta.get("input_tokens", 0) or 0) + int(meta.get("output_tokens", 0) or 0)
            parsed = result.get("parsed")
            got = {l.span_id.strip().upper(): l for l in (parsed.labels if parsed else [])}
            for i, s in enumerate(chunk, 1):
                lab = got.get(f"S{i}")
                if lab is None:
                    # Not cached: a later run retries it. Counted as irrelevant now.
                    self.errors += 1
                    continue
                self.cache[_span_key(query, s)] = {"label": lab.label, "reason": lab.reason}
            self._save()
            if self.pause:
                time.sleep(self.pause)
        return [self.cache.get(_span_key(query, s), {"label": "irrelevant", "reason": "[judge_error]"})
                for s in spans]


# ---------------------------------------------------------------- the metrics

@dataclass
class QueryScore:
    query_id: str
    n_spans: int
    precision: Optional[float]
    precision_soft: Optional[float]
    mrr: float
    paper_p3: Optional[float]
    paper_mrr: float
    tokens: int
    tool_calls: int
    llm_calls: int
    retries: int
    seconds: float


def count_retries(trace: Sequence[dict]) -> int:
    """Sub-questions the agent searched again: one per sub-question per
    stronger-search round. Each is one extra get_evidence call (and one extra
    Cohere call under hybrid+rerank). 0 for readers without the agent loop."""
    return sum(len(t.get("per_sq", [])) for t in trace
               if t.get("step") == "retrieve" and t.get("stronger"))


def reciprocal_rank(flags: Sequence[bool]) -> float:
    """1 / position of the first True (from 1), or 0 if there is none."""
    return next((1.0 / i for i, f in enumerate(flags, 1) if f), 0.0)


def score_query(query_id: str, evidence: Sequence[EvidenceSpan], labels: Sequence[str],
                ranked: Sequence[RankedPaper], cost: dict) -> QueryScore:
    n = len(evidence)
    rel = [l == "relevant" for l in labels]
    soft = [l in ("relevant", "partial") for l in labels]
    useful = {s.corpus_id for s, r in zip(evidence, rel) if r}
    paper_flags = [p.corpus_id in useful for p in ranked]
    top3 = paper_flags[:3]
    return QueryScore(
        query_id=query_id, n_spans=n,
        precision=sum(rel) / n if n else None,
        precision_soft=sum(soft) / n if n else None,
        mrr=reciprocal_rank(rel),
        paper_p3=sum(top3) / len(top3) if top3 else None,
        paper_mrr=reciprocal_rank(paper_flags),
        tokens=int(cost.get("tokens", 0)), tool_calls=int(cost.get("tool_calls", 0)),
        llm_calls=int(cost.get("llm_calls", 0)), retries=count_retries(cost.get("trace", [])),
        seconds=float(cost.get("seconds", 0.0)))


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None


def summarize(scores: Sequence[QueryScore]) -> dict:
    keys = ["n_spans", "precision", "precision_soft", "mrr", "paper_p3", "paper_mrr",
            "tokens", "tool_calls", "llm_calls", "retries", "seconds"]
    return {"n": len(scores), **{k: _avg([getattr(s, k) for s in scores]) for k in keys}}


def evaluate_reader(run: Callable[[dict], dict], items: Sequence[dict], judge: RelevanceJudge,
                    pause: float = 0.0, verbose: bool = False,
                    on_query: Optional[Callable[[dict, list[dict]], None]] = None) -> tuple[dict, list[dict]]:
    """run(item) -> final ReaderState (evidence, ranked_papers, tokens, tool_calls,
    llm_calls, seconds). Returns (averages, per-query details with span labels).

    on_query(summary_so_far, details_so_far) is called after every query, so a
    caller can save partial results. If a query raises (e.g. a provider quota
    error), the run stops there: the summary covers the finished queries and
    carries complete=False and the error, instead of losing everything.
    """
    scores, details = [], []
    for item in items:
        try:
            out = run(item)
            evidence = out.get("evidence", [])
            labels = judge.label(item["query"], evidence)
        except Exception as e:  # noqa: BLE001 - report any provider error, keep what is done
            summary = {**summarize(scores), "complete": False,
                       "error": f"{item['query_id']}: {type(e).__name__}: {str(e)[:300]}"}
            if verbose:
                print(f"  [{item['query_id']}] STOPPED: {summary['error']}")
            return summary, details
        s = score_query(item["query_id"], evidence, [l["label"] for l in labels],
                        out.get("ranked_papers", []), out)
        scores.append(s)
        details.append({**asdict(s), "query": item["query"],
                        "ranking": [p.corpus_id for p in out.get("ranked_papers", [])],
                        "spans": [{"corpus_id": e.corpus_id, "title": e.title, "section": e.section,
                                   "sq_id": e.sq_id, "offsets": list(e.offsets), "text": e.text[:300],
                                   **lab} for e, lab in zip(evidence, labels)],
                        "trace": out.get("trace", [])})
        if verbose:
            p = "-" if s.precision is None else f"{s.precision:.2f}"
            print(f"  [{item['query_id']}] spans={s.n_spans:>2} P={p} MRR={s.mrr:.2f}  {item['query'][:60]}")
        if on_query:
            on_query({**summarize(scores), "complete": False}, details)
        if pause:
            time.sleep(pause)
    return {**summarize(scores), "complete": True}, details


def print_table(rows: Sequence[dict]) -> None:
    head = f"  {'reader':20} {'spans':>6} {'P':>6} {'P_soft':>7} {'MRR':>6} {'pP@3':>6} {'pMRR':>6} " \
           f"{'tok/q':>7} {'tools/q':>8} {'retry/q':>8} {'s/q':>6}"
    print(head)
    print("  " + "-" * (len(head) - 2))
    f = lambda x, w, d=2: f"{'-':>{w}}" if x is None else f"{x:>{w}.{d}f}"  # noqa: E731
    for r in rows:
        print(f"  {r['name']:20} {f(r['n_spans'], 6, 1)} {f(r['precision'], 6)} {f(r['precision_soft'], 7)} "
              f"{f(r['mrr'], 6)} {f(r['paper_p3'], 6)} {f(r['paper_mrr'], 6)} {f(r['tokens'], 7, 0)} "
              f"{f(r['tool_calls'], 8, 1)} {f(r.get('retries'), 8, 1)} {f(r['seconds'], 6, 1)}")
