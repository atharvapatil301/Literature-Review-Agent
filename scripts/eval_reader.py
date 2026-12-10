"""Evaluate the Reader on the 10-paper eval set (tests/reader/fixtures/).

    python scripts/eval_reader.py                       # all readers, models from .env
    python scripts/eval_reader.py --readers agent --verbose
    python scripts/eval_reader.py --model google_genai:gemini-3.5-flash --llm-kwargs '{"thinking_budget": 0}'
    python scripts/eval_reader.py fake                  # offline smoke test, no keys (scores mean nothing)

Readers, each one step up from the row above (as in DADA2 notebook 04, so
when a number moves there is one thing that moved it):

    lexical         BM25 only                                  no LLM
    dense           embeddings only                            no LLM
    hybrid          dense + BM25, RRF                          no LLM
    hybrid+rerank   hybrid, then Cohere rerank                 no LLM
    agent           hybrid+rerank + LLM sufficiency loop       LITREVIEW_MODEL

--agent-strategy runs the agent on other retrieval too, each as its own row:
    python scripts/eval_reader.py --readers agent --agent-strategy lexical,hybrid
gives rows agent[lexical] and agent[hybrid]. The retry/q column counts the
sub-questions the agent searched again, so retries can be compared across
strategies.

An LLM judge (LITREVIEW_JUDGE_MODEL, falling back to LITREVIEW_MODEL) labels
every returned span against the MAIN query. See litreview/reader/evaluate.py
for the metrics. Needs CLOUDFLARE_API_TOKEN and COHERE_API_KEY in .env.

Outputs go to data/reader_eval/ (git-ignored): results.json with every span,
its label and the judge's reason, plus the judge and embedding caches.
results.json is saved after every query and merged by reader name, so a
crash (e.g. a free-tier quota error) keeps the finished queries, and
rerunning some readers replaces only their rows.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))           # for tests.reader.fakes in fake mode
sys.path.insert(0, str(ROOT / "src"))

from litreview.reader import STRATEGIES, Retriever, build_reader_graph, run_reader  # noqa: E402
from litreview.reader.evaluate import (  # noqa: E402
    RelevanceJudge, candidates_for, evaluate_reader, load_evalset, load_papers, print_table,
    sub_questions_of,
)

READERS = [*STRATEGIES, "agent"]


def agent_row(strategy: str) -> str:
    """'agent' is the agent on hybrid+rerank (the default); any other
    strategy gets its own row, e.g. 'agent[lexical]'."""
    return "agent" if strategy == "hybrid+rerank" else f"agent[{strategy}]"


ROW_ORDER = [*STRATEGIES, *(agent_row(s) for s in reversed(STRATEGIES))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="live", choices=["live", "fake"])
    ap.add_argument("--readers", default=",".join(READERS), help=f"comma list from {READERS}")
    ap.add_argument("--agent-strategy", default="hybrid+rerank",
                    help=f"retrieval under the agent row(s): comma list from {STRATEGIES}")
    ap.add_argument("--model", default=None, help="agent's LLM; default LITREVIEW_MODEL")
    ap.add_argument("--judge-model", default=None, help="default LITREVIEW_JUDGE_MODEL, then LITREVIEW_MODEL")
    ap.add_argument("--llm-kwargs", default="{}", help="JSON for the agent's chat model")
    ap.add_argument("--judge-kwargs", default="{}", help="JSON for the judge's chat model")
    ap.add_argument("--limit", type=int, default=None, help="first N queries only")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between queries (free-tier rate limits)")
    ap.add_argument("--out", default=str(ROOT / "data" / "reader_eval"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    readers = [r.strip() for r in args.readers.split(",") if r.strip()]
    bad = set(readers) - set(READERS)
    if bad:
        sys.exit(f"unknown readers: {sorted(bad)}; choose from {READERS}")
    agent_strategies = [s.strip() for s in args.agent_strategy.split(",") if s.strip()]
    bad = set(agent_strategies) - set(STRATEGIES)
    if bad:
        sys.exit(f"unknown --agent-strategy: {sorted(bad)}; choose from {STRATEGIES}")
    # (row name, strategy, uses the LLM loop)
    runs = []
    for r in readers:
        if r == "agent":
            runs += [(agent_row(s), s, True) for s in agent_strategies]
        else:
            runs.append((r, r, False))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    papers = load_papers()
    items = load_evalset()[:args.limit]

    if args.mode == "fake":
        from tests.reader.fakes import FakeEmbedder, FakeJudgeLLM, FakeReaderLLM, FakeReranker

        print("NOTE: fake mode uses word-overlap stand-ins for every model. Scores mean nothing.")
        retriever = Retriever(embedder=FakeEmbedder(), reranker=FakeReranker())
        make_llm = FakeReaderLLM
        judge = RelevanceJudge(FakeJudgeLLM())
    else:
        from litreview.checker.judge_llm import get_judge_model
        from litreview.llm import get_chat_model

        retriever = Retriever(embed_cache=str(out_dir / "embeddings.json"))
        make_llm = lambda: get_chat_model(args.model, **json.loads(args.llm_kwargs))  # noqa: E731
        judge = RelevanceJudge(get_judge_model(args.judge_model, **json.loads(args.judge_kwargs)),
                               cache_path=str(out_dir / "judge_cache.json"))

    results = out_dir / ("results_fake.json" if args.mode == "fake" else "results.json")
    # Merge into earlier results: rerunning some readers replaces only their rows.
    saved = json.loads(results.read_text()) if results.exists() else {"summary": [], "per_query": {}}
    saved_rows = {r["name"]: r for r in saved.get("summary", [])}
    saved_details = dict(saved.get("per_query", {}))

    def save(name, summary, per_query):
        saved_rows[name] = {"name": name, **summary}
        saved_details[name] = per_query
        order = [n for n in ROW_ORDER if n in saved_rows] + \
                [n for n in saved_rows if n not in ROW_ORDER]
        results.write_text(json.dumps({"summary": [saved_rows[n] for n in order],
                                       "per_query": saved_details}, indent=1, default=str))

    rows = []
    for name, strategy, uses_llm in runs:
        llm = make_llm() if uses_llm else None
        graph = build_reader_graph(llm, retriever, strategy=strategy)

        def run(item, graph=graph):
            return run_reader(graph, item["query"], candidates_for(item, papers),
                              sub_questions_of(item), item["query_id"])

        if args.verbose:
            print(f"\n{name}:")
        summary, per_query = evaluate_reader(
            run, items, judge, pause=args.pause, verbose=args.verbose,
            on_query=lambda sm, pq, name=name: save(name, sm, pq))
        save(name, summary, per_query)
        rows.append({"name": name, **summary})
        if not summary["complete"]:
            print(f"\n  {name} stopped after {summary['n']} of {len(items)} queries: {summary['error']}")
            print("  Remaining readers skipped; finished queries are saved.")
            break

    print()
    print_table(rows)
    print(f"\n  judge: {judge.calls} calls, {judge.errors} unlabelled spans, {judge.tokens} tokens")
    print(f"  wrote {results} (readers not rerun keep their earlier rows)")


if __name__ == "__main__":
    main()
