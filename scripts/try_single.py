"""Run the single-agent arm on one question and show what it did.

    python scripts/try_single.py                                   # single_nokg, a default question
    python scripts/try_single.py "your question" --variant single_kg --limit 60 --cutoff 2025-05

Uses the same clients, caches and judge as the benchmark solver (bench.py), so
it needs the same .env keys: LITREVIEW_MODEL and its API key, S2_API_KEY
(recommended), CLOUDFLARE_API_TOKEN and COHERE_API_KEY (Reader retrieval), and
NEO4J_PASSWORD for single_kg.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from litreview.pipeline.bench import build_single_runner
from litreview.single import DEFAULT_RECURSION_LIMIT
from litreview.writer import to_sqa_json

DEFAULT_QUESTION = "How do retrieval-augmented language models reduce hallucinated citations?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    ap.add_argument("--variant", default="single_nokg", choices=["single_kg", "single_nokg"])
    ap.add_argument("--limit", type=int, default=DEFAULT_RECURSION_LIMIT, help="recursion_limit")
    ap.add_argument("--cutoff", default=None, help='benchmark cutoff, e.g. "2025-05"')
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    runner = build_single_runner(args.variant, args.limit)
    result = runner.run(args.question, "try_single", args.cutoff)
    trace = result.trace

    print(f"arm: {trace['arm']}   recursion_limit: {trace['recursion_limit']}   "
          f"hit limit: {trace['hit_recursion_limit']}   agent turns: {trace['agent_turns']}")
    print("sub-questions:")
    for sq in trace["sub_questions"]:
        print(f"  {sq['sq_id']}: {sq['text']}")
    print(f"tool calls by name: {trace['tool_calls_by_name']}")
    print(f"papers found: {len(result.candidates)}   evidence IDs: {trace['evidence_ids']}   "
          f"date filter: {result.date_filter_counts}   failed S2 searches: {trace['failed_searches']}")
    print(f"tokens: {trace['tokens']}   budget_used: {result.budget_used}   latency: {trace['latency_s']}s")

    v = result.draft.validation
    print(f"\nclaims: {len(result.draft.all_claims())}   uncited: {len(v.uncited_claims)}   "
          f"invalid-reference rate: {v.invalid_reference_rate:.2f}")
    print(to_sqa_json(result.draft, indent=2))

    report = runner.check(result.draft)
    labels = [r.label for r in report.check_results]
    print(f"\nmetrics-only check: " + ", ".join(f"{l}={labels.count(l)}" for l in
                                                   ("supported", "partial", "unsupported")))


if __name__ == "__main__":
    main()
