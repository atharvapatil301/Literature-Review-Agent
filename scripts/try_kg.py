"""Run the KG agent once against the live graph and APIs.

    python scripts/try_kg.py "retrieval augmented generation"
    python scripts/try_kg.py "query" "sub-question 1" "sub-question 2"
    python scripts/try_kg.py "query" --no-kg     # non-KG condition: Semantic Scholar only

Needs LITREVIEW_MODEL (and its API key) in .env, plus NEO4J_PASSWORD for KG runs.
Each run spends LLM tokens and makes Semantic Scholar and arXiv requests.
Prints the ranked CandidatePaper list: score, sub-questions, paths, and how
much text each paper carries (KG full text, or abstract only).
"""

import argparse
import logging
import os
import sys
from contextlib import nullcontext

from dotenv import load_dotenv

from litreview.kg import build_kg_graph, make_kg_node
from litreview.kg.apis import ArxivClient, S2Client
from litreview.kg.neo4j_client import Neo4jKG
from litreview.llm import get_chat_model
from litreview.schemas import SubQuestion

MAX_PATHS_SHOWN = 6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("sub_questions", nargs="*", help="optional; numbered SQ1, SQ2, ... (none: SQ0 = query)")
    parser.add_argument("--no-kg", action="store_true", help="non-KG condition: skip Neo4j, search Semantic Scholar only")
    parser.add_argument("--top-k", type=int, default=5, help="papers per sub-question list (default 5)")
    args = parser.parse_args()

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # Shows enrich's drop count and retry warnings; httpx stays at WARNING so request URLs aren't printed.
    logging.getLogger("litreview").setLevel(logging.INFO)

    use_kg = not args.no_kg
    password = os.getenv("NEO4J_PASSWORD")
    if use_kg and not password:
        sys.exit("Set NEO4J_PASSWORD in .env (needed for KG runs).")

    llm = get_chat_model()
    sub_questions = [SubQuestion(sq_id=f"SQ{i}", text=t) for i, t in enumerate(args.sub_questions, start=1)]
    kg_context = Neo4jKG.connect(
        os.getenv("NEO4J_URI") or "bolt://localhost:7687", os.getenv("NEO4J_USER") or "neo4j", password,
    ) if use_kg else nullcontext()

    with kg_context as kg:  # closes the driver even if the run fails
        graph = build_kg_graph(llm, kg, S2Client(os.getenv("S2_API_KEY")), ArxivClient(),
                               use_kg=use_kg, top_k=args.top_k)
        out = make_kg_node(graph)({"query": args.query, "sub_questions": sub_questions})

    candidates = out["candidates"]
    print(f"\n{len(candidates)} candidates ({'KG' if use_kg else 'non-KG'} condition)\n")
    for rank, c in enumerate(candidates, start=1):
        extra = len(c.paths) - MAX_PATHS_SHOWN
        paths = ", ".join(c.paths[:MAX_PATHS_SHOWN]) + (f" (+{extra} more)" if extra > 0 else "")
        chars = sum(len(sec.text) for sec in c.sections)
        text = (f"{len(c.sections)} sections, {chars} chars" if c.sections
                else "abstract only" if c.abstract else "no text")
        print(f"{rank:>3}. {c.corpus_id:<11} {c.score:.4f}  {','.join(c.sq_ids):<11} {c.title[:70]}")
        print(f"     paths: {paths}")
        print(f"     text:  {text}")
    print(f"\nbudget_used: {out['budget_used']}")


if __name__ == "__main__":
    main()
