"""Day-0 coverage check: how much of each benchmark's gold is a :Paper in the KG.

Gold is reachable through the KG only when its corpus id is a KG Paper node, so
low coverage caps what the KG arm can show. Usage:

    python scripts/bench_coverage.py --pfb-json /path/to/validation_2025_05.json
"""

import argparse
import json
import os

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase


def kg_paper_ids() -> set[str]:
    load_dotenv()
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
    )
    with driver.session() as s:
        return {r["w"].split(":")[-1] for r in s.run("MATCH (p:Paper) RETURN p.work_id AS w")}


def pfb_gold(path: str) -> list[tuple[str, list[str]]]:
    rows = json.load(open(path))
    out = []
    for r in rows:
        criteria = r["scorer_criteria"]
        kind = r["input"]["query_id"].split("_")[0]
        gold = criteria["known_to_be_good"] if kind == "semantic" else criteria["corpus_ids"]
        out.append((kind, gold))
    return out


def litsearch_gold(path: str) -> list[tuple[str, list[str]]]:
    q = pd.read_parquet(path)
    return [
        ("broad" if r["specificity"] == 0 else "specific", [str(i) for i in r["corpusids"]])
        for _, r in q.iterrows()
    ]


def report(label: str, rows: list[tuple[str, list[str]]], kg: set[str]) -> None:
    total = sum(len(g) for _, g in rows)
    hit = sum(len(set(g) & kg) for _, g in rows)
    empty = sum(1 for _, g in rows if not set(g) & kg)
    print(f"\n{label}: {len(rows)} queries, {total} gold ids, {hit} in KG ({hit / total:.1%})")
    print(f"  queries with no gold in KG: {empty}/{len(rows)} ({empty / len(rows):.1%})")
    stats: dict[str, list[int]] = {}
    for kind, gold in rows:
        s = stats.setdefault(kind, [0, 0])
        s[0] += len(gold)
        s[1] += len(set(gold) & kg)
    for kind, (g, h) in stats.items():
        print(f"  {kind}: {h}/{g} gold ids in KG ({h / g:.1%})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pfb-json", nargs="+", default=[])
    ap.add_argument("--litsearch", default="data/litsearch_query.parquet")
    args = ap.parse_args()

    kg = kg_paper_ids()
    print(f"KG Paper nodes: {len(kg)}")
    for path in args.pfb_json:
        report(f"PFB {path.rsplit('/', 1)[-1]}", pfb_gold(path), kg)
    if os.path.exists(args.litsearch):
        report("LitSearch full", litsearch_gold(args.litsearch), kg)


if __name__ == "__main__":
    main()
