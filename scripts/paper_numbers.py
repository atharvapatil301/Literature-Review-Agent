"""Every number the paper reports, from the test logs.

    python scripts/paper_numbers.py \
      --pfb-kg logs/bench-pfb-test/<KG>.eval --pfb-nokg logs/bench-pfb-test/<NOKG>.eval \
      --ls-kg logs/bench-litsearch-test/<KG>.eval --ls-nokg logs/bench-litsearch-test/<NOKG>.eval \
      --pfb-json <asta-bench>/tasks/paper_finder_bench/test_2025_05.json \
      --sqa-multi logs/bench-sqa-test/<multi_kg>.eval --sqa-single logs/bench-sqa-test/<single_kg>.eval

Paired bootstrap as in bench_bootstrap.py: queries are the resampling unit,
10,000 resamples, seed 0, percentile interval. Coverage (E1) reads the KG's
:Paper ids from Neo4j, like bench_coverage.py. The ScholarQA-CS2 section is
skipped when --sqa-multi/--sqa-single are not given.
"""

import argparse
import hashlib
import json
import os
import statistics
from collections import Counter

import numpy as np
from inspect_ai.log import read_eval_log

B = 10_000
SEED = 0
CORPUS = "data/litsearch_corpus_ids.txt"
LITSEARCH = "data/litsearch_query.parquet"


def boot(deltas) -> tuple[float, float, float]:
    d = np.asarray(deltas, float)
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def kg_paper_ids() -> set[str]:
    from dotenv import load_dotenv
    from neo4j import GraphDatabase

    load_dotenv()
    driver = GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]),
    )
    with driver.session() as s:
        return {r["w"].split(":")[-1] for r in s.run("MATCH (p:Paper) RETURN p.work_id AS w")}


def kg_only(paths: list[str]) -> bool:
    """Reached only through the graph: no Semantic Scholar search path."""
    return bool(paths) and not any(p.startswith("s2_search") for p in paths)


def load(path: str, kind: str) -> tuple[dict, dict]:
    log = read_eval_log(path)
    rows = {}
    for s in log.samples or []:
        score = next(iter(s.scores.values()))
        meta = s.metadata or {}
        results = json.loads(s.output.completion)["output"]["results"]
        cands = {str(c["corpus_id"]): c.get("paths") or [] for c in meta.get("candidates") or []}
        if kind == "pfb":
            sm = score.metadata or {}
            values = {
                "f1": float(score.value),
                "r30": float(sm.get("known_recall_at_30", sm.get("estimated_recall_at_30", 0.0)) or 0.0),
            }
        else:
            values = {k: float(v) for k, v in score.value.items()}
        returned = [str(r["paper_id"]) for r in results]
        rows[s.id] = {
            **values,
            "ids": returned,
            "paths": cands,
            "tokens": (meta.get("budget_used") or {}).get("tokens", 0),
            "calls": (meta.get("budget_used") or {}).get("tool_calls", 0),
            "failed": (meta.get("cache") or {}).get("failed", 0),
            "error": bool(s.error or meta.get("error")),
            "specificity": meta.get("specificity"),
        }
    st = log.stats
    from datetime import datetime
    seconds = (datetime.fromisoformat(st.completed_at) - datetime.fromisoformat(st.started_at)).total_seconds()
    return rows, {"seconds": seconds}


def compare(label: str, kg: dict, nokg: dict, ids: list, key: str, digits: int = 4) -> None:
    if not ids:
        return
    k = np.mean([kg[i][key] for i in ids])
    n = np.mean([nokg[i][key] for i in ids])
    d, lo, hi = boot([kg[i][key] - nokg[i][key] for i in ids])
    f = f"{{:.{digits}f}}"
    sign = lambda x: ("+" if x >= 0 else "") + f.format(x)
    print(f"  {label:<28} n={len(ids):>3}  nokg {f.format(n)}  kg {f.format(k)}  "
          f"diff {sign(d)}  95% CI [{sign(lo)}, {sign(hi)}]")


def arm_stats(name: str, rows: dict, run: dict, corpus: set | None = None) -> None:
    ids = list(rows)
    returned = [len(rows[i]["ids"]) for i in ids]
    shares = []
    for i in ids:
        ret = [pid for pid in rows[i]["ids"] if pid in rows[i]["paths"]]
        if ret:
            shares.append(sum(kg_only(rows[i]["paths"][pid]) for pid in ret) / len(ret))
    paths = Counter()
    for i in ids:
        for ps in rows[i]["paths"].values():
            for p in ps:
                paths[p.split("<-")[0].split(":")[0]] += 1
    print(f"  {name}: tokens/query {np.mean([rows[i]['tokens'] for i in ids]):,.0f}, "
          f"tool calls/query {np.mean([rows[i]['calls'] for i in ids]):.1f}, "
          f"wall clock {run['seconds'] / 60:.1f} min ({run['seconds'] / len(ids):.1f} s/query)")
    print(f"    returned/query {np.mean(returned):.1f}, cap of 30 reached {sum(n >= 30 for n in returned)}, "
          f"sample errors {sum(rows[i]['error'] for i in ids)}, failed S2 requests {sum(rows[i]['failed'] for i in ids)}")
    print(f"    KG-only share of returned papers {np.mean(shares):.3f}; candidate path entries {dict(paths.most_common())}")
    if corpus is not None:
        lengths = [sum(pid in corpus for pid in rows[i]["ids"]) for i in ids]
        print(f"    in-corpus papers/query {np.mean(lengths):.2f} (<=5 on {sum(n <= 5 for n in lengths)}/{len(ids)}), "
              f"zero recall@20 {sum(rows[i]['recall_at_20'] == 0 for i in ids)}, "
              f"recall@5 == recall@20 on {sum(rows[i]['recall_at_5'] == rows[i]['recall_at_20'] for i in ids)}/{len(ids)}")
    else:
        print(f"    queries scored 0 {sum(rows[i]['f1'] == 0 for i in ids)}")


SQA_KEYS = ("global_avg", "ingredient_recall", "answer_precision", "citation_precision", "citation_recall")
PLAN_CACHE = "data/cache/plans"


def load_sqa(path: str) -> dict:
    rows = {}
    for s in read_eval_log(path).samples or []:
        value = next(iter(s.scores.values())).value if s.scores else {}
        meta = s.metadata or {}
        rows[s.id] = {
            **{k: float(value[k]) for k in SQA_KEYS if k in value},
            "tokens": (meta.get("budget_used") or {}).get("tokens", 0),
            "calls": (meta.get("budget_used") or {}).get("tool_calls", 0),
            "time": s.total_time,
            "error": bool(s.error),
            "query": meta.get("initial_prompt") or meta.get("raw_query") or "",
            "trace": meta.get("single_agent") or {},
            "dates": meta.get("date_filter_counts") or {},
        }
    return rows


def planner_sub_questions(query: str) -> int | None:
    """Sub-questions the Planner wrote for this query, from the per-query plan cache."""
    path = os.path.join(PLAN_CACHE, hashlib.sha1(query.encode("utf-8")).hexdigest() + ".json")
    try:
        return len(json.load(open(path))["sub_questions"])
    except (OSError, ValueError, KeyError):
        return None


def sqa_section(multi_path: str, single_path: str) -> None:
    multi, single = load_sqa(multi_path), load_sqa(single_path)
    ids = sorted(set(multi) & set(single))
    print(f"\nScholarQA-CS2 test, single_kg vs multi_kg: {len(ids)} paired questions "
          f"(errors: multi {sum(multi[i]['error'] for i in ids)}, single {sum(single[i]['error'] for i in ids)})")
    for key in SQA_KEYS:
        compare(f"{key} (single - multi)", single, multi, ids, key, 3)
    for name, rows in (("multi_kg", multi), ("single_kg", single)):
        unknown = sum(rows[i]["dates"].get("unknown", 0) for i in ids)
        kept = sum(rows[i]["dates"].get("kept", 0) for i in ids)
        print(f"  {name}: tokens/question {np.mean([rows[i]['tokens'] for i in ids]):,.0f}, "
              f"tool calls/question {np.mean([rows[i]['calls'] for i in ids]):.1f}, "
              f"{np.mean([rows[i]['time'] for i in ids]):.0f} s/question, "
              f"unknown-date papers {unknown} of {kept} kept")
    plans = Counter(planner_sub_questions(multi[i]["query"]) for i in ids)
    print(f"  multi_kg sub-questions per question (plan cache): {dict(sorted(plans.items(), key=str))}")
    traces = [single[i]["trace"] for i in ids]
    calls = Counter()
    for t in traces:
        calls.update(t.get("tool_calls_by_name") or {})
    print(f"  single_kg sub-questions per question: "
          f"{dict(sorted(Counter(len(t.get('sub_questions') or []) for t in traces).items()))}; "
          f"step limit hit {sum(bool(t.get('hit_recursion_limit')) for t in traces)}; "
          f"agent turns mean {statistics.mean(t.get('agent_turns', 0) for t in traces):.1f}, "
          f"max {max(t.get('agent_turns', 0) for t in traces)}")
    print(f"  single_kg tool calls by name per question: {{{', '.join(f'{k}: {v / len(traces):.2f}' for k, v in calls.most_common())}}}; "
          f"questions without get_evidence {sum((t.get('tool_calls_by_name') or {}).get('get_evidence', 0) == 0 for t in traces)}; "
          f"agent-turn tokens/question {np.mean([(t.get('tokens') or {}).get('agent', 0) for t in traces]):,.0f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("pfb-kg", "pfb-nokg", "ls-kg", "ls-nokg", "pfb-json"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--sqa-multi")
    ap.add_argument("--sqa-single")
    args = ap.parse_args()

    kg_ids = kg_paper_ids()
    gold = {}
    for row in json.load(open(args.pfb_json)):
        qid = row["input"]["query_id"]
        c = row["scorer_criteria"]
        gold[qid] = set(map(str, c["known_to_be_good"] if qid.startswith("semantic") else c["corpus_ids"]))

    pk, pk_run = load(args.pfb_kg, "pfb")
    pn, pn_run = load(args.pfb_nokg, "pfb")
    ids = sorted(set(pk) & set(pn))
    covered = [i for i in ids if gold[i] & kg_ids]
    uncovered = [i for i in ids if not gold[i] & kg_ids]
    types = {t: [i for i in ids if i.startswith(t)] for t in ("semantic", "specific", "metadata")}

    print(f"KG :Paper nodes {len(kg_ids):,}")
    print(f"\nPaperFindingBench test: {len(ids)} paired queries")
    compare("adjusted F1 (primary)", pk, pn, ids, "f1")
    for t, sub in types.items():
        compare(f"adjusted F1, {t}", pk, pn, sub, "f1")
    compare("adjusted F1, covered", pk, pn, covered, "f1")
    compare("adjusted F1, uncovered", pk, pn, uncovered, "f1")
    compare("recall@30", pk, pn, ids, "r30")
    for t, sub in types.items():
        compare(f"recall@30, {t}", pk, pn, sub, "r30")
    compare("recall@30, covered", pk, pn, covered, "r30")
    compare("recall@30, uncovered", pk, pn, uncovered, "r30")
    for t, sub in types.items():
        print(f"  {t}: {len(sub)} queries, {sum(i in covered for i in sub)} covered")

    only_kg = Counter()
    nodes = Counter()
    lost = 0
    for i in ids:
        k_hits, n_hits = gold[i] & set(pk[i]["ids"]), gold[i] & set(pn[i]["ids"])
        lost += len(n_hits - k_hits)
        for pid in k_hits - n_hits:
            heads = {p.split("<-")[0].split(":")[0] for p in pk[i]["paths"].get(pid, [])}
            only_kg["s2_search only" if heads == {"s2_search"} else
                    "cites only" if heads == {"cites"} else "several paths"] += 1
            nodes["graph node" if pid in kg_ids else "not a graph node"] += 1
    print(f"  gold returned only by KG: {sum(only_kg.values())} {dict(only_kg)} {dict(nodes)}; only by non-KG: {lost}")
    arm_stats("non-KG", pn, pn_run)
    arm_stats("KG", pk, pk_run)

    import pandas as pd
    corpus = set(open(CORPUS).read().split())
    q = pd.read_parquet(LITSEARCH)
    lk, lk_run = load(args.ls_kg, "ls")
    ln, ln_run = load(args.ls_nokg, "ls")
    lids = sorted(set(lk) & set(ln))
    # auto_id numbers the queries 1..597 in parquet order.
    ls_cov = {i: bool(set(map(str, q.iloc[i - 1]["corpusids"])) & kg_ids) for i in lids}
    print(f"\nLitSearch: {len(lids)} paired queries")
    compare("recall@20", lk, ln, lids, "recall_at_20", 3)
    compare("recall@5", lk, ln, lids, "recall_at_5", 3)
    compare("recall@20, broad", lk, ln, [i for i in lids if lk[i]["specificity"] == 0], "recall_at_20", 3)
    compare("recall@20, specific", lk, ln, [i for i in lids if lk[i]["specificity"] == 1], "recall_at_20", 3)
    compare("recall@20, covered", lk, ln, [i for i in lids if ls_cov[i]], "recall_at_20", 3)
    compare("recall@20, uncovered", lk, ln, [i for i in lids if not ls_cov[i]], "recall_at_20", 3)
    arm_stats("non-KG", ln, ln_run, corpus)
    arm_stats("KG", lk, lk_run, corpus)

    if args.sqa_multi and args.sqa_single:
        sqa_section(args.sqa_multi, args.sqa_single)


if __name__ == "__main__":
    main()
