"""Paired bootstrap for RQ2 from Inspect logs.

    python scripts/bench_bootstrap.py --kg logs/bench-pfb-test/*KG.eval \
                                      --nokg logs/bench-pfb-test/*NOKG.eval

PaperFindingBench: paired adjusted F1, overall and per query type.
LitSearch: paired recall@5 and recall@20, overall and by specificity.
Queries are the resampling unit; 10,000 resamples with a fixed seed.
"""

import argparse
from collections import defaultdict

import numpy as np
from inspect_ai.log import read_eval_log

B = 10_000
SEED = 0


def load(path: str, metric: str | None) -> tuple:
    log = read_eval_log(path)
    rows = {}
    for sample in log.samples or []:
        score = sample.scores and next(iter(sample.scores.values()))
        if score is None:
            continue
        value = float(score.value) if metric is None else float(score.value[metric])
        rows[sample.id] = (value, sample.metadata or {})
    return log, rows


def quality(log) -> tuple[int, int]:
    errors = sum(1 for s in log.samples or [] if s.error)
    failed = sum(int(((s.metadata or {}).get("cache") or {}).get("failed", 0)) for s in log.samples or [])
    return errors, failed


def boot(deltas: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    means = deltas[rng.integers(0, len(deltas), (B, len(deltas)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(deltas.mean()), float(lo), float(hi)


def report(title: str, kg: dict, nokg: dict, group_of=None) -> None:
    ids = sorted(set(kg) & set(nokg))
    groups = defaultdict(list)
    if group_of:
        for sid in ids:
            groups[group_of(sid, kg[sid][1])].append(sid)

    print(f"\n{title}: {len(ids)} paired queries")
    for name in [None] + sorted(groups):
        subset = ids if name is None else groups[name]
        d = np.array([kg[i][0] - nokg[i][0] for i in subset])
        mean, lo, hi = boot(d)
        kg_mean = np.mean([kg[i][0] for i in subset])
        nk_mean = np.mean([nokg[i][0] for i in subset])
        label = "overall" if name is None else name
        print(f"  {label:<10} n={len(subset):>3}  kg={kg_mean:.4f}  nokg={nk_mean:.4f}"
              f"  delta={mean:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", required=True)
    ap.add_argument("--nokg", required=True)
    args = ap.parse_args()

    kg_log = read_eval_log(args.kg)
    task = kg_log.eval.task
    if "paper_finder" in task:
        _, kg = load(args.kg, None)
        _, nokg = load(args.nokg, None)
        report("PaperFindingBench (adjusted_f1_micro_avg)", kg, nokg,
               lambda sid, meta: sid.split("_")[0])
    elif "sqa" in task:
        _, kg = load(args.kg, "global_avg")
        _, nokg = load(args.nokg, "global_avg")
        report("ScholarQA-CS2 (global_avg)", kg, nokg)
    else:
        for metric in ("recall_at_5", "recall_at_20"):
            _, kg = load(args.kg, metric)
            _, nokg = load(args.nokg, metric)
            report(f"LitSearch {metric}", kg, nokg,
                   lambda sid, meta: "broad" if meta.get("specificity") == 0 else "specific")

    for label, path in (("kg", args.kg), ("nokg", args.nokg)):
        errors, failed = quality(read_eval_log(path))
        print(f"  {label}: {errors} sample errors, {failed} failed requests")


if __name__ == "__main__":
    main()
