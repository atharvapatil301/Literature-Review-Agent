"""Validate the judge against hand-labelled (claim, span, gold_label) pairs.

    python scripts/validate_judge.py --csv judge_gold.csv --model ollama:qwen3.5:9b --llm-kwargs '{"reasoning": false}'
    python scripts/validate_judge.py --csv tests/checker/fixtures/judge_heldout.csv --model fake

CSV columns: claim, span, gold_label (supported | partial | unsupported), optional category.
Prints accuracy, Cohen's kappa (3-way and supported-vs-not), a confusion matrix,
per-category accuracy and the misclassified rows.
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from litreview.checker.metrics import cohen_kappa, confusion_matrix
from litreview.checker.verifier import LABELS, add_usage, normalize_label
from litreview.schemas import Usage
from scripts.try_checker import make_verifier


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows, 2):
        missing = {"claim", "span", "gold_label"} - row.keys()
        if missing:
            raise SystemExit(f"CSV is missing columns: {sorted(missing)}")
        gold = normalize_label(row["gold_label"])
        if gold is None:
            raise SystemExit(f"line {i}: bad gold_label {row['gold_label']!r}")
        row["gold_label"] = gold
    return rows


def report(gold, pred):
    n = len(gold)
    acc = sum(g == p for g, p in zip(gold, pred)) / n
    binary = lambda xs: ["supported" if x == "supported" else "not_supported" for x in xs]  # noqa: E731
    lines = [
        f"n = {n}",
        f"accuracy (3-way)              = {acc:.3f}",
        f"Cohen's kappa (3-way)         = {cohen_kappa(gold, pred):.3f}",
        f"Cohen's kappa (supported/not) = {cohen_kappa(binary(gold), binary(pred)):.3f}",
        "",
        "confusion matrix (rows = gold, cols = predicted):",
        f"{'':>14}" + "".join(f"{lab:>13}" for lab in LABELS),
    ]
    for lab, row in zip(LABELS, confusion_matrix(gold, pred, LABELS)):
        lines.append(f"{lab:>14}" + "".join(f"{v:>13}" for v in row))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", default=None, help='"provider:model", or "fake"; default LITREVIEW_JUDGE_MODEL')
    ap.add_argument("--prompt", default=None, help="judge prompt version (v1/v2/v3); default v2")
    ap.add_argument("--llm-kwargs", default="{}", help="JSON passed to the chat model")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="parallel judge calls (API providers)")
    ap.add_argument("--out", default=None, help="optional CSV of predictions")
    args = ap.parse_args()

    rows = load_rows(args.csv)[: args.limit]
    verifier = make_verifier(args.model, args.prompt, **json.loads(args.llm_kwargs))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        verdicts = list(pool.map(lambda r: verifier.verify(r["claim"], [r["span"]]), rows))
    elapsed = time.perf_counter() - t0

    usage, errors = Usage(), 0
    for row, v in zip(rows, verdicts):
        row.update(pred_label=v.label, rationale=v.rationale, judge_error=v.judge_error)
        usage, errors = add_usage(usage, v.usage), errors + v.judge_error
    gold = [r["gold_label"] for r in rows]
    pred = [r["pred_label"] for r in rows]

    print(f"model={args.model} prompt={args.prompt or 'default'} llm_kwargs={args.llm_kwargs}\n")
    print(report(gold, pred))
    if any(r.get("category") for r in rows):
        by_cat = defaultdict(list)
        for r in rows:
            by_cat[r.get("category") or "-"].append(r["gold_label"] == r["pred_label"])
        print("\nper-category accuracy:")
        for cat, oks in sorted(by_cat.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
            print(f"  {cat:<16} {sum(oks)}/{len(oks)}")
    wrong = [r for r in rows if r["gold_label"] != r["pred_label"]]
    if wrong:
        print(f"\nerrors ({len(wrong)}):")
        for r in wrong:
            print(f"  gold={r['gold_label']:<11} pred={r['pred_label']:<11} [{r.get('category', '')}] {r['claim']}")
            print(f"      why: {r['rationale'][:160]}")
    print(f"\njudge_errors = {errors} (counted as 'unsupported' above)")
    print(f"tokens: input={usage.input_tokens} output={usage.output_tokens}   "
          f"time: {elapsed:.0f}s ({elapsed / len(rows):.1f}s/pair)")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"predictions written to {args.out}")


if __name__ == "__main__":
    main()
