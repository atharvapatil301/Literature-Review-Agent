"""Summarise benchmark eval logs.

    python scripts/bench_summary.py logs/bench-pfb-a3/*.eval

Prints the task-level metrics, sample errors, and per-sample scores, list
lengths, date-filter counts and cache hit rates.
"""

import argparse

from inspect_ai.log import read_eval_log


def summarize(path: str) -> None:
    log = read_eval_log(path)
    samples = log.samples or []
    print(f"\n== {log.eval.task}  {path.rsplit('/', 1)[-1][:34]}")
    print(f"   samples {len(samples)}  errors {sum(1 for s in samples if s.error)}")

    if log.results:
        for score in log.results.scores:
            parts = []
            for name, m in score.metrics.items():
                se = getattr(m, "stderr", None)
                value = m.value if isinstance(m.value, float) else str(m.value)
                parts.append(f"{name} {value:.3f}" if isinstance(value, float) else f"{name} {value}")
                if se:
                    parts[-1] += f" (se {se:.3f})"
            print(f"   {score.name}: {', '.join(parts)}")

    hits = misses = failed = dropped = unknown = returned = 0
    for s in samples:
        meta = s.metadata or {}
        cache = meta.get("cache") or {}
        hits += cache.get("hits", 0)
        misses += cache.get("misses", 0)
        failed += cache.get("failed", 0)
        counts = meta.get("date_filter_counts") or {}
        dropped += counts.get("dropped", 0)
        unknown += counts.get("unknown", 0)
        returned += counts.get("returned", 0)
        score = s.scores and next(iter(s.scores.values()))
        value = score.value if score else None
        value_str = f"{value:.3f}" if isinstance(value, float) else str(value)
        print(
            f"   {s.id:<24} score {value_str:<12} returned {counts.get('returned', '-')}"
            f"  candidates {len(meta.get('candidates') or [])}"
            f"  cache {cache.get('hits', 0)}/{cache.get('hits', 0) + cache.get('misses', 0)}"
            f"  failed {cache.get('failed', 0)}"
        )

    total = hits + misses
    rate = f"{hits / total:.0%}" if total else "n/a"
    print(f"   date filter: dropped {dropped}, unknown {unknown}, returned {returned}")
    print(f"   request cache: {hits} hits / {total} requests ({rate}); {failed} failed after retries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    for pattern in ap.parse_args().logs:
        summarize(pattern)
