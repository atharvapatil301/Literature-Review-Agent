#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
if [ -f .env ]; then set -a; . ./.env; set +a; fi
N=200
STAGE=start
trap 'echo "preflight FAILED at stage: $STAGE" >&2' ERR
stage() { STAGE=$1; echo "== $STAGE"; }
fail() { echo "$*" >&2; false; }
summary() {
  local out
  out=$("$@")
  echo "$out"
  grep -Eq 'processed.*skipped.*failed' <<<"$out" || fail "no processed/skipped/failed summary from: $*"
}
pipeline() {
  summary uv run select_papers.py --max-shards 3 --max-papers "$N"
  summary uv run extract.py --max-papers "$N"
}
cypher() { docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD kg cypher-shell --format plain "$@"; }

stage tests
uv run pytest -q
if nvidia-smi >/dev/null 2>&1; then uv run pytest -q -m gpu; else echo "no GPU: skipping the gpu tests"; fi

stage pipeline
pipeline
summary uv run build_graph.py --max-papers "$N"

stage resume
snapshot() { find work/papers work/extract -type f -printf '%P %s %T@\n' | sort; }
before=$(snapshot)
if [ "${PREFLIGHT_FAULT:-}" = extra_file ]; then touch work/papers/injected.tmp; fi
pipeline
after=$(snapshot)
[ "$before" = "$after" ] || { diff <(echo "$before") <(echo "$after") || true; fail "the rerun changed files"; }

stage import
if [ "${PREFLIGHT_FAULT:-}" = orphan_chunk ]; then
  zcat out/chunks.csv.gz >out/chunks.csv
  echo 's2:0#c0,orphan,0,6' >>out/chunks.csv
  gzip -f out/chunks.csv
fi
./import.sh

stage checks
result=$(cypher -f /work/checks.cypher)
echo "$result"
rows=$(grep -c '^"' <<<"$result" || true)
[ "$rows" = 6 ] || fail "expected 6 check rows, got $rows"
awk -F', ' '$1 != "check" && $2 != 0 {bad = 1} END {exit bad}' <<<"$result" || fail "a check reported violations"
papers=$(cypher "MATCH (p:Paper) RETURN count(p)" | tail -1)
expected=$(zcat out/papers.csv.gz | tail -n +2 | wc -l)
[ "$papers" = "$expected" ] || fail "Paper nodes: $papers, expected $expected"
echo "Paper nodes: $papers"

STAGE=done
echo "preflight passed"
