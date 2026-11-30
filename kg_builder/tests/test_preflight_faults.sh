#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
status=0

check() {
  local name=$1 want=$2 fault=$3 setup=$4 tmp
  tmp=$(mktemp -d)
  rsync -a --exclude .venv --exclude .git --exclude neo4j ./ "$tmp/"
  (cd "$tmp" && eval "$setup")
  if (cd "$tmp" && PREFLIGHT_FAULT=$fault ./preflight.sh) >"$tmp/preflight.log" 2>&1; then
    echo "FAIL  $name: preflight exited 0"
    status=1
  elif grep -q "preflight FAILED at stage: $want\$" "$tmp/preflight.log"; then
    echo "ok    $name: caught at stage '$want'"
  else
    echo "FAIL  $name: expected stage '$want', got: $(grep 'FAILED at stage' "$tmp/preflight.log" || tail -3 "$tmp/preflight.log")"
    status=1
  fi
  docker rm -f kg >/dev/null 2>&1 || true
  rm -rf "$tmp"
}

check "a failing test" tests "" "printf '\n\ndef test_injected_failure():\n    assert 1 == 2\n' >>tests/test_config.py"
check "an extra file at the resume check" resume extra_file ":"
check "an orphan chunk in the graph" checks orphan_chunk ":"
exit $status
