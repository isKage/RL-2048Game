#!/usr/bin/env bash
# Regenerate the two learning-curve figures from the campaign summary.
#
# Usage:
#   bash tests/report/plot_results.sh                      # full experiment protocol (strict checks)
#   bash tests/report/plot_results.sh --help               # all options
#   bash tests/report/plot_results.sh --summary path/to/summary.json --out-dir /tmp/figures
#
# Equivalent to: python tests/report/plot_results.py --expect-protocol "$@"
# (any explicitly passed --expect-* option overrides the default below).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Reuse the project's shared Python resolver (uses the already-activated env).
if [[ -z "${PYTHON:-}" && -f scripts/_common.sh ]]; then
  # shellcheck disable=SC1091
  source scripts/_common.sh numpy matplotlib
fi
PYTHON="${PYTHON:-python}"

HAS_EXPECT=0
for arg in "$@"; do
  case "$arg" in
    --expect-protocol|--expect-runs|--expect-runs=*|--expect-games|--expect-games=*) HAS_EXPECT=1 ;;
  esac
done

if [[ "$HAS_EXPECT" -eq 0 ]]; then
  exec "$PYTHON" tests/report/plot_results.py --expect-protocol "$@"
fi
exec "$PYTHON" tests/report/plot_results.py "$@"
