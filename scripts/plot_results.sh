#!/usr/bin/env bash
# Regenerate the learning-curve figures from outputs/logs/reproduce/training/summary.json.
#
# Activate your environment first, then run this script, e.g.:
#   conda activate rl
#   bash scripts/plot_results.sh ...
# (On Windows PowerShell you can also run: python main/... directly, or scripts\plot_results.ps1)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy matplotlib
exec "$PYTHON" tests/report/plot_results.py "$@"