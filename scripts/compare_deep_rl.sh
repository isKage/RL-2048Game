#!/usr/bin/env bash
# Build the five-method comparison (2014 Q-learning / TD-state / TD-afterstate
# read-only from the completed reproduction + the two new Deep RL methods):
# merged learning-curve figures, comparison table and full report.
# The 2014 methods are NEVER re-trained here; their data is read only.
#
# Activate the environment first, then run:
#   conda activate rl
#   bash scripts/compare_deep_rl.sh --include-existing-2014
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy matplotlib
exec "$PYTHON" -m main.compare_deep_rl "$@"
