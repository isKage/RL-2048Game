#!/usr/bin/env bash
# Evaluate the two Deep RL final checkpoints / generate their standalone
# reports and learning-curve figures (does not re-train anything).
#
# Activate the environment first, then run:
#   conda activate rl
#   bash scripts/evaluate_deep_rl.sh --all
#   bash scripts/evaluate_deep_rl.sh --method fc_cnn_double_dqn
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy matplotlib torch
exec "$PYTHON" -m main.evaluate_deep_rl "$@"
