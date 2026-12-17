#!/usr/bin/env bash
# Formal Deep RL training (FC-CNN+TD-afterstate / FC-CNN+Double DQN).
#
# One formal run x 500,000 training games per method, fixed configs under
# configs/deep_rl/.  Never re-trains a completed method and never starts a new
# run over existing checkpoints: an unfinished run is only continued with
# --resume (same seed, counters, optimizer, RNG and buffer).
#
# Activate the environment first, then run, e.g.:
#   conda activate rl
#   bash scripts/train_deep_rl.sh all                    # A then B (one run each)
#   bash scripts/train_deep_rl.sh fc_cnn_td_afterstate
#   bash scripts/train_deep_rl.sh fc_cnn_double_dqn --resume
#
# Options after the method name are forwarded to main/train_deep_rl.py
# (--resume, --quiet, --device, --no-graph).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy torch numba

METHOD="all"
if [[ $# -gt 0 && "$1" != -* ]]; then
  METHOD="$1"
  shift
fi
case "$METHOD" in
  all|fc_cnn_td_afterstate|fc_cnn_double_dqn) ;;
  *)
    echo "usage: bash scripts/train_deep_rl.sh [all|fc_cnn_td_afterstate|fc_cnn_double_dqn] [--resume] [--quiet]" >&2
    exit 2
    ;;
esac
exec "$PYTHON" -m main.train_deep_rl --method "$METHOD" "$@"
