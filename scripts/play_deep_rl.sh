#!/usr/bin/env bash
# Start the existing 2048 web UI with the Deep RL (FC-CNN) checkpoints wired in.
# Options: --port 8000 --host 127.0.0.1 --open-browser --checkpoint-root outputs/checkpoints/deep-rl --no-models
#
# Extra dependencies (torch, optional PyYAML) are needed for auto mode:
#   pip install -r requirements.txt -r requirements-deep-rl.txt
# Activate your environment first, then run this script, e.g.:
#   conda activate rl
#   bash scripts/play_deep_rl.sh --port 8000
# (On Windows PowerShell you can also run: python main/play_deep_rl.py directly, or scripts\play_deep_rl.ps1)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" torch numpy
exec "$PYTHON" main/play_deep_rl.py "$@"
