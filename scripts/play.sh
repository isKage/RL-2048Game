#!/usr/bin/env bash
# Start the 2048 glassmorphism web UI with the trained RL models wired in. Options: --port 8000 --host 127.0.0.1 --open-browser --provider module:factory
#
# Activate your environment first, then run this script, e.g.:
#   conda activate rl
#   bash scripts/play.sh ...
# (On Windows PowerShell you can also run: python main/... directly, or scripts\play.ps1)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy
exec "$PYTHON" main/play.py "$@"