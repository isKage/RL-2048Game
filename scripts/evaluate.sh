#!/usr/bin/env bash
# Evaluate trained checkpoints (e.g. --all --games 1000; --list).
#
# Activate your environment first, then run this script, e.g.:
#   conda activate rl
#   bash scripts/evaluate.sh ...
# (On Windows PowerShell you can also run: python main/... directly, or scripts\evaluate.ps1)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy numba
exec "$PYTHON" main/evaluate.py "$@"