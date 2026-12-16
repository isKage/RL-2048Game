#!/usr/bin/env bash
# Run / resume the full 30-run x 3-algorithm experiment, aggregate logs and promote best checkpoints.
#
# Activate your environment first, then run this script, e.g.:
#   conda activate rl
#   bash scripts/reproduce.sh ...
# (On Windows PowerShell you can also run: python main/... directly, or scripts\reproduce.ps1)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy numba
exec "$PYTHON" main/reproduce.py "$@"