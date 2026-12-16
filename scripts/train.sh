#!/usr/bin/env bash
# Train one 2048 n-tuple TD run (see main/train.py --help).
#
# Activate your environment first, then run this script, e.g.:
#   conda activate rl
#   bash scripts/train.sh ...
# (On Windows PowerShell you can also run: python main/... directly, or scripts\train.ps1)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy numba
exec "$PYTHON" main/train.py "$@"