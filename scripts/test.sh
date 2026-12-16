#!/usr/bin/env bash
# Run the project test suite (unit tests + GAME tests); --quick skips slower CLI tests.
#
# Activate your environment first, then run this script, e.g.:
#   conda activate rl
#   bash scripts/test.sh ...
# (On Windows PowerShell you can also run: python main/... directly, or scripts\test.ps1)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh" numpy numba matplotlib pypdfium2 PIL
exec "$PYTHON" main/test.py "$@"