"""Post-Decision State TD and Coupled Dual-TD (post_decision branch).

This package is a focused, isolated 25,000-game preliminary study:

* ``td_afterstate``    -- the 2014 TD-afterstate baseline (single U table);
* ``td_coupled_dual``  -- the new Coupled Dual-TD (V table + U table).

It shares only the algorithm-independent 2048 rule primitives of
``src.common.game_rules`` and never imports ``src.reproduce`` or
``src.deep_rl``; all new code, configs and results live under the
post_decision directories.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The rl conda environment on this machine does not ship numba.  The project
# requirements list numba>=0.60, so a matching wheel was installed into the
# workspace-local .deps/ directory (numba 0.59.1 + llvmlite 0.42.0, which is
# the last x86_64 macOS wheel line and works with the env numpy 1.26.4).  Make
# that directory importable without touching the global environment.
_DEPS = _Path(__file__).resolve().parents[2] / ".deps"
if _DEPS.is_dir() and str(_DEPS) not in _sys.path:
    _sys.path.insert(0, str(_DEPS))

__all__ = ["__version__"]

__version__ = "1.0.0"
