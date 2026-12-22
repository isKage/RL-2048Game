"""Stochastic-reward branch (exogenous random reward design on 2048).

Three isolated methods built on the two-stage decomposed stochastic MDP:

* ``pbrs_td_afterstate`` -- two-stage paired PBRS + Post-Decision TD (1 table);
* ``pbrs_coupled_dual``  -- two-stage paired PBRS + Coupled Dual-TD (2 tables);
* ``asym_coupled_dual``  -- asymmetric risk-sensitive r_sto + Coupled Dual-TD.

Only the algorithm-independent 2048 rule primitives of ``src.common.game_rules``
are shared; nothing from ``src.reproduce`` / ``src.deep_rl`` /
``src.post_decision`` is imported.  All new code, configs, tests and results
live in the stochastic_reward directories.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Mirror the workspace-local numba bootstrap used by the other branches.  The
# rl conda env does not ship numba; a compatible wheel lives in .deps/ (already
# gitignored).  src/__init__.py normally does this already; repeat it here so
# the package also works when imported through an unusual path.
_DEPS = _Path(__file__).resolve().parents[2] / ".deps"
if _DEPS.is_dir() and str(_DEPS) not in _sys.path:
    _sys.path.insert(0, str(_DEPS))

__all__ = ["__version__"]

__version__ = "1.0.0"
