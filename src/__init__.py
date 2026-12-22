"""Top-level package for the RL-2048Game project.

Two independent experiment branches live side by side:

- ``src.reproduce`` -- the original 2014 n-tuple TD reproduction (Q-Learning,
  TD-State, TD-Afterstate): agents, models, env adapter usage, training,
  evaluation, serving and utilities;
- ``src.deep_rl`` -- the Deep RL extension (FC-CNN + Global Embedding,
  TD-afterstate and Double DQN);
- ``src.post_decision`` -- the Post-Decision State TD / Coupled Dual-TD
  preliminary experiments (25,000 games, pure n-tuple lookup tables).

``src.common`` holds only the algorithm-independent 2048 game rules and the
generic environment protocol that both branches share (no algorithm, model or
branch-specific state encoding).  ``src.integration`` is the thin model
registry / loader / adapter layer used by the unified UI entry point.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Workspace-local numba wheel (see docs/post_decision/README.md)
# ---------------------------------------------------------------------------
# The conda rl environment on this machine does not include numba even though
# requirements.txt lists it.  A compatible wheel (numba 0.59.1 + llvmlite
# 0.42.0) was installed into the repo-local .deps/ directory; adding it here
# lets every branch (reproduce / deep_rl / post_decision) import numba without
# touching the global environment.
import sys as _sys
from pathlib import Path as _Path

_DEPS = _Path(__file__).resolve().parents[1] / ".deps"
if _DEPS.is_dir() and str(_DEPS) not in _sys.path:
    _sys.path.insert(0, str(_DEPS))
