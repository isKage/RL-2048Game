"""Original 2014 n-tuple TD reproduction (``reproduce``) package.

This branch is self-contained and does not import ``src.deep_rl``.  It contains
the three n-tuple TD methods (Q-Learning, TD-State, TD-Afterstate), their
networks, the Numba trainer, evaluation utilities and the reproduce-only
serving provider.

Sub-packages:
- ``src.reproduce.models``   n-tuple networks and checkpoint (de)serialisation
- ``src.reproduce.agents``   greedy agents and reference TD learners
- ``src.reproduce.training`` Numba-accelerated trainer used for the 500k-game experiments
- ``src.reproduce.utils``    metrics, evaluation and logging helpers
- ``src.reproduce.serving``  RL policy provider plugged into the GAME web UI

Shared, algorithm-independent 2048 game rules and the generic environment
protocol live in :mod:`src.common`; the unified UI model registry lives in
:mod:`src.integration`.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"