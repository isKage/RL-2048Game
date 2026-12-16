"""Core RL package for the 2048 n-tuple TD reproduction.

Sub-packages:
- ``src.models``   n-tuple networks and checkpoint (de)serialisation
- ``src.envs``     2048 environment adapter around :mod:`GAME`
- ``src.agents``   greedy agents and reference TD learners
- ``src.training`` Numba-accelerated trainer used for the 500k-game experiments
- ``src.utils``    metrics, evaluation and logging helpers
- ``src.serving``  RL policy provider plugged into the GAME web UI
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
