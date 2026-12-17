"""Top-level package for the RL-2048Game project.

Two independent experiment branches live side by side:

- ``src.reproduce`` -- the original 2014 n-tuple TD reproduction (Q-Learning,
  TD-State, TD-Afterstate): agents, models, env adapter usage, training,
  evaluation, serving and utilities;
- ``src.deep_rl`` -- the Deep RL extension (FC-CNN + Global Embedding,
  TD-afterstate and Double DQN).

``src.common`` holds only the algorithm-independent 2048 game rules and the
generic environment protocol that both branches share (no algorithm, model or
branch-specific state encoding).  ``src.integration`` is the thin model
registry / loader / adapter layer used by the unified UI entry point.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
