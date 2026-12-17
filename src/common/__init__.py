"""Algorithm-independent 2048 primitives shared by both experiment branches.

Only code that both ``src.reproduce`` and ``src.deep_rl`` genuinely use lives
here, and it contains no model, policy, trainer or branch-specific state
encoding:

- :mod:`src.common.game_rules` -- the 2048 move/spawn/terminal Numba rule
  primitives and the rule lookup tables (row moves, empty counts, adjacent
  pairs).  The reproduce trainer and the Deep RL env adapter call exactly the
  same functions, which keeps both branches on identical 2048 game semantics;
- :mod:`src.common.envs` -- the generic ``Environment`` protocol and the
  ``Game2048Env`` adapter around the isolated :mod:`GAME.game2048` engine.
"""

__all__ = ["game_rules", "envs"]
