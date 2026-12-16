"""2048 environment adapters.

``Game2048Env`` wraps the isolated game engine in ``GAME/game2048.py``;
``Environment`` is the small structural protocol the agents and learners rely on.
"""

from __future__ import annotations

from .base import Environment
from .game2048_env import (
    CANONICAL_ACTION_NAMES,
    PROB_FOUR,
    PROB_TWO,
    Game2048Env,
    StepOutcome,
    exponents_from_board,
)

__all__ = [
    "CANONICAL_ACTION_NAMES",
    "Environment",
    "Game2048Env",
    "PROB_FOUR",
    "PROB_TWO",
    "StepOutcome",
    "exponents_from_board",
]
