"""Structural interface implemented by 2048 environments.

The RL learners and agents only rely on this small protocol, so they can be
unit-tested with deterministic mock environments and also drive the real
:class:`src.common.envs.game2048_env.Game2048Env` (or a read-only board view built
from a live ``GAME`` board by the policy provider).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Environment(Protocol):
    """Minimal duck-typed interface of a 2048 environment.

    Actions are opaque objects understood by the environment (``GAME``'s
    ``Action`` IntEnum in practice); the canonical order is ``[UP, RIGHT,
    DOWN, LEFT]``, which :meth:`legal_actions` must preserve.
    """

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Start a new game (reseed when ``seed`` is given) and return the state."""
        ...

    def state(self) -> np.ndarray:
        """Current board as a ``(4, 4)`` array of tile exponents."""
        ...

    def board_exponents(self) -> np.ndarray:
        """Alias of :meth:`state` returning the ``(4, 4)`` exponent grid."""
        ...

    def legal_actions(self) -> list[Any]:
        """Legal actions in canonical order ``[UP, RIGHT, DOWN, LEFT]``."""
        ...

    def afterstate(self, action: Any) -> tuple[Any, float]:
        """Deterministic slide+merge result of ``action`` as ``(afterstate_board, reward)``."""
        ...

    def possible_next_states(self, afterstate: Any) -> list[tuple[float, Any]]:
        """All random-tile successors of an afterstate as ``(probability, board)``."""
        ...

    def step(self, action: Any) -> Any:
        """Apply ``action`` to the game and return a step outcome object."""
        ...

    def is_terminal(self) -> bool:
        """Whether no legal move remains."""
        ...

    def max_tile(self) -> int:
        """Largest tile value currently on the board."""
        ...

    @property
    def score(self) -> int:
        """Current game score (sum of merge rewards)."""
        ...


__all__ = ["Environment"]
