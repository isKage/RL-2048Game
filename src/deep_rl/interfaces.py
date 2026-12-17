"""Structural interfaces shared by the Deep RL methods.

These Protocols / value objects are deliberately small and torch-free so that
the UI adapter (``ui_adapter.py``) can depend on ``PlayerPort`` only and never
import optimizers, replay buffers or the trainer.

Action ids follow the *existing* 2014 / GAME mapping and are never reordered:

    UP = 0, RIGHT = 1, DOWN = 2, LEFT = 3

Board observations use the same exponent convention as ``GAME.game2048.Board``
(``0`` = empty, ``k`` = tile ``2**k``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

BOARD_SIZE = 4
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
WIN_TILE = 2048
WIN_EXPONENT = 11  # 2**11 == 2048
NUM_VALUE_CHANNELS = 16  # empty + 2^1 .. 2^15 (32768); larger tiles saturate
NUM_POSITION_CHANNELS = 8  # 4 row one-hot + 4 column one-hot
MAX_REPRESENTABLE_EXPONENT = 15  # 4-bit nibble in the existing 2014 kernels


class Action(IntEnum):
    """Internal unified action enumeration (identical order to GAME / 2014)."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


ACTION_NAMES: tuple[str, ...] = ("UP", "RIGHT", "DOWN", "LEFT")
ACTION_LABELS: tuple[str, ...] = ("up", "right", "down", "left")
LEGAL_ACTIONS: tuple[int, ...] = (0, 1, 2, 3)


class IllegalActionError(ValueError):
    """Raised when a caller tries to execute an action that is not legal."""


@dataclass(frozen=True)
class BoardObservation:
    """Immutable 4x4 board of tile exponents (``0`` empty, ``k`` -> ``2**k``).

    The canonical in-memory form for the adapter / UI boundary is a tuple of
    tuples (hashable, comparable, torch-free).  Fast training code keeps the
    same board packed in a uint64 (the existing 2014 representation) and only
    materialises ``BoardObservation`` at API boundaries.
    """

    exponents: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        rows = tuple(tuple(int(v) for v in row) for row in self.exponents)
        if len(rows) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in rows):
            raise ValueError(f"BoardObservation must be {BOARD_SIZE}x{BOARD_SIZE}")
        if any(v < 0 for row in rows for v in row):
            raise ValueError("tile exponents must be non-negative")
        object.__setattr__(self, "exponents", rows)

    # -- construction ------------------------------------------------------ #
    @classmethod
    def from_numpy(cls, grid: Any) -> "BoardObservation":
        arr = np.asarray(grid, dtype=np.int64)
        if arr.shape != (BOARD_SIZE, BOARD_SIZE):
            raise ValueError(f"expected {(BOARD_SIZE, BOARD_SIZE)} grid, got {arr.shape}")
        return cls(tuple(tuple(int(v) for v in row) for row in arr.tolist()))

    @classmethod
    def from_game_board(cls, board: Any) -> "BoardObservation":
        """Build from a ``GAME.game2048.Board`` (duck-typed ``to_exponents()``)."""
        return cls.from_numpy(board.to_exponents())

    @classmethod
    def empty(cls) -> "BoardObservation":
        return cls(tuple(tuple(0 for _ in range(BOARD_SIZE)) for _ in range(BOARD_SIZE)))

    @classmethod
    def from_flat(cls, flat: Sequence[int]) -> "BoardObservation":
        values = [int(v) for v in flat]
        if len(values) != NUM_CELLS:
            raise ValueError(f"expected {NUM_CELLS} exponents, got {len(values)}")
        return cls(tuple(tuple(values[r * BOARD_SIZE : (r + 1) * BOARD_SIZE]) for r in range(BOARD_SIZE)))

    # -- conversions ------------------------------------------------------- #
    def to_numpy(self) -> np.ndarray:
        return np.asarray(self.exponents, dtype=np.int8)

    def flat(self) -> tuple[int, ...]:
        return tuple(v for row in self.exponents for v in row)

    def to_game_board(self) -> Any:
        """Materialise a ``GAME.game2048.Board`` from the exponents."""
        from GAME.game2048 import Board  # local import keeps interfaces torch/GAME-free at import time

        return Board.from_exponents(self.exponents)

    # -- queries ----------------------------------------------------------- #
    def max_tile(self) -> int:
        best = max(self.flat())
        return 0 if best == 0 else (1 << best)

    def max_exponent(self) -> int:
        return max(self.flat())

    def reached_2048(self) -> bool:
        return self.max_exponent() >= WIN_EXPONENT


@dataclass
class StepResult:
    """Result of one *valid* environment step (one move + one random spawn)."""

    next_board: BoardObservation
    reward: float
    terminated: bool
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class GameEnvPort(Protocol):
    """Minimal environment contract consumed by agents / rollouts."""

    def reset(self, seed: int | None = None) -> BoardObservation:
        ...

    def legal_actions(self) -> list[int]:
        ...

    def get_afterstate(self, action: int) -> tuple[BoardObservation, float]:
        ...

    def step(self, action: int) -> StepResult:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class PlayerPort(Protocol):
    """UI-facing policy contract (see ``GAME.server.PolicyProvider``)."""

    def select_action(self, board: BoardObservation, legal_actions: list[int]) -> int:
        ...


__all__ = [
    "ACTION_LABELS",
    "ACTION_NAMES",
    "Action",
    "BOARD_SIZE",
    "BoardObservation",
    "GameEnvPort",
    "IllegalActionError",
    "LEGAL_ACTIONS",
    "MAX_REPRESENTABLE_EXPONENT",
    "NUM_CELLS",
    "NUM_POSITION_CHANNELS",
    "NUM_VALUE_CHANNELS",
    "PlayerPort",
    "StepResult",
    "WIN_EXPONENT",
    "WIN_TILE",
]
