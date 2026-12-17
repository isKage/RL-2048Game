"""Action-value wrapper: four independent n-tuple networks ``V_a(s)``.

Implements the Q-learning value function of the paper (Fig. 4): one
n-tuple network per action, ordered ``[UP, RIGHT, DOWN, LEFT]`` =
``[0, 1, 2, 3]``.  ``weights`` has shape ``(4, 17, 50625)`` so a checkpoint
stores the four networks in a single array (see DEV_SPEC data formats).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .ntuple import (
    ExponentsLike,
    TupleLayout,
    encode_exponents,
    standard_layout,
)

#: Canonical action order shared by every component.
ACTION_NAMES: tuple[str, str, str, str] = ("UP", "RIGHT", "DOWN", "LEFT")
#: Number of actions in 2048.
NUM_ACTIONS: int = 4


def normalize_action(action: Any) -> int:
    """Convert an action (``Action`` enum, int, or action name) to an index 0..3."""
    if isinstance(action, str):
        name = action.strip().upper()
        if name in ACTION_NAMES:
            return ACTION_NAMES.index(name)
        if name.isdigit() and 0 <= int(name) < NUM_ACTIONS:
            return int(name)
        raise ValueError(f"unknown action name {action!r}; expected one of {ACTION_NAMES}")
    try:
        index = int(action)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"action must be an integer in 0..3 or an action name, got {action!r}") from exc
    if not 0 <= index < NUM_ACTIONS:
        raise ValueError(f"action index must be in 0..3, got {index}")
    return index


class QValueFunctions:
    """Four n-tuple networks ``V_UP, V_RIGHT, V_DOWN, V_LEFT`` for Q-learning.

    ``weights`` is a float64 array of shape ``(4, num_tuples, tuple_weights)``
    (4 x 17 x 50,625 by default), zero-initialised.  ``evaluate`` returns all
    four action values for the *current* state ``s``; ``update`` adjusts only
    the chosen action network, matching paper Fig. 4.
    """

    def __init__(
        self,
        layout: TupleLayout | None = None,
        weights: np.ndarray | None = None,
        seed: int | None = None,
    ) -> None:
        if layout is None:
            layout = standard_layout()
        if not isinstance(layout, TupleLayout):
            layout = TupleLayout(tuple_cells=np.asarray(layout, dtype=np.int8))
        self.layout: TupleLayout = layout
        self.seed: int | None = None if seed is None else int(seed)
        expected = (NUM_ACTIONS, layout.num_tuples, layout.tuple_weights)
        if weights is None:
            self.weights = np.zeros(expected, dtype=np.float64)
        else:
            w = np.array(weights, dtype=np.float64, copy=True)
            if w.shape != expected:
                raise ValueError(f"weights must have shape {expected}, got {w.shape}")
            self.weights = w
        self._cells = layout.tuple_cells
        self._position_weights = np.asarray(layout.position_weights, dtype=np.intp)
        self._tuple_indices = layout.tuple_indices

    # -- geometry ---------------------------------------------------------
    @property
    def num_actions(self) -> int:
        """Number of action networks (4)."""
        return NUM_ACTIONS

    @property
    def tuple_cells(self) -> np.ndarray:
        """``(num_tuples, tuple_length)`` int8 tuple cell indices."""
        return self.layout.tuple_cells

    @property
    def num_tuples(self) -> int:
        """Number of tuple LUTs per action network (17)."""
        return self.layout.num_tuples

    @property
    def tuple_length(self) -> int:
        """Number of cells per tuple (4)."""
        return self.layout.tuple_length

    @property
    def num_values(self) -> int:
        """Number of exponent values per cell (15)."""
        return self.layout.num_values

    @property
    def num_weights(self) -> int:
        """Total number of weights across the four networks (3,442,500)."""
        return int(self.weights.size)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape of the weight tensor, ``(4, num_tuples, tuple_weights)``."""
        return (int(self.weights.shape[0]), int(self.weights.shape[1]), int(self.weights.shape[2]))

    # -- evaluation -------------------------------------------------------
    def addresses(self, exponents: ExponentsLike) -> np.ndarray:
        """LUT address of each tuple for the given board, shape ``(num_tuples,)``."""
        encoded = encode_exponents(exponents, self.num_values)
        return encoded[self._cells] @ self._position_weights

    def evaluate(self, exponents: ExponentsLike) -> np.ndarray:
        """Return ``[V_UP(s), V_RIGHT(s), V_DOWN(s), V_LEFT(s)]`` for state ``s``."""
        encoded = encode_exponents(exponents, self.num_values)
        addresses = encoded[self._cells] @ self._position_weights
        return self.weights[:, self._tuple_indices, addresses].sum(axis=1)

    def evaluate_action(self, action: Any, exponents: ExponentsLike) -> float:
        """Return ``V_a(s)`` for the action ``action`` (index, enum or name)."""
        index = normalize_action(action)
        encoded = encode_exponents(exponents, self.num_values)
        addresses = encoded[self._cells] @ self._position_weights
        return float(self.weights[index, self._tuple_indices, addresses].sum())

    # -- learning ---------------------------------------------------------
    def value_and_update(
        self, action: Any, exponents: ExponentsLike, target: float, alpha: float
    ) -> tuple[float, float]:
        """Apply one Q update to ``V_action(s)``; return ``(old_value, delta)``.

        Only the chosen action network is changed.  ``delta = alpha *
        (target - V_action(s))`` is added to every tuple address of that
        network (paper Section IV-A).
        """
        index = normalize_action(action)
        encoded = encode_exponents(exponents, self.num_values)
        addresses = encoded[self._cells] @ self._position_weights
        old_value = float(self.weights[index, self._tuple_indices, addresses].sum())
        delta = float(alpha) * (float(target) - old_value)
        self.weights[index, self._tuple_indices, addresses] += delta
        return old_value, delta

    def update(self, action: Any, exponents: ExponentsLike, target: float, alpha: float) -> float:
        """Apply one Q update to ``V_action(s)`` and return the increment ``delta``."""
        _, delta = self.value_and_update(action, exponents, target, alpha)
        return delta

    # -- persistence ------------------------------------------------------
    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save the four networks to an ``.npz`` checkpoint."""
        from .serialization import save_checkpoint

        return save_checkpoint(self, path, metadata)

    @classmethod
    def load(cls, path: str | Path) -> "QValueFunctions":
        """Load a Q-network checkpoint and return the wrapper."""
        value_fn, _ = cls.load_with_metadata(path)
        return value_fn

    @classmethod
    def load_with_metadata(cls, path: str | Path) -> tuple["QValueFunctions", dict[str, Any]]:
        """Load a checkpoint; return ``(value_functions, metadata)``."""
        from .serialization import load_checkpoint

        value_fn, metadata = load_checkpoint(path)
        if not isinstance(value_fn, QValueFunctions):
            raise ValueError(f"{path} holds a single-network checkpoint, not QValueFunctions")
        return value_fn, metadata

    # -- misc -------------------------------------------------------------
    def copy(self) -> "QValueFunctions":
        """Return an independent deep copy of the four networks."""
        return QValueFunctions(layout=self.layout, weights=self.weights, seed=self.seed)

    def describe(self) -> str:
        """Human-readable one-line description of the value functions."""
        return (
            "QValueFunctions(actions=[UP, RIGHT, DOWN, LEFT], "
            f"tuples={self.num_tuples}, "
            f"tuple_length={self.tuple_length}, num_values={self.num_values}, "
            f"weights=4x{self.num_tuples}x{self.weights.shape[2]}={self.num_weights:,})"
        )

    def __repr__(self) -> str:
        return self.describe()


__all__ = [
    "ACTION_NAMES",
    "NUM_ACTIONS",
    "QValueFunctions",
    "normalize_action",
]
