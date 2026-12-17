"""N-tuple network value function for 2048.

Reference implementation of the systematic 17x4-tuple network of Szubert &
Jaskowski (CIG 2014).  A board is encoded as a 4x4 grid of tile exponents
(0 = empty, k = tile 2^k), clamped to ``num_values - 1`` (14 by default).
Each tuple reads the pattern of its four cells and looks it up in its own
LUT; the network value is the sum over all tuples::

    f(s) = sum_i LUT_i[index(pattern_i(s))]

The pattern index is a base-``num_values`` number with the first tuple cell
as the most significant digit (``config.POSITION_WEIGHTS`` = 3375, 225, 15,
1), i.e. the same convention as the Java reference implementation
(``NTuple.address`` / ``NTuples.update``).

Weight updates follow the paper (Section IV-A) and the Java implementation::

    delta = alpha * (target - f(s))
    LUT_i[addr_i(s)] += delta        for every tuple i

which implements ``V(s) <- V(s) + alpha * (target - V(s))`` exactly: f is
linear in the weights and each tuple owns a separate LUT row, so adding the
same TD error to every addressed weight changes f(s) by exactly
``num_tuples * delta`` while the per-weight correction equals ``delta``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.reproduce import config

#: Type alias for anything accepted as a board description: a 4x4 nested
#: sequence of exponents, a flat length-16 sequence, a numpy array, or a
#: board object exposing ``to_exponents()`` (e.g. ``GAME.game2048.Board``).
ExponentsLike = Any


def as_exponent_grid(exponents: ExponentsLike) -> np.ndarray:
    """Return ``exponents`` as a validated ``(4, 4)`` int64 numpy array.

    Accepts a 4x4 nested list/tuple, a flat sequence of 16 exponents, a numpy
    array of either shape, or any object with a ``to_exponents()`` method
    (such as ``GAME.game2048.Board``).  Exponents are *not* clamped here; use
    :func:`encode_exponents` for the clamped, network-ready representation.
    """
    if hasattr(exponents, "to_exponents"):
        exponents = exponents.to_exponents()  # type: ignore[union-attr]
    try:
        grid = np.asarray(exponents)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot interpret exponents as a 4x4 grid: {exc}") from exc
    if grid.shape == (config.BOARD_CELLS,):
        grid = grid.reshape(config.BOARD_SIZE, config.BOARD_SIZE)
    if grid.shape != (config.BOARD_SIZE, config.BOARD_SIZE):
        raise ValueError(
            f"expected a {config.BOARD_SIZE}x{config.BOARD_SIZE} exponent grid "
            f"(or flat {config.BOARD_CELLS}), got shape {grid.shape}"
        )
    if grid.dtype == object or not np.issubdtype(grid.dtype, np.number):
        try:
            grid = grid.astype(np.int64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"exponent grid must contain integers: {exc}") from exc
    return grid.astype(np.int64, copy=False)


def encode_exponents(exponents: ExponentsLike, num_values: int = config.NUM_VALUES) -> np.ndarray:
    """Flatten a board to the network input: 16 row-major exponents in ``[0, c-1]``.

    ``num_values`` is the paper's ``c`` (15): exponent 0 is an empty cell and
    exponent ``k`` is a tile of value ``2**k``; exponents above ``num_values - 1``
    (e.g. a 32768-tile on a 15-value network) are clamped to ``num_values - 1``.
    """
    num_values = int(num_values)
    if num_values < 2:
        raise ValueError(f"num_values must be >= 2, got {num_values}")
    grid = as_exponent_grid(exponents)
    return np.clip(grid, 0, num_values - 1).astype(np.intp).ravel()


def tuple_address(values: Sequence[int], num_values: int = config.NUM_VALUES) -> int:
    """Return the LUT index of a tuple pattern (values clamped to ``[0, c-1]``).

    The first value is the most significant digit, matching
    ``config.POSITION_WEIGHTS`` and the Java reference.  For a 4-tuple with
    ``c = 15`` the address is ``v0*3375 + v1*225 + v2*15 + v3``.
    """
    num_values = int(num_values)
    if num_values < 2:
        raise ValueError(f"num_values must be >= 2, got {num_values}")
    address = 0
    for value in values:
        v = int(value)
        if v < 0:
            v = 0
        elif v >= num_values:
            v = num_values - 1
        address = address * num_values + v
    return address


@dataclass(frozen=True, eq=False)
class TupleLayout:
    """Geometry of an n-tuple network: tuple cells and the number of values.

    ``tuple_cells`` has shape ``(num_tuples, tuple_length)`` and stores, for
    each tuple, the flat row-major cell indices (``row * 4 + col``, 0..15).
    The 17-tuple standard layout comes from :func:`standard_layout`.
    """

    tuple_cells: np.ndarray
    num_values: int = config.NUM_VALUES

    def __post_init__(self) -> None:
        cells = np.asarray(self.tuple_cells, dtype=np.int8)
        if cells.ndim != 2 or cells.shape[0] == 0 or cells.shape[1] == 0:
            raise ValueError(
                "tuple_cells must have shape (num_tuples, tuple_length) with "
                f"both dimensions > 0, got {cells.shape}"
            )
        if int(cells.min()) < 0 or int(cells.max()) >= config.BOARD_CELLS:
            raise ValueError(
                f"tuple cell indices must be in [0, {config.BOARD_CELLS - 1}], "
                f"got range [{int(cells.min())}, {int(cells.max())}]"
            )
        num_values = int(self.num_values)
        if num_values < 2:
            raise ValueError(f"num_values must be >= 2, got {num_values}")
        cells = np.ascontiguousarray(cells)
        cells.setflags(write=False)
        object.__setattr__(self, "tuple_cells", cells)
        object.__setattr__(self, "num_values", num_values)

    @property
    def num_tuples(self) -> int:
        """Number of n-tuples in the network (17 for the standard layout)."""
        return int(self.tuple_cells.shape[0])

    @property
    def tuple_length(self) -> int:
        """Number of cells per tuple (4 for the standard layout)."""
        return int(self.tuple_cells.shape[1])

    @property
    def tuple_weights(self) -> int:
        """Weights per tuple LUT: ``num_values ** tuple_length`` (50,625)."""
        return int(self.num_values ** self.tuple_length)

    @property
    def num_weights(self) -> int:
        """Total number of weights in one network (860,625 for the standard)."""
        return self.num_tuples * self.tuple_weights

    @property
    def position_weights(self) -> tuple[int, ...]:
        """Base-``c`` place values of the tuple cells, most significant first."""
        return tuple(int(self.num_values ** (self.tuple_length - 1 - j)) for j in range(self.tuple_length))

    @property
    def tuple_indices(self) -> np.ndarray:
        """``[0, 1, ..., num_tuples - 1]`` as an index array."""
        return np.arange(self.num_tuples, dtype=np.intp)

    def patterns(self, exponents: ExponentsLike) -> np.ndarray:
        """Clamped ``(num_tuples, tuple_length)`` patterns read from the board."""
        encoded = encode_exponents(exponents, self.num_values)
        return encoded[self.tuple_cells]

    def addresses(self, exponents: ExponentsLike) -> np.ndarray:
        """LUT address of every tuple for the given board, shape ``(num_tuples,)``."""
        encoded = encode_exponents(exponents, self.num_values)
        return self.addresses_from_encoded(encoded)

    def addresses_from_encoded(self, encoded: np.ndarray) -> np.ndarray:
        """Addresses for an already encoded (clamped, flat) board."""
        patterns = encoded[self.tuple_cells]
        weights = np.asarray(self.position_weights, dtype=np.intp)
        return patterns @ weights

    def describe(self) -> str:
        """Human-readable one-line layout description."""
        return (
            f"TupleLayout(tuples={self.num_tuples}, tuple_length={self.tuple_length}, "
            f"num_values={self.num_values}, per_tuple={self.tuple_weights}, total={self.num_weights})"
        )


@lru_cache(maxsize=None)
def standard_layout(num_values: int = config.NUM_VALUES) -> TupleLayout:
    """Return the paper's standard 17-tuple layout (rows, columns, 2x2 squares)."""
    return TupleLayout(tuple_cells=np.asarray(config.TUPLE_CELLS, dtype=np.int8), num_values=num_values)


class NTupleNetwork:
    """Linear n-tuple network approximating a 2048 value function ``V(s)``.

    The network owns a float64 weight matrix of shape
    ``(num_tuples, num_values ** tuple_length)`` (17 x 50,625 for the standard
    layout).  Weights are initialised to zero, as in the paper.  ``seed`` is
    recorded for provenance only; it does not randomise the zero initialisation.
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
        if weights is None:
            self.weights = np.zeros((layout.num_tuples, layout.tuple_weights), dtype=np.float64)
        else:
            w = np.array(weights, dtype=np.float64, copy=True)
            if w.shape != (layout.num_tuples, layout.tuple_weights):
                raise ValueError(
                    f"weights must have shape {(layout.num_tuples, layout.tuple_weights)}, got {w.shape}"
                )
            self.weights = w
        self._cells = layout.tuple_cells
        self._position_weights = np.asarray(layout.position_weights, dtype=np.intp)
        self._tuple_indices = layout.tuple_indices

    # -- geometry ---------------------------------------------------------
    @property
    def tuple_cells(self) -> np.ndarray:
        """``(num_tuples, tuple_length)`` int8 tuple cell indices."""
        return self.layout.tuple_cells

    @property
    def num_tuples(self) -> int:
        """Number of tuple LUTs (17 for the standard layout)."""
        return self.layout.num_tuples

    @property
    def tuple_length(self) -> int:
        """Number of cells per tuple (4 for the standard layout)."""
        return self.layout.tuple_length

    @property
    def num_values(self) -> int:
        """Number of exponent values per cell (15 for the paper's ``c``)."""
        return self.layout.num_values

    @property
    def num_weights(self) -> int:
        """Total number of weights (17 * 50,625 = 860,625 for the standard)."""
        return int(self.weights.size)

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the weight matrix, ``(num_tuples, tuple_weights)``."""
        return (int(self.weights.shape[0]), int(self.weights.shape[1]))

    # -- evaluation -------------------------------------------------------
    def addresses(self, exponents: ExponentsLike) -> np.ndarray:
        """LUT address of each tuple for the given board, shape ``(num_tuples,)``."""
        encoded = encode_exponents(exponents, self.num_values)
        return encoded[self._cells] @ self._position_weights

    def evaluate(self, exponents: ExponentsLike) -> float:
        """Return ``f(s)``: the sum of the addressed LUT entries of all tuples."""
        encoded = encode_exponents(exponents, self.num_values)
        addresses = encoded[self._cells] @ self._position_weights
        return float(self.weights[self._tuple_indices, addresses].sum())

    # -- learning ---------------------------------------------------------
    def value_and_update(
        self, exponents: ExponentsLike, target: float, alpha: float
    ) -> tuple[float, float]:
        """Apply one TD update to ``s``; return ``(old_value, delta)``.

        ``delta = alpha * (target - f(s))`` is added to the LUT entry of
        every tuple at its address, implementing
        ``V(s) <- V(s) + alpha * (target - V(s))``.
        """
        encoded = encode_exponents(exponents, self.num_values)
        addresses = encoded[self._cells] @ self._position_weights
        old_value = float(self.weights[self._tuple_indices, addresses].sum())
        delta = float(alpha) * (float(target) - old_value)
        self.weights[self._tuple_indices, addresses] += delta
        return old_value, delta

    def update(self, exponents: ExponentsLike, target: float, alpha: float) -> float:
        """Apply one TD update to ``s`` and return the weight increment ``delta``."""
        _, delta = self.value_and_update(exponents, target, alpha)
        return delta

    # -- persistence ------------------------------------------------------
    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save the network to an ``.npz`` checkpoint (see :mod:`src.reproduce.models.serialization`)."""
        from .serialization import save_checkpoint

        return save_checkpoint(self, path, metadata)

    @classmethod
    def load(cls, path: str | Path) -> "NTupleNetwork":
        """Load a single-network checkpoint and return the network."""
        network, _ = cls.load_with_metadata(path)
        return network

    @classmethod
    def load_with_metadata(cls, path: str | Path) -> tuple["NTupleNetwork", dict[str, Any]]:
        """Load a checkpoint; return ``(network, metadata)``."""
        from .serialization import load_checkpoint

        value_fn, metadata = load_checkpoint(path)
        if not isinstance(value_fn, NTupleNetwork):
            raise ValueError(f"{path} holds a Q-network checkpoint, not a single NTupleNetwork")
        return value_fn, metadata

    # -- misc -------------------------------------------------------------
    def copy(self) -> "NTupleNetwork":
        """Return an independent deep copy of the network."""
        return NTupleNetwork(layout=self.layout, weights=self.weights, seed=self.seed)

    def describe(self) -> str:
        """Human-readable one-line description of the network."""
        return (
            f"NTupleNetwork(tuples={self.num_tuples}, tuple_length={self.tuple_length}, "
            f"num_values={self.num_values}, weights={self.num_tuples}x{self.weights.shape[1]}="
            f"{self.num_weights:,})"
        )

    def __repr__(self) -> str:
        return self.describe()


__all__ = [
    "ExponentsLike",
    "NTupleNetwork",
    "TupleLayout",
    "as_exponent_grid",
    "encode_exponents",
    "standard_layout",
    "tuple_address",
]
