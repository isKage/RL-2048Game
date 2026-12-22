"""Lookup tables for the post-decision n-tuple kernels.

The 2048 rule tables (row_left, row_right, empty_count, row_adjacent_equal)
come from ``src.common.game_rules``, the algorithm-independent shared module.
The n-tuple addressing tables (row_index, square_index, tuple_cells,
tuple_powers) are rebuilt here from the post_decision config so this branch does
not import anything from src.reproduce.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.common.game_rules import get_game_tables

from .config import PostDecisionConfig, get_config

#: Weights per 4-tuple (15 ** 4).
LUT_W: int = 50625
#: 4 rows + 4 columns + 9 2x2 squares.
NUM_TUPLES: int = 17


def build_tables(cfg: PostDecisionConfig | None = None) -> dict[str, np.ndarray]:
    """Build every read-only lookup table used by the Numba kernels."""
    if cfg is None:
        cfg = get_config("td_afterstate")
    tables: dict[str, np.ndarray] = dict(get_game_tables())
    row_index = np.zeros(1 << 16, dtype=np.int32)
    w0, w1, w2, w3 = cfg.position_weights

    for code in range(1 << 16):
        values = [
            (code >> (4 * index)) & 0xF for index in range(cfg.tuple_length)
        ]
        clamped = [min(value, cfg.max_exponent) for value in values]
        row_index[code] = (
            clamped[0] * w0 + clamped[1] * w1 + clamped[2] * w2 + clamped[3] * w3
        )

    square_index = np.zeros(1 << 16, dtype=np.int32)
    for top in range(1 << 8):
        a = min(top & 0xF, cfg.max_exponent)
        b = min((top >> 4) & 0xF, cfg.max_exponent)
        for bottom in range(1 << 8):
            c = min(bottom & 0xF, cfg.max_exponent)
            d = min((bottom >> 4) & 0xF, cfg.max_exponent)
            square_index[top | (bottom << 8)] = (
                a * w0 + b * w1 + c * w2 + d * w3
            )

    tuple_cells = np.asarray(cfg.tuple_cells, dtype=np.int64)
    tuple_powers = np.tile(
        np.asarray(cfg.position_weights, dtype=np.int64), (cfg.num_tuples, 1)
    )
    tables.update(
        {
            "row_index": row_index,
            "square_index": square_index,
            "tuple_cells": tuple_cells,
            "tuple_powers": tuple_powers,
        }
    )
    return tables


@lru_cache(maxsize=1)
def get_tables() -> dict[str, np.ndarray]:
    """Return the (cached) lookup tables for this process."""
    return build_tables()


def table_kwargs() -> dict[str, np.ndarray]:
    """Keyword arguments passed to the Numba kernels."""
    tables = get_tables()
    return {
        "row_left": tables["row_left"],
        "row_right": tables["row_right"],
        "empty_count": tables["empty_count"],
        "row_index": tables["row_index"],
        "square_index": tables["square_index"],
        "row_adjacent_equal": tables["row_adjacent_equal"],
        "tuple_cells": tables["tuple_cells"],
        "tuple_powers": tables["tuple_powers"],
    }


def zero_weights(cfg: PostDecisionConfig | None = None) -> np.ndarray:
    """Zero-initialised flat weight vector for one n-tuple (U) table."""
    if cfg is None:
        cfg = get_config("td_afterstate")
    return np.zeros(cfg.total_weights, dtype=np.float64)


def zero_dual_weights(
    cfg: PostDecisionConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-initialised (V, U) flat weight vectors for Coupled Dual-TD."""
    if cfg is None:
        cfg = get_config("td_coupled_dual")
    return (
        np.zeros(cfg.total_weights, dtype=np.float64),
        np.zeros(cfg.total_weights, dtype=np.float64),
    )


def weights_from_flat(flat: np.ndarray, cfg: PostDecisionConfig | None = None) -> np.ndarray:
    """Reshape a flat kernel weight vector to the checkpoint shape."""
    if cfg is None:
        cfg = get_config("td_afterstate")
    return np.ascontiguousarray(flat, dtype=np.float64).reshape(
        cfg.num_tuples, cfg.tuple_weights
    )


def flat_from_weights(weights: np.ndarray) -> np.ndarray:
    """Flatten checkpoint weights for the Numba kernels."""
    return np.ascontiguousarray(weights, dtype=np.float64).ravel()


__all__ = [
    "LUT_W",
    "NUM_TUPLES",
    "build_tables",
    "flat_from_weights",
    "get_tables",
    "table_kwargs",
    "weights_from_flat",
    "zero_dual_weights",
    "zero_weights",
]
