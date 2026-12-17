"""Pre-computed lookup tables for the fast 2048 n-tuple trainer.

The tables encode exact 2048 move semantics for a row of four tile exponents
(base-16 digits: 0 = empty, k = tile 2^k) and base-15 n-tuple addressing.
They are plain NumPy arrays built once per process in ~0.2 s and shared by
all Numba kernels.  A pure-Python reference of the same rules lives in
``GAME.game2048`` and the kernels are cross-checked against it in the tests.

The algorithm-independent 2048 rule tables (``row_left``, ``row_right``,
``empty_count``, ``row_adjacent_equal``) now come from
:mod:`src.common.game_rules` so the Deep RL branch can use the exact same
rule semantics; only the n-tuple addressing tables live here.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.reproduce import config
from src.common.game_rules import _decode_row, get_game_tables

LUT_W: int = config.TUPLE_WEIGHTS  # 50_625
NUM_TUPLES: int = config.NUM_TUPLES  # 17

def build_tables() -> dict[str, np.ndarray]:
    """Build every read-only lookup table used by the Numba kernels."""
    tables = dict(get_game_tables())
    row_index = np.zeros(1 << 16, dtype=np.int32)

    for code in range(1 << 16):
        values = _decode_row(code)
        clamped = [min(value, config.MAX_EXPONENT) for value in values]
        row_index[code] = (
            clamped[0] * config.POSITION_WEIGHTS[0]
            + clamped[1] * config.POSITION_WEIGHTS[1]
            + clamped[2] * config.POSITION_WEIGHTS[2]
            + clamped[3] * config.POSITION_WEIGHTS[3]
        )

    square_index = np.zeros(1 << 16, dtype=np.int32)
    for top in range(1 << 8):
        a = min(top & 0xF, config.MAX_EXPONENT)
        b = min((top >> 4) & 0xF, config.MAX_EXPONENT)
        for bottom in range(1 << 8):
            c = min(bottom & 0xF, config.MAX_EXPONENT)
            d = min((bottom >> 4) & 0xF, config.MAX_EXPONENT)
            square_index[top | (bottom << 8)] = (
                a * config.POSITION_WEIGHTS[0]
                + b * config.POSITION_WEIGHTS[1]
                + c * config.POSITION_WEIGHTS[2]
                + d * config.POSITION_WEIGHTS[3]
            )

    tuple_cells = np.asarray(config.TUPLE_CELLS, dtype=np.int64)
    tuple_powers = np.tile(
        np.asarray(config.POSITION_WEIGHTS, dtype=np.int64), (config.NUM_TUPLES, 1)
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


def zero_lut() -> np.ndarray:
    """A zero-initialised flat weight array for one n-tuple network."""
    return np.zeros(config.TOTAL_WEIGHTS, dtype=np.float64)


def zero_q_lut() -> np.ndarray:
    """A zero-initialised flat weight array for four Q networks."""
    return np.zeros(4 * config.TOTAL_WEIGHTS, dtype=np.float64)
