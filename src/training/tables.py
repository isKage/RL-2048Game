"""Pre-computed lookup tables for the fast 2048 n-tuple trainer.

The tables encode exact 2048 move semantics for a row of four tile exponents
(base-16 digits: 0 = empty, k = tile 2^k) and base-15 n-tuple addressing.
They are plain NumPy arrays built once per process in ~0.2 s and shared by
all Numba kernels.  A pure-Python reference of the same rules lives in
``GAME.game2048`` and the kernels are cross-checked against it in the tests.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

import config

LUT_W: int = config.TUPLE_WEIGHTS  # 50_625
NUM_TUPLES: int = config.NUM_TUPLES  # 17


def _move_row_left(values: list[int]) -> tuple[list[int], int]:
    """Apply the 2048 LEFT move to one row of four exponents.

    Returns ``(new_row, reward)`` where ``reward`` is the sum of the values of
    all tiles created by merges (e.g. merging two 2-tiles gives 4, merging two
    4-tiles gives 8).  A tile can participate in at most one merge per move.
    """
    # Standard 2048 row move: first drop the zeros (slide), then merge adjacent
    # equal tiles once from the move side.  Merging must happen after sliding so
    # that e.g. [2, 0, 2, 0] LEFT becomes [4, 0, 0, 0] (the zeros are skipped).
    nonzero = [value for value in values if value != 0]
    merged: list[int] = []
    reward = 0
    index = 0
    while index < len(nonzero):
        value = nonzero[index]
        if index + 1 < len(nonzero) and nonzero[index + 1] == value:
            new_value = value + 1
            merged.append(new_value)
            reward += 1 << new_value
            index += 2
        else:
            merged.append(value)
            index += 1
    merged.extend([0] * (4 - len(merged)))
    return merged, reward


def _encode_row(values: list[int]) -> int:
    """Pack four 4-bit exponents into a 16-bit integer (cell 0 in low bits)."""
    return values[0] | (values[1] << 4) | (values[2] << 8) | (values[3] << 12)


def _decode_row(code: int) -> list[int]:
    return [(code >> (4 * index)) & 0xF for index in range(4)]


def build_tables() -> dict[str, np.ndarray]:
    """Build every read-only lookup table used by the Numba kernels."""
    row_left = np.zeros(1 << 16, dtype=np.int64)
    row_right = np.zeros(1 << 16, dtype=np.int64)
    empty_count = np.zeros(1 << 16, dtype=np.int32)
    row_adjacent_equal = np.zeros(1 << 16, dtype=np.bool_)
    row_index = np.zeros(1 << 16, dtype=np.int32)

    for code in range(1 << 16):
        values = _decode_row(code)
        left, reward = _move_row_left(values)
        row_left[code] = _encode_row(left) | (reward << 20)
        reversed_values = values[::-1]
        right_reversed, reward_right = _move_row_left(reversed_values)
        right = right_reversed[::-1]
        row_right[code] = _encode_row(right) | (reward_right << 20)
        empty_count[code] = sum(1 for value in values if value == 0)
        row_adjacent_equal[code] = any(
            values[i] != 0 and values[i] == values[i + 1] for i in range(3)
        )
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
    return {
        "row_left": row_left,
        "row_right": row_right,
        "empty_count": empty_count,
        "row_adjacent_equal": row_adjacent_equal,
        "row_index": row_index,
        "square_index": square_index,
        "tuple_cells": tuple_cells,
        "tuple_powers": tuple_powers,
    }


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