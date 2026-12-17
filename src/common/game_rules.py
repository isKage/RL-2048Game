"""Algorithm-independent 2048 game-rule kernels and lookup tables.

These primitives were extracted verbatim from the original 2014 reproduction
(``src/reproduce/training/kernels.py`` and ``src/reproduce/training/tables.py``)
because both experiment branches rely on exactly the same 2048 rules:

* the reproduce n-tuple trainer (``src.reproduce.training.kernels``) and its
  evaluation/rollout code;
* the Deep RL env adapter and batched rollout engines
  (``src.deep_rl.env_adapter``, ``src.deep_rl.rollout``).

Board representation: 16 tile exponents packed as 4-bit nibbles in a ``uint64``
(cell ``i`` at bits ``4*i``; row-major).  Nothing in this module is specific to
a model, a policy, training or either experiment branch.

The Numba primitives below are byte-for-byte the original implementations; the
row lookup tables hold exactly the same arrays as the shared subset of the old
``src.reproduce.training.tables.get_tables()``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Board primitives (moved verbatim from src/reproduce/training/kernels.py)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _row_codes(b):
    r0 = np.int64(b & np.uint64(0xFFFF))
    r1 = np.int64((b >> np.uint64(16)) & np.uint64(0xFFFF))
    r2 = np.int64((b >> np.uint64(32)) & np.uint64(0xFFFF))
    r3 = np.int64((b >> np.uint64(48)) & np.uint64(0xFFFF))
    return r0, r1, r2, r3


@njit(cache=True)
def _col_code(b, c):
    return np.int64(
        ((b >> np.uint64(4 * c)) & np.uint64(15))
        | (((b >> np.uint64(4 * (c + 4))) & np.uint64(15)) << np.uint64(4))
        | (((b >> np.uint64(4 * (c + 8))) & np.uint64(15)) << np.uint64(8))
        | (((b >> np.uint64(4 * (c + 12))) & np.uint64(15)) << np.uint64(12))
    )


@njit(cache=True)
def apply_move_nb(b, action, row_left, row_right):
    """Apply one 2048 move to board ``b``; returns ``(new_board, reward)``.

    Actions: 0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT.  An illegal move returns
    the unchanged board and reward 0.
    """
    new_b = np.uint64(0)
    reward = np.int64(0)
    if action == 3:  # LEFT
        for r in range(4):
            code = np.int64((b >> np.uint64(16 * r)) & np.uint64(0xFFFF))
            packed = row_left[code]
            new_b |= np.uint64(packed & 0xFFFF) << np.uint64(16 * r)
            reward += packed >> 20
    elif action == 1:  # RIGHT
        for r in range(4):
            code = np.int64((b >> np.uint64(16 * r)) & np.uint64(0xFFFF))
            packed = row_right[code]
            new_b |= np.uint64(packed & 0xFFFF) << np.uint64(16 * r)
            reward += packed >> 20
    elif action == 0:  # UP
        for c in range(4):
            code = _col_code(b, c)
            packed = row_left[code]
            nc = np.uint64(packed & 0xFFFF)
            reward += packed >> 20
            new_b |= (nc & np.uint64(15)) << np.uint64(4 * c)
            new_b |= ((nc >> np.uint64(4)) & np.uint64(15)) << np.uint64(4 * (c + 4))
            new_b |= ((nc >> np.uint64(8)) & np.uint64(15)) << np.uint64(4 * (c + 8))
            new_b |= ((nc >> np.uint64(12)) & np.uint64(15)) << np.uint64(4 * (c + 12))
    else:  # DOWN
        for c in range(4):
            code = _col_code(b, c)
            packed = row_right[code]
            nc = np.uint64(packed & 0xFFFF)
            reward += packed >> 20
            new_b |= (nc & np.uint64(15)) << np.uint64(4 * c)
            new_b |= ((nc >> np.uint64(4)) & np.uint64(15)) << np.uint64(4 * (c + 4))
            new_b |= ((nc >> np.uint64(8)) & np.uint64(15)) << np.uint64(4 * (c + 8))
            new_b |= ((nc >> np.uint64(12)) & np.uint64(15)) << np.uint64(4 * (c + 12))
    return new_b, reward


@njit(cache=True)
def is_terminal_nb(b, empty_count, row_adjacent_equal):
    """True iff board ``b`` has no empty cell and no equal adjacent pair."""
    r0, r1, r2, r3 = _row_codes(b)
    empties = empty_count[r0] + empty_count[r1] + empty_count[r2] + empty_count[r3]
    if empties > 0:
        return False
    if (row_adjacent_equal[r0] or row_adjacent_equal[r1]
            or row_adjacent_equal[r2] or row_adjacent_equal[r3]):
        return False
    if (row_adjacent_equal[_col_code(b, 0)] or row_adjacent_equal[_col_code(b, 1)]
            or row_adjacent_equal[_col_code(b, 2)] or row_adjacent_equal[_col_code(b, 3)]):
        return False
    return True


@njit(cache=True)
def max_exponent(b):
    """Largest tile exponent on board ``b`` (11 means a 2048 tile)."""
    best = np.int64(0)
    for i in range(16):
        value = np.int64((b >> np.uint64(4 * i)) & np.uint64(15))
        if value > best:
            best = value
    return best


@njit(cache=True)
def _next_rand(state):
    """SplitMix64: returns ``(new_state, 64-bit random value)``."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return state, z


@njit(cache=True)
def add_random_tile_nb(b, state, empty_count):
    """Place a random 2-tile (p=0.9) or 4-tile (p=0.1) on a random empty cell."""
    r0, r1, r2, r3 = _row_codes(b)
    empties = empty_count[r0] + empty_count[r1] + empty_count[r2] + empty_count[r3]
    state, rnd = _next_rand(state)
    target = np.int64(rnd % np.uint64(empties))
    seen = np.int64(0)
    cell = np.int64(0)
    for i in range(16):
        if ((b >> np.uint64(4 * i)) & np.uint64(15)) == 0:
            if seen == target:
                cell = i
                break
            seen += 1
    state, rnd2 = _next_rand(state)
    tile = np.uint64(2) if (rnd2 % np.uint64(10)) == 0 else np.uint64(1)
    return b | (tile << np.uint64(4 * cell)), state


# ---------------------------------------------------------------------------
# Pure-Python row helpers and rule lookup tables (moved verbatim from
# src/reproduce/training/tables.py)
# ---------------------------------------------------------------------------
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


def build_game_tables() -> dict[str, np.ndarray]:
    """Build the 2048 rule lookup tables shared by both branches."""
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

    return {
        "row_left": row_left,
        "row_right": row_right,
        "empty_count": empty_count,
        "row_adjacent_equal": row_adjacent_equal,
    }


@lru_cache(maxsize=1)
def get_game_tables() -> dict[str, np.ndarray]:
    """Return the (cached) 2048 rule lookup tables for this process."""
    return build_game_tables()


__all__ = [
    "_row_codes",
    "_col_code",
    "apply_move_nb",
    "is_terminal_nb",
    "max_exponent",
    "_next_rand",
    "add_random_tile_nb",
    "_move_row_left",
    "_encode_row",
    "_decode_row",
    "build_game_tables",
    "get_game_tables",
]
