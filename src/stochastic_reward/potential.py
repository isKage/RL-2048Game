"""Board potential Phi for the two-stage paired PBRS methods.

The 4x4 board tile exponents live in a uint64 (cell i at bits 4*i, row-major).
With the 24 orthogonal undirected edges E (12 horizontal + 12 vertical)::

    Phi_board(x) = sum_{(i,j) in E, e_i>0, e_j>0}
                     [ w_eq * 1(e_i = e_j)
                     + w_near * 1(|e_i - e_j| = 1)
                     - w_diff * |e_i - e_j| ]

The hard terminal convention is ``Phi(x) = 0`` whenever x has no legal action
(``Phi = Phi_board`` otherwise); it makes the paired shaping telescoping under
gamma = 1 and preserves the optimal policy.

Implementation notes
--------------------
Phi_board is a sum of 12 horizontal edge terms (3 per row) and 12 vertical edge
terms (3 per column).  A line of four exponents is a 16-bit code, so a single
65,536-entry float64 table ``edge_phi`` stores the three-edge contribution of
any row or column.  ``phi_board_lut`` is then eight table lookups.  This is the
fast path used inside the Numba training kernels; the literal edge loop
``phi_board`` below is the independent pure-Python reference.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.common.game_rules import _col_code, _row_codes, is_terminal_nb

BOARD_SIZE: int = 4
NUM_EDGES: int = 24
#: |Phi_board(x)| <= 24 * max(w_eq, w_diff * 14) for the default weights = 168.
PHI_ABS_BOUND: float = 168.0
DEFAULT_W_EQ: float = 2.0
DEFAULT_W_NEAR: float = 1.0
DEFAULT_W_DIFF: float = 0.5


# ---------------------------------------------------------------------------
# Pure-Python reference helpers
# ---------------------------------------------------------------------------
def board_to_grid(board: int) -> list[list[int]]:
    """Unpack a 16-nibble board into a 4x4 grid of exponents."""
    value = int(board)
    return [
        [(value >> (4 * (4 * row + col))) & 0xF for col in range(4)]
        for row in range(4)
    ]


def grid_to_board(grid: list[list[int]] | tuple[tuple[int, ...], ...]) -> int:
    """Pack a 4x4 grid of exponents into the kernel uint64 board layout."""
    board = 0
    for row in range(4):
        for col in range(4):
            board |= (int(grid[row][col]) & 0xF) << (4 * (4 * row + col))
    return board


def is_terminal_board(board: int) -> bool:
    """True iff the board has no empty cell and no equal orthogonal neighbours."""
    grid = board_to_grid(board)
    for row in range(4):
        for col in range(4):
            value = grid[row][col]
            if value == 0:
                return False
            if col + 1 < 4 and grid[row][col + 1] == value:
                return False
            if row + 1 < 4 and grid[row + 1][col] == value:
                return False
    return True


def _edge_term(e_i: int, e_j: int, w_eq: float, w_near: float, w_diff: float) -> float:
    if e_i <= 0 or e_j <= 0:
        return 0.0
    d = abs(int(e_i) - int(e_j))
    value = 0.0
    if d == 0:
        value += w_eq
    elif d == 1:
        value += w_near
    value -= w_diff * d
    return value


def phi_board(
    board: int,
    w_eq: float = DEFAULT_W_EQ,
    w_near: float = DEFAULT_W_NEAR,
    w_diff: float = DEFAULT_W_DIFF,
) -> float:
    """Literal edge enumeration of Phi_board (no terminal adjustment)."""
    grid = board_to_grid(board)
    total = 0.0
    for row in range(4):
        for col in range(4):
            if col + 1 < 4:
                total += _edge_term(grid[row][col], grid[row][col + 1], w_eq, w_near, w_diff)
            if row + 1 < 4:
                total += _edge_term(grid[row][col], grid[row + 1][col], w_eq, w_near, w_diff)
    return total


def phi_value(
    board: int,
    w_eq: float = DEFAULT_W_EQ,
    w_near: float = DEFAULT_W_NEAR,
    w_diff: float = DEFAULT_W_DIFF,
) -> float:
    """The potential with the hard terminal convention: Phi(terminal) = 0."""
    if is_terminal_board(board):
        return 0.0
    return phi_board(board, w_eq, w_near, w_diff)


# ---------------------------------------------------------------------------
# Fast lookup-table path (Numba)
# ---------------------------------------------------------------------------
def build_edge_phi_table(
    w_eq: float = DEFAULT_W_EQ,
    w_near: float = DEFAULT_W_NEAR,
    w_diff: float = DEFAULT_W_DIFF,
) -> np.ndarray:
    """65,536-entry table: three-edge contribution of a 4-cell line code."""
    table = np.zeros(1 << 16, dtype=np.float64)
    for code in range(1 << 16):
        total = 0.0
        for pos in range(3):
            e_i = (code >> (4 * pos)) & 0xF
            e_j = (code >> (4 * (pos + 1))) & 0xF
            total += _edge_term(e_i, e_j, w_eq, w_near, w_diff)
        table[code] = total
    return table


@njit(cache=True)
def phi_board_lut(b, edge_phi):
    """Phi_board(b) = 4 row edges + 4 column edges from the line table."""
    r0, r1, r2, r3 = _row_codes(b)
    return (
        edge_phi[r0]
        + edge_phi[r1]
        + edge_phi[r2]
        + edge_phi[r3]
        + edge_phi[_col_code(b, 0)]
        + edge_phi[_col_code(b, 1)]
        + edge_phi[_col_code(b, 2)]
        + edge_phi[_col_code(b, 3)]
    )


@njit(cache=True)
def phi_value_nb(b, edge_phi, empty_count, row_adjacent_equal):
    """Numba Phi with the hard terminal convention (Phi(terminal) = 0)."""
    if is_terminal_nb(b, empty_count, row_adjacent_equal):
        return np.float64(0.0)
    return phi_board_lut(b, edge_phi)


__all__ = [
    "BOARD_SIZE",
    "DEFAULT_W_DIFF",
    "DEFAULT_W_EQ",
    "DEFAULT_W_NEAR",
    "NUM_EDGES",
    "PHI_ABS_BOUND",
    "board_to_grid",
    "build_edge_phi_table",
    "grid_to_board",
    "is_terminal_board",
    "phi_board",
    "phi_board_lut",
    "phi_value",
    "phi_value_nb",
]
