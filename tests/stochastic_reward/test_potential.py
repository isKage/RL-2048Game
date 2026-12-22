"""Numerical tests for the board potential Phi (docs/stochastic_reward/doc.tex).

Covered:
* edge contributions: equal -> +w_eq, |diff|=1 -> w_near - w_diff, |diff|>=2 -> -w_diff*d,
  any endpoint empty -> 0;
* Phi_board == literal 24-edge enumeration over random boards -> lookup table & Numba;
* the hard terminal convention Phi(terminal) = 0 (even though Phi_board != 0);
* the documented bound |Phi_board| <= 168;
* the line-table decomposition (4 rows + 4 columns = 24 edges).
"""

from __future__ import annotations

import unittest

import numpy as np

from src.stochastic_reward import potential, tables
from tests.stochastic_reward import reference_step as ref


def _board_from_rows(rows: list[list[int]]) -> int:
    return ref.grid_to_board(rows)


TERMINAL_BOARD = _board_from_rows([
    [2, 1, 4, 3],
    [4, 0, 6, 5],
    [6, 2, 6, 4],
    [1, 5, 2, 6],
])  # not terminal yet: one empty cell (used to build the terminal boundary below)

TERMINAL_FULL = _board_from_rows([
    [1, 2, 1, 2],
    [3, 4, 3, 4],
    [1, 2, 1, 2],
    [3, 4, 3, 4],
])  # full board, no equal orthogonal neighbours -> terminal, Phi_board != 0


class EdgeContributionTests(unittest.TestCase):
    def test_isolated_equal_edge_contributes_w_eq(self) -> None:
        board = _board_from_rows([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(potential.phi_board(board), 2.0)

    def test_isolated_near_edge_contributes_w_near_minus_w_diff(self) -> None:
        board = _board_from_rows([[1, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(potential.phi_board(board), 0.5)  # w_near=1.0 - w_diff*1 = 0.5

    def test_isolated_far_edge_contributes_minus_w_diff_times_d(self) -> None:
        board = _board_from_rows([[1, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(potential.phi_board(board), -1.0)  # -0.5 * |1-3|

    def test_edge_with_empty_endpoint_contributes_zero(self) -> None:
        board = _board_from_rows([[1, 0, 0, 5], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(potential.phi_board(board), 0.0)

    def test_vertical_edges_counted_twice_differently_from_horizontal(self) -> None:
        # column 0 = [1,1,1,1] -> three vertical equal edges = 6.0; no horizontal.
        board = _board_from_rows([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]])
        self.assertEqual(potential.phi_board(board), 6.0)


class PhiBoardRandomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from src.stochastic_reward import config as sr_config

        cls.cfg = sr_config.get_config("pbrs_td_afterstate")
        cls.tables = tables.get_tables(cls.cfg)
        edge = cls.tables["edge_phi"]
        rng = np.random.default_rng(20261222)
        boards = [0, 0x11, TERMINAL_BOARD, TERMINAL_FULL]
        for _ in range(300):
            board = 0
            for cell in range(16):
                board |= int(rng.integers(0, 15)) << (4 * cell)
            boards.append(board)
        cls.boards = boards

    def test_phi_board_equals_literal_edge_enumeration(self) -> None:
        for board in self.boards:
            expected = ref.phi_board_py(board, self.cfg)
            self.assertEqual(potential.phi_board(board), expected, msg=f"board={board:#x}")
            self.assertEqual(
                potential.phi_board(board, self.cfg.w_eq, self.cfg.w_near, self.cfg.w_diff),
                expected,
                msg=f"board={board:#x}",
            )

    def test_lookup_table_and_numba_agree_with_literal_definition(self) -> None:
        edge = self.tables["edge_phi"]
        for board in self.boards:
            expected = ref.phi_board_py(board, self.cfg)
            lut_value = float(potential.phi_board_lut(np.uint64(board), edge))
            self.assertAlmostEqual(lut_value, expected, places=12, msg=f"board={board:#x}")
            self.assertAlmostEqual(
                float(potential.phi_value_nb(
                    np.uint64(board), edge, self.tables["empty_count"],
                    self.tables["row_adjacent_equal"],
                )),
                ref.phi_py(board, self.cfg),
                places=12,
                msg=f"board={board:#x}",
            )

    def test_documented_bound(self) -> None:
        for board in self.boards:
            value = potential.phi_board(board)
            self.assertLessEqual(abs(value), potential.PHI_ABS_BOUND, msg=f"board={board:#x}")
            self.assertLessEqual(abs(value), 168.0)

    def test_all_equal_tiles_reach_positive_bound(self) -> None:
        board = 0
        for cell in range(16):
            board |= 14 << (4 * cell)
        # 24 edges, each equal -> 24 * w_eq = 48
        self.assertEqual(potential.phi_board(board), 48.0)

    def test_alternating_far_tiles_are_negative(self) -> None:
        board = _board_from_rows([
            [1, 14, 1, 14],
            [14, 1, 14, 1],
            [1, 14, 1, 14],
            [14, 1, 14, 1],
        ])
        # every edge has |diff|=13 -> 24 edges * (0 - 0.5*13) = -156
        self.assertEqual(potential.phi_board(board), -156.0)
        self.assertGreaterEqual(potential.phi_board(board), -potential.PHI_ABS_BOUND)

    def test_line_table_decomposition(self) -> None:
        edge = self.tables["edge_phi"]
        for board in self.boards[:80]:
            grid = potential.board_to_grid(board)
            rows = [sum((grid[r][c] << (4 * c)) for c in range(4)) for r in range(4)]
            cols = [sum((grid[r][c] << (4 * r)) for r in range(4)) for c in range(4)]
            expected = sum(float(edge[code]) for code in rows + cols)
            self.assertAlmostEqual(expected, potential.phi_board(board), places=12)


class TerminalConventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from src.stochastic_reward import config as sr_config

        cls.cfg = sr_config.get_config("pbrs_td_afterstate")
        cls.tables = tables.get_tables(cls.cfg)

    def test_terminal_board_is_terminal_and_has_nonzero_phi_board(self) -> None:
        self.assertTrue(potential.is_terminal_board(TERMINAL_FULL))
        self.assertTrue(ref.is_terminal_py(TERMINAL_FULL))
        self.assertNotEqual(potential.phi_board(TERMINAL_FULL), 0.0)

    def test_phi_value_is_forced_to_zero_on_terminal_board(self) -> None:
        self.assertEqual(potential.phi_value(TERMINAL_FULL), 0.0)
        self.assertEqual(ref.phi_py(TERMINAL_FULL, self.cfg), 0.0)
        self.assertEqual(
            float(potential.phi_value_nb(
                np.uint64(TERMINAL_FULL),
                self.tables["edge_phi"],
                self.tables["empty_count"],
                self.tables["row_adjacent_equal"],
            )),
            0.0,
        )

    def test_nonterminal_board_phi_equals_phi_board(self) -> None:
        for board in (0, 0x11, TERMINAL_BOARD):
            self.assertFalse(potential.is_terminal_board(board))
            self.assertEqual(potential.phi_value(board), potential.phi_board(board))
            self.assertEqual(ref.phi_py(board, self.cfg), ref.phi_board_py(board, self.cfg))

    def test_phi_value_terminal_is_zero_for_many_terminal_boards(self) -> None:
        # Build a family of terminal boards by permuting a checkerboard of distinct tiles.
        import itertools

        base = [1, 2, 1, 2, 3, 4, 3, 4, 1, 2, 1, 2, 3, 4, 3, 4]
        seen = 0
        for shift in range(1, 8):
            vals = [(v + shift) % 14 + 1 for v in base]
            board = ref.grid_to_board([vals[4 * r:4 * r + 4] for r in range(4)])
            if potential.is_terminal_board(board):
                self.assertNotEqual(potential.phi_board(board), 0.0)
                self.assertEqual(potential.phi_value(board), 0.0)
                seen += 1
        self.assertGreater(seen, 0)

    def test_afterstate_of_a_legal_move_is_never_terminal(self) -> None:
        # Used by the kernel fast path: a legal move from a non-terminal board
        # always leaves at least one empty cell, so Phi(s') = Phi_board(s').
        rng = np.random.default_rng(7)
        checked = 0
        for _ in range(60):
            board = 0
            for cell in range(16):
                board |= int(rng.integers(0, 6)) << (4 * cell)
            if potential.is_terminal_board(board):
                continue
            for action in range(4):
                nb, _ = ref.apply_move_py(board, action)
                if nb == board:
                    continue
                self.assertFalse(potential.is_terminal_board(nb))
                checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
