"""Unit tests for GAME/game2048.py.

Run from the project root with either of::

    python -m unittest discover -s GAME/tests -t . -v
    python -m unittest GAME.tests.test_game2048 -v

Besides hard-coded tricky merge cases, ``JavaReferenceTests`` cross-checks the
engine against a faithful port of the reference rules in
``2048-master/.../State2048.java`` (rotate + moveUp) on random boards.
"""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from GAME.game2048 import (  # noqa: E402
    ACTION_NAMES,
    BOARD_SIZE,
    NUM_INITIAL_TILES,
    PROB_FOUR,
    PROB_TWO,
    RANDOM_FOUR_PROB,
    WIN_TILE,
    Action,
    Board,
    Game2048,
    MergeEvent,
    NewTile,
    TileTransition,
    action_from_name,
    action_to_name,
    possible_next_states,
)


# --------------------------------------------------------------------------- #
# Independent reference: faithful port of the Java State2048 logic
# --------------------------------------------------------------------------- #

REWARDS = [1 << e for e in range(17)]  # REWARDS[0] = 1 (unused), REWARDS[e] = 2^e


def _java_rotate(board: list[list[int]]) -> list[list[int]]:
    """Exact port of ``State2048.rotateBoard`` (works on exponent grids)."""
    n = BOARD_SIZE
    b = [row[:] for row in board]
    for i in range(n // 2):
        for j in range(i, n - i - 1):
            tmp = b[i][j]
            b[i][j] = b[j][n - i - 1]
            b[j][n - i - 1] = b[n - i - 1][n - j - 1]
            b[n - i - 1][n - j - 1] = b[n - j - 1][i]
            b[n - j - 1][i] = tmp
    return b


def _java_move_up(board: list[list[int]]) -> tuple[list[list[int]], int]:
    """Exact port of ``State2048.moveUp`` (exponent grids)."""
    b = [row[:] for row in board]
    reward = 0
    for col in range(BOARD_SIZE):
        first_free_row = 0
        already_aggregated = False
        for row in range(BOARD_SIZE):
            if b[row][col] == 0:
                continue
            if (
                first_free_row > 0
                and not already_aggregated
                and b[first_free_row - 1][col] == b[row][col]
            ):
                b[first_free_row - 1][col] += 1
                b[row][col] = 0
                reward += REWARDS[b[first_free_row - 1][col]]
                already_aggregated = True
            else:
                temp = b[row][col]
                b[row][col] = 0
                b[first_free_row][col] = temp
                first_free_row += 1
                already_aggregated = False
    return b, reward


def java_afterstate(exp_grid: list[list[int]], action: str) -> tuple[list[list[int]], int]:
    """Reference afterstate in exponent space via State2048.makeMove."""
    b = [row[:] for row in exp_grid]
    if action == "up":
        return _java_move_up(b)
    if action == "down":
        b = _java_rotate(_java_rotate(b))
        b, reward = _java_move_up(b)
        b = _java_rotate(_java_rotate(b))
        return b, reward
    if action == "right":
        b = _java_rotate(b)
        b, reward = _java_move_up(b)
        b = _java_rotate(_java_rotate(_java_rotate(b)))
        return b, reward
    if action == "left":
        b = _java_rotate(_java_rotate(_java_rotate(b)))
        b, reward = _java_move_up(b)
        b = _java_rotate(b)
        return b, reward
    raise AssertionError(action)


def random_grid(rng: random.Random, *, max_exp: int = 12, full: bool = False) -> list[list[int]]:
    """Random 4x4 tile-value grid; ``full=True`` avoids empty cells."""
    grid = []
    for _ in range(BOARD_SIZE):
        row = []
        for _ in range(BOARD_SIZE):
            if not full and rng.random() < 0.35:
                row.append(0)
            else:
                # Small values are much more common, like real play.
                exp = rng.choice([1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, max_exp])
                row.append(1 << exp)
        grid.append(row)
    return grid


def as_tuple(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(row) for row in grid)


# --------------------------------------------------------------------------- #
# Action / coercion
# --------------------------------------------------------------------------- #


class ActionTests(unittest.TestCase):
    def test_enum_codes_match_reference(self) -> None:
        self.assertEqual(int(Action.UP), 0)
        self.assertEqual(int(Action.RIGHT), 1)
        self.assertEqual(int(Action.DOWN), 2)
        self.assertEqual(int(Action.LEFT), 3)
        self.assertEqual(len(Action), 4)

    def test_labels(self) -> None:
        self.assertEqual(ACTION_NAMES, ("up", "right", "down", "left"))
        for action in Action:
            self.assertEqual(action.label, action.name.lower())
            self.assertEqual(action_to_name(action), action.label)
            self.assertEqual(action_from_name(action.label.upper()), action)

    def test_coercion_accepts_int_str_and_enum(self) -> None:
        self.assertIs(Action.from_label(0), Action.UP)
        self.assertIs(Action.from_label("RIGHT"), Action.RIGHT)
        self.assertIs(Action.from_label(" down "), Action.DOWN)
        self.assertIs(Action.from_label(Action.LEFT), Action.LEFT)
        self.assertIs(Action.from_label(3), Action.LEFT)

    def test_coercion_rejects_invalid(self) -> None:
        for bad in (-1, 4, 99, "north", "", None, 1.5, True, False, [0]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Action.from_label(bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Board value object
# --------------------------------------------------------------------------- #


class BoardTests(unittest.TestCase):
    def test_empty_board(self) -> None:
        board = Board()
        self.assertEqual(board.grid, [[0] * 4 for _ in range(4)])
        self.assertEqual(board.max_tile(), 0)
        self.assertEqual(board.empty_count(), 16)
        self.assertEqual(len(board.empty_cells()), 16)
        self.assertEqual(board.empty_cells()[0], (0, 0))
        self.assertEqual(board.empty_cells()[-1], (3, 3))
        self.assertFalse(board.is_terminal())
        self.assertEqual(board.flatten(), (0,) * 16)

    def test_constructor_copies_input(self) -> None:
        grid = [[2, 0, 0, 0], [0, 4, 0, 0], [0, 0, 8, 0], [0, 0, 0, 16]]
        board = Board(grid)
        grid[0][0] = 1024
        self.assertEqual(board.grid[0][0], 2)
        self.assertEqual(board.max_tile(), 16)

    def test_constructor_accepts_tuples(self) -> None:
        board = Board(((2, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)))
        self.assertEqual(board.grid[0][0], 2)

    def test_constructor_rejects_bad_shape(self) -> None:
        for bad in (
            [[0] * 4 for _ in range(3)],
            [[0] * 3 for _ in range(4)],
            [[0] * 4 for _ in range(5)],
            "not a grid",
            [0] * 16,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Board(bad)  # type: ignore[arg-type]

    def test_constructor_rejects_bad_values(self) -> None:
        for bad_value in (1, 3, 6, 12, -2, 2.0, "2", True, None):
            grid = [[0] * 4 for _ in range(4)]
            grid[1][2] = bad_value
            with self.subTest(bad_value=bad_value):
                with self.assertRaises(ValueError):
                    Board(grid)  # type: ignore[arg-type]

    def test_exponents_round_trip(self) -> None:
        board = Board([[2, 0, 4, 8], [0, 16, 0, 32], [64, 0, 128, 0], [0, 256, 0, 2048]])
        self.assertEqual(
            board.to_exponents(),
            [[1, 0, 2, 3], [0, 4, 0, 5], [6, 0, 7, 0], [0, 8, 0, 11]],
        )
        self.assertEqual(Board.from_exponents(board.to_exponents()), board)
        high = Board.from_exponents([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]])
        self.assertEqual(high.grid[3][3], 1 << 15)
        self.assertEqual(high.to_exponents()[3][3], 15)

    def test_from_exponents_validation(self) -> None:
        for bad in (
            [[0] * 4 for _ in range(3)],
            [[-1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 1.5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[True, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Board.from_exponents(bad)  # type: ignore[arg-type]

    def test_from_flat(self) -> None:
        vals = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
        board = Board.from_flat(vals)
        self.assertEqual(board.grid[0], [2, 4, 8, 16])
        self.assertEqual(board.grid[3], [8192, 16384, 32768, 65536])
        with self.assertRaises(ValueError):
            Board.from_flat(vals[:-1])

    def test_copy_is_independent(self) -> None:
        board = Board([[2, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        clone = board.copy()
        self.assertEqual(clone, board)
        self.assertIsNot(clone, board)
        clone.grid[0][0] = 8
        self.assertEqual(board.grid[0][0], 2)

    def test_equality_and_hash(self) -> None:
        a = Board([[2, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        b = Board([[2, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        c = Board([[2, 8, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotEqual(a, a.grid)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b, c}), 2)

    def test_str_render(self) -> None:
        board = Board([[2, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        text = str(board)
        self.assertEqual(len(text.splitlines()), 4)
        self.assertIn("2", text)


# --------------------------------------------------------------------------- #
# Afterstate / merge rules
# --------------------------------------------------------------------------- #


def _row_board(row: list[int], row_index: int = 0) -> Board:
    grid = [[0] * 4 for _ in range(4)]
    grid[row_index] = list(row)
    return Board(grid)


def _col_board(col: list[int], col_index: int = 0) -> Board:
    grid = [[0] * 4 for _ in range(4)]
    for r, v in enumerate(col):
        grid[r][col_index] = v
    return Board(grid)


class AfterstateTests(unittest.TestCase):
    def assert_line(self, board: Board, action: Action, expected_row: list[int], reward: int) -> None:
        new_board, actual_reward = board.afterstate(action)
        self.assertEqual(new_board.grid[0], expected_row)
        self.assertEqual(actual_reward, reward)
        # All other rows stay empty.
        self.assertEqual(new_board.grid[1:], [[0] * 4 for _ in range(3)])

    def test_left_tricky_merges(self) -> None:
        cases = [
            ([2, 2, 4, 0], [4, 4, 0, 0], 4),
            ([2, 2, 2, 2], [4, 4, 0, 0], 8),
            ([4, 4, 8, 0], [8, 8, 0, 0], 8),
            ([2, 2, 4, 4], [4, 8, 0, 0], 12),
            ([4, 4, 4, 0], [8, 4, 0, 0], 8),
            ([2, 2, 2, 0], [4, 2, 0, 0], 4),
            ([0, 2, 0, 2], [4, 0, 0, 0], 4),
            ([2, 0, 0, 2], [4, 0, 0, 0], 4),
            ([2, 4, 2, 4], [2, 4, 2, 4], 0),
            ([4, 2, 2, 4], [4, 4, 4, 0], 4),  # merged tile never merges again
            ([2, 2, 4, 8], [4, 4, 8, 0], 4),
            ([8, 8, 8, 8], [16, 16, 0, 0], 32),
            ([2, 4, 4, 2], [2, 8, 2, 0], 8),
            ([0, 0, 0, 2], [2, 0, 0, 0], 0),
            ([2, 0, 0, 0], [2, 0, 0, 0], 0),
            ([0, 0, 0, 0], [0, 0, 0, 0], 0),
            ([2, 2, 2, 2], [4, 4, 0, 0], 8),
            ([2, 2, 4, 4], [4, 8, 0, 0], 12),
        ]
        for row, expected, reward in cases:
            with self.subTest(row=row):
                self.assert_line(_row_board(row), Action.LEFT, expected, reward)

    def test_right_tricky_merges(self) -> None:
        cases = [
            ([0, 2, 2, 4], [0, 0, 4, 4], 4),
            ([2, 2, 2, 2], [0, 0, 4, 4], 8),
            ([4, 4, 4, 0], [0, 0, 4, 8], 8),
            ([2, 0, 2, 2], [0, 0, 2, 4], 4),
            ([2, 2, 4, 0], [0, 0, 4, 4], 4),
            ([2, 2, 4, 4], [0, 0, 4, 8], 12),
            ([2, 4, 2, 4], [2, 4, 2, 4], 0),
            ([0, 0, 2, 2], [0, 0, 0, 4], 4),
        ]
        for row, expected, reward in cases:
            with self.subTest(row=row):
                self.assert_line(_row_board(row), Action.RIGHT, expected, reward)

    def test_up_merges(self) -> None:
        cases = [
            ([2, 2, 4, 0], [4, 4, 0, 0], 4),
            ([2, 2, 2, 2], [4, 4, 0, 0], 8),
            ([0, 2, 2, 2], [4, 2, 0, 0], 4),
            ([4, 2, 2, 4], [4, 4, 4, 0], 4),
        ]
        for col, expected, reward in cases:
            with self.subTest(col=col):
                new_board, actual_reward = _col_board(col).afterstate(Action.UP)
                actual_col = [new_board.grid[r][0] for r in range(4)]
                self.assertEqual(actual_col, expected)
                self.assertEqual(actual_reward, reward)

    def test_down_merges(self) -> None:
        cases = [
            ([2, 2, 4, 0], [0, 0, 4, 4], 4),
            ([2, 2, 2, 2], [0, 0, 4, 4], 8),
            ([2, 2, 4, 8], [0, 4, 4, 8], 4),
            ([4, 2, 2, 4], [0, 4, 4, 4], 4),
            ([2, 4, 2, 4], [2, 4, 2, 4], 0),
        ]
        for col, expected, reward in cases:
            with self.subTest(col=col):
                new_board, actual_reward = _col_board(col).afterstate(Action.DOWN)
                actual_col = [new_board.grid[r][0] for r in range(4)]
                self.assertEqual(actual_col, expected)
                self.assertEqual(actual_reward, reward)

    def test_afterstate_is_pure(self) -> None:
        board = Board([[2, 2, 4, 4], [4, 4, 8, 8], [2, 2, 2, 2], [4, 4, 4, 4]])
        before = [row[:] for row in board.grid]
        for action in Action:
            result, reward = board.afterstate(action)
            self.assertEqual(board.grid, before)
            self.assertIsNot(result, board)
            self.assertIsNot(result.grid, board.grid)
            self.assertGreaterEqual(reward, 0)
        # Mutating the afterstate must not affect the source board.
        result, _ = board.afterstate(Action.LEFT)
        result.grid[0][0] = 1024
        self.assertEqual(board.grid, before)

    def test_full_board_merge(self) -> None:
        board = Board(
            [
                [2, 2, 4, 4],
                [4, 4, 8, 8],
                [2, 2, 2, 2],
                [4, 4, 4, 4],
            ]
        )
        result, reward = board.afterstate(Action.LEFT)
        self.assertEqual(
            result.grid,
            [
                [4, 8, 0, 0],
                [8, 16, 0, 0],
                [4, 4, 0, 0],
                [8, 8, 0, 0],
            ],
        )
        # 12 + 24 + 8 + 16
        self.assertEqual(reward, 60)
        # RIGHT on the same board: mirrors each row.
        result_r, reward_r = board.afterstate(Action.RIGHT)
        self.assertEqual(
            result_r.grid,
            [
                [0, 0, 4, 8],
                [0, 0, 8, 16],
                [0, 0, 4, 4],
                [0, 0, 8, 8],
            ],
        )
        self.assertEqual(reward_r, 60)

    def test_noop_afterstate_returns_equal_copy(self) -> None:
        board = Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
        for action in Action:
            result, reward = board.afterstate(action)
            self.assertEqual(result, board)
            self.assertIsNot(result, board)
            self.assertEqual(reward, 0)

    def test_afterstate_accepts_str_and_int(self) -> None:
        board = _row_board([2, 2, 0, 0])
        expected, reward = board.afterstate(Action.LEFT)
        for value in ("left", "LEFT", 3, Action.LEFT):
            got, got_reward = board.afterstate(value)  # type: ignore[arg-type]
            self.assertEqual(got, expected)
            self.assertEqual(got_reward, reward)
        with self.assertRaises(ValueError):
            board.afterstate("north")  # type: ignore[arg-type]


class JavaReferenceTests(unittest.TestCase):
    """Cross-check the engine against the Java reference implementation."""

    def test_random_boards_match_java_afterstate(self) -> None:
        rng = random.Random(20240614)
        checked = 0
        for _ in range(400):
            grid = random_grid(rng)
            exp = Board(grid).to_exponents()
            board = Board(grid)
            for action in Action:
                with self.subTest(grid=grid, action=action.label):
                    ref_exp, ref_reward = java_afterstate(exp, action.label)
                    got_board, got_reward = board.afterstate(action)
                    self.assertEqual(got_board.to_exponents(), ref_exp)
                    self.assertEqual(got_reward, ref_reward)
                    checked += 1
        self.assertEqual(checked, 1600)

    def test_full_random_boards_match_java_afterstate(self) -> None:
        rng = random.Random(777)
        for _ in range(120):
            grid = random_grid(rng, full=True, max_exp=9)
            exp = Board(grid).to_exponents()
            board = Board(grid)
            for action in Action:
                ref_exp, ref_reward = java_afterstate(exp, action.label)
                got_board, got_reward = board.afterstate(action)
                self.assertEqual(got_board.to_exponents(), ref_exp)
                self.assertEqual(got_reward, ref_reward)

    def test_specific_line_matches_java(self) -> None:
        # Exponents: values [2,2,4,0] -> reward 4; Java reward is the merged value.
        exp = [[1, 1, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        for action in Action:
            ref_exp, ref_reward = java_afterstate(exp, action.label)
            got_board, got_reward = Board.from_exponents(exp).afterstate(action)
            self.assertEqual(got_board.to_exponents(), ref_exp)
            self.assertEqual(got_reward, ref_reward)


# --------------------------------------------------------------------------- #
# Legal actions and terminal detection
# --------------------------------------------------------------------------- #


TERMINAL_BOARD = [
    [2, 4, 2, 4],
    [4, 2, 4, 2],
    [2, 4, 2, 4],
    [4, 2, 4, 2],
]

FULL_WITH_ROW_MERGE = [
    [2, 2, 4, 8],
    [16, 32, 64, 128],
    [256, 512, 1024, 2],
    [4, 8, 16, 32],
]


class LegalActionsTests(unittest.TestCase):
    def test_terminal_board(self) -> None:
        board = Board(TERMINAL_BOARD)
        self.assertTrue(board.is_terminal())
        self.assertEqual(board.legal_actions(), [])

    def test_full_board_with_single_row_merge(self) -> None:
        board = Board(FULL_WITH_ROW_MERGE)
        self.assertFalse(board.is_terminal())
        self.assertEqual(board.legal_actions(), [Action.RIGHT, Action.LEFT])

    def test_full_board_with_single_column_merge(self) -> None:
        grid = [
            [2, 4, 2, 4],
            [2, 8, 4, 2],
            [4, 2, 8, 4],
            [2, 4, 2, 8],
        ]
        # No row has equal neighbours, but column 0 is [2,2,4,2]: up/down merge.
        board = Board(grid)
        self.assertEqual(board.legal_actions(), [Action.UP, Action.DOWN])

    def test_single_tile_can_slide_all_directions(self) -> None:
        board = _row_board([0, 0, 2, 0], row_index=2)
        self.assertEqual(board.legal_actions(), [Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT])
        board = _row_board([2, 0, 0, 0], row_index=2)
        self.assertEqual(board.legal_actions(), [Action.UP, Action.RIGHT, Action.DOWN])

    def test_packed_row_with_no_merge_cannot_move_horizontally(self) -> None:
        board = _row_board([2, 4, 8, 16], row_index=1)
        actions = board.legal_actions()
        self.assertNotIn(Action.LEFT, actions)
        self.assertNotIn(Action.RIGHT, actions)
        self.assertIn(Action.UP, actions)
        self.assertIn(Action.DOWN, actions)

    def test_legal_actions_match_bruteforce_on_random_boards(self) -> None:
        rng = random.Random(4242)
        saw_terminal = False
        for _ in range(800):
            grid = random_grid(rng)
            board = Board(grid)
            brute = [a for a in Action if board.afterstate(a)[0].grid != board.grid]
            self.assertEqual(board.legal_actions(), brute, msg=f"grid={grid}")
            if board.is_terminal():
                saw_terminal = True
                self.assertEqual(board.legal_actions(), [])
            else:
                self.assertTrue(board.legal_actions())
        # Terminal boards are rare at random; check the invariant on dense boards too.
        for _ in range(300):
            grid = random_grid(rng, full=True, max_exp=6)
            board = Board(grid)
            brute = [a for a in Action if board.afterstate(a)[0].grid != board.grid]
            self.assertEqual(board.legal_actions(), brute)
            self.assertEqual(board.is_terminal(), not brute)
            if board.is_terminal():
                saw_terminal = True
        self.assertTrue(saw_terminal)

    def test_is_terminal_matches_no_legal_actions(self) -> None:
        rng = random.Random(99)
        for _ in range(300):
            board = Board(random_grid(rng, full=True, max_exp=5))
            self.assertEqual(board.is_terminal(), not board.legal_actions())


# --------------------------------------------------------------------------- #
# Random-tile probability model
# --------------------------------------------------------------------------- #


class PossibleNextStatesTests(unittest.TestCase):
    def test_empty_afterstate(self) -> None:
        board = Board()
        states = possible_next_states(board)
        self.assertEqual(len(states), 32)
        self.assertAlmostEqual(sum(p for p, _ in states), 1.0, places=12)
        # Row-major empty cells, 2 then 4 for each location.
        self.assertEqual(states[0][1].grid[0][0], 2)
        self.assertEqual(states[1][1].grid[0][0], 4)
        self.assertEqual(states[2][1].grid[0][1], 2)
        self.assertEqual(states[3][1].grid[0][1], 4)
        self.assertEqual(states[-2][1].grid[3][3], 2)
        self.assertEqual(states[-1][1].grid[3][3], 4)
        for prob, state in states:
            self.assertEqual(state.empty_count(), 15)
            self.assertIn(prob, (0.9 / 16, 0.1 / 16))
            self.assertEqual(state.max_tile(), 4 if prob == 0.1 / 16 else 2)

    def test_probabilities_per_empty_cell(self) -> None:
        afterstate = Board([
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 1024, 0, 0],
            [0, 0, 0, 0],
        ])
        states = possible_next_states(afterstate)
        empties = afterstate.empty_cells()
        self.assertEqual(empties, [(2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)])
        self.assertEqual(len(states), 2 * len(empties))
        self.assertAlmostEqual(sum(p for p, _ in states), 1.0, places=12)
        for index, (r, c) in enumerate(empties):
            prob2, state2 = states[2 * index]
            prob4, state4 = states[2 * index + 1]
            self.assertAlmostEqual(prob2, 0.9 / len(empties), places=15)
            self.assertAlmostEqual(prob4, 0.1 / len(empties), places=15)
            self.assertEqual(state2.grid[r][c], 2)
            self.assertEqual(state4.grid[r][c], 4)
            # The afterstate is preserved everywhere else.
            for rr in range(4):
                for cc in range(4):
                    if (rr, cc) != (r, c):
                        self.assertEqual(state2.grid[rr][cc], afterstate.grid[rr][cc])
                        self.assertEqual(state4.grid[rr][cc], afterstate.grid[rr][cc])

    def test_full_afterstate_returns_empty(self) -> None:
        self.assertEqual(possible_next_states(Board(TERMINAL_BOARD)), [])
        self.assertEqual(possible_next_states(Board(FULL_WITH_ROW_MERGE)), [])

    def test_accepts_grid_and_methods(self) -> None:
        grid = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        board = Board(grid)
        from_func = possible_next_states(grid)
        from_board = possible_next_states(board)
        from_method = board.possible_next_states()
        game = Game2048.from_board(board, seed=1)
        from_game = game.possible_next_states(board)
        for states in (from_board, from_method, from_game):
            self.assertEqual([(round(p, 12), s) for p, s in states], [(round(p, 12), s) for p, s in from_func])
        self.assertEqual(len(from_func), 30)

    def test_does_not_mutate_input(self) -> None:
        grid = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        before = [row[:] for row in grid]
        possible_next_states(grid)
        self.assertEqual(grid, before)
        board = Board(grid)
        board.possible_next_states()
        self.assertEqual(board.grid, before)

    def test_spawned_state_is_a_fresh_board(self) -> None:
        afterstate = Board([[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        states = possible_next_states(afterstate)
        first = states[0][1]
        first.grid[0][0] = 1024
        self.assertEqual(afterstate.grid[0][0], 2)
        self.assertEqual(states[2][1].grid[0][0], 2)


# --------------------------------------------------------------------------- #
# Game2048 lifecycle and RNG
# --------------------------------------------------------------------------- #


class Game2048LifecycleTests(unittest.TestCase):
    def test_initial_state(self) -> None:
        game = Game2048(seed=12345)
        self.assertIsInstance(game.rng, random.Random)
        self.assertEqual(game.score, 0)
        self.assertEqual(game.moves, 0)
        self.assertFalse(game.won)
        self.assertFalse(game.over)
        tiles = [v for row in game.board.grid for v in row if v]
        self.assertEqual(len(tiles), NUM_INITIAL_TILES)
        self.assertTrue(all(v in (2, 4) for v in tiles))
        ids = [tid for row in game.tile_ids for tid in row if tid]
        self.assertEqual(len(ids), NUM_INITIAL_TILES)
        self.assertEqual(len(set(ids)), NUM_INITIAL_TILES)
        self.assertEqual(game.snapshot()["max_tile"], max(tiles))

    def test_seeded_games_are_identical(self) -> None:
        a = Game2048(seed=2024)
        b = Game2048(seed=2024)
        self.assertEqual(a.snapshot(), b.snapshot())
        for step in range(120):
            legal = a.legal_actions()
            if not legal:
                break
            action = legal[step % len(legal)]
            oa = a.move(action)
            ob = b.move(action)
            self.assertEqual(oa.to_dict(), ob.to_dict())
            self.assertEqual(a.snapshot(), b.snapshot())
            self.assertEqual(a.tile_ids, b.tile_ids)

    def test_different_seeds_differ(self) -> None:
        snapshots = {json.dumps(Game2048(seed=s).snapshot(), sort_keys=True) for s in range(20)}
        self.assertGreater(len(snapshots), 10)

    def test_reset_with_explicit_seed_reproduces(self) -> None:
        game = Game2048(seed=1)
        first = game.snapshot()
        game.move(game.legal_actions()[0])
        game.move(game.legal_actions()[0])
        game.reset(seed=1)
        self.assertEqual(game.snapshot(), first)
        self.assertEqual(game.score, 0)
        self.assertEqual(game.moves, 0)
        self.assertFalse(game.won)
        self.assertFalse(game.over)

    def test_reset_without_seed_continues_rng_stream(self) -> None:
        game = Game2048(seed=77)
        first = game.snapshot()
        game.reset()  # seed=None: continue the seeded RNG stream
        second = game.snapshot()
        self.assertNotEqual(first["board"], second["board"])
        # Re-seeding with 77 must reproduce the first game; reset() again the second.
        game.reset(seed=77)
        self.assertEqual(game.snapshot()["board"], first["board"])
        game.reset()
        self.assertEqual(game.snapshot()["board"], second["board"])
        self.assertEqual(game.score, 0)
        self.assertEqual(game.moves, 0)

    def test_unseeded_resets_differ(self) -> None:
        game = Game2048()
        boards = {json.dumps(game.snapshot()["board"])}
        for _ in range(8):
            game.reset()
            boards.add(json.dumps(game.snapshot()["board"]))
        self.assertGreater(len(boards), 4)

    def test_reset_returns_self(self) -> None:
        game = Game2048(seed=5)
        self.assertIs(game.reset(seed=6), game)

    def test_copy_is_independent(self) -> None:
        game = Game2048(seed=31)
        game.move(game.legal_actions()[0])
        clone = game.copy()
        self.assertEqual(clone.snapshot(), game.snapshot())
        self.assertEqual(clone.tile_ids, game.tile_ids)
        self.assertIsNot(clone.board, game.board)
        self.assertIsNot(clone.rng, game.rng)
        # Same actions on both produce identical results (RNG state was copied).
        for _ in range(20):
            legal = game.legal_actions()
            if not legal:
                break
            action = legal[0]
            o1 = game.move(action)
            o2 = clone.move(action)
            self.assertEqual(o1.to_dict(), o2.to_dict())
            self.assertEqual(o1.board, o2.board)
        # Mutating one does not affect the other.
        before = clone.snapshot()
        game.reset(seed=999)
        self.assertEqual(clone.snapshot(), before)

    def test_from_board(self) -> None:
        grid = [[2, 4, 8, 16], [32, 64, 128, 256], [512, 1024, 0, 0], [0, 0, 0, 2]]
        game = Game2048.from_board(grid, score=100, moves=7, seed=3)
        self.assertEqual(game.board, Board(grid))
        self.assertEqual(game.score, 100)
        self.assertEqual(game.moves, 7)
        self.assertFalse(game.over)
        self.assertFalse(game.won)
        self.assertEqual(game.snapshot()["max_tile"], 1024)
        self.assertEqual(len({tid for row in game.tile_ids for tid in row if tid}), 11)
        # Input grid is copied.
        grid[0][0] = 2048
        self.assertEqual(game.board.grid[0][0], 2)
        # A terminal board is detected on construction.
        over_game = Game2048.from_board(TERMINAL_BOARD, score=50, moves=10)
        self.assertTrue(over_game.over)
        self.assertEqual(over_game.legal_actions(), [])
        self.assertTrue(over_game.move(Action.LEFT).over)
        self.assertFalse(over_game.move(Action.LEFT).moved)
        # A won board sets won by default.
        won_game = Game2048.from_board([[2048, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=1)
        self.assertTrue(won_game.won)
        self.assertFalse(won_game.over)

    def test_from_board_accepts_board_instance(self) -> None:
        board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
        game = Game2048.from_board(board, seed=1)
        self.assertIsNot(game.board, board)
        game.board.grid[0][0] = 4
        self.assertEqual(board.grid[0][0], 2)

    def test_snapshot_is_json_serialisable(self) -> None:
        game = Game2048(seed=2024)
        for _ in range(15):
            legal = game.legal_actions()
            if not legal:
                break
            game.move(legal[0])
        snap = game.snapshot()
        encoded = json.dumps(snap)
        self.assertEqual(json.loads(encoded), snap)
        for key in (
            "board",
            "tile_ids",
            "score",
            "moves",
            "won",
            "over",
            "max_tile",
            "legal_actions",
            "next_tile_id",
            "seed",
        ):
            self.assertIn(key, snap)
        self.assertEqual(len(snap["board"]), 4)
        self.assertEqual(len(snap["tile_ids"]), 4)


class SpawnDistributionTests(unittest.TestCase):
    def test_initial_tile_value_distribution(self) -> None:
        rng = random.Random(1)
        fours = 0
        total = 0
        cell_counts: dict[tuple[int, int], int] = {}
        for _ in range(2500):
            game = Game2048(seed=rng.randrange(1 << 30))
            for r in range(4):
                for c in range(4):
                    v = game.board.grid[r][c]
                    if v:
                        total += 1
                        fours += v == 4
                        cell_counts[(r, c)] = cell_counts.get((r, c), 0) + 1
        self.assertEqual(total, 5000)
        rate = fours / total
        self.assertGreater(rate, 0.07, msg=f"4-rate too low: {rate}")
        self.assertLess(rate, 0.13, msg=f"4-rate too high: {rate}")
        self.assertAlmostEqual(rate, RANDOM_FOUR_PROB, delta=0.02)
        # Uniform placement: every cell should be hit roughly equally often.
        expected = total / 16
        for cell in [(r, c) for r in range(4) for c in range(4)]:
            self.assertGreater(cell_counts.get(cell, 0), expected * 0.65, msg=f"cell {cell}")
            self.assertLess(cell_counts.get(cell, 0), expected * 1.35, msg=f"cell {cell}")

    def test_spawned_tile_distribution_during_play(self) -> None:
        rng = random.Random(7)
        value_counts = {2: 0, 4: 0}
        position_counts: dict[tuple[int, int], int] = {}
        for _ in range(80):
            game = Game2048(seed=rng.randrange(1 << 30))
            for _ in range(150):
                legal = game.legal_actions()
                if not legal:
                    break
                action = legal[rng.randrange(len(legal))]
                outcome = game.move(action)
                if not outcome.moved or outcome.new_tile is None:
                    continue
                tile = outcome.new_tile
                value_counts[tile.value] = value_counts.get(tile.value, 0) + 1
                key = (tile.row, tile.col)
                position_counts[key] = position_counts.get(key, 0) + 1
        spawned = value_counts.get(2, 0) + value_counts.get(4, 0)
        self.assertGreater(spawned, 500)
        self.assertEqual(set(value_counts) - {2, 4}, set())
        rate = value_counts.get(4, 0) / spawned
        self.assertAlmostEqual(rate, RANDOM_FOUR_PROB, delta=0.025)
        # All 16 cells should see spawns across this many moves.
        self.assertEqual(len(position_counts), 16)


# --------------------------------------------------------------------------- #
# Move semantics, scoring, win/over, transitions
# --------------------------------------------------------------------------- #


class MoveBasicsTests(unittest.TestCase):
    def test_reward_and_score(self) -> None:
        game = Game2048.from_board(
            [[2, 2, 4, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            seed=1,
        )
        outcome = game.move(Action.LEFT)
        self.assertTrue(outcome.moved)
        self.assertEqual(outcome.reward, 12)  # 4 + 8
        self.assertEqual(outcome.score, 12)
        self.assertEqual(game.score, 12)
        self.assertEqual(outcome.moves, 1)
        self.assertEqual(game.moves, 1)
        self.assertEqual(outcome.max_tile, 8)
        # The new tile is spawned in one of the cells left empty by the afterstate.
        self.assertIsNotNone(outcome.new_tile)
        assert outcome.new_tile is not None
        self.assertIn(outcome.new_tile.value, (2, 4))
        afterstate, _ = Board([[2, 2, 4, 4], [0] * 4, [0] * 4, [0] * 4]).afterstate(Action.LEFT)
        self.assertEqual(afterstate.grid[0][:2], [4, 8])
        self.assertEqual(afterstate.grid[outcome.new_tile.row][outcome.new_tile.col], 0)
        stripped = [row[:] for row in outcome.board.grid]
        stripped[outcome.new_tile.row][outcome.new_tile.col] = 0
        self.assertEqual(stripped, afterstate.grid)

    def test_move_returns_new_board_and_leaves_old_board_untouched(self) -> None:
        game = Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=1)
        old_board = game.board
        old_grid = [row[:] for row in old_board.grid]
        outcome = game.move(Action.LEFT)
        self.assertIsNot(outcome.board, old_board)
        self.assertIs(game.board, outcome.board)
        self.assertEqual(old_board.grid, old_grid)
        self.assertNotEqual(outcome.board, old_board)

    def test_illegal_move_is_noop_without_consuming_rng(self) -> None:
        game = Game2048.from_board([[2, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4], seed=11)
        clone = game.copy()
        before = game.snapshot()
        rng_before = game.rng.getstate()
        outcome = game.move(Action.LEFT)  # row packed, no merge
        self.assertFalse(outcome.moved)
        self.assertEqual(outcome.reward, 0)
        self.assertEqual(outcome.transitions, ())
        self.assertEqual(outcome.merges, ())
        self.assertIsNone(outcome.new_tile)
        self.assertIs(outcome.board, game.board)
        self.assertEqual(game.snapshot(), before)
        self.assertEqual(game.rng.getstate(), rng_before)
        # The RNG stream is untouched: next legal move matches the clone.
        legal = game.legal_actions()
        self.assertEqual(game.move(legal[0]).to_dict(), clone.move(legal[0]).to_dict())
        self.assertEqual(game.snapshot(), clone.snapshot())

    def test_move_accepts_strings_and_ints(self) -> None:
        base = Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=5)
        expected = base.move(Action.LEFT).to_dict()
        for value in ("left", "LEFT", 3):
            game = Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=5)
            outcome = game.move(value)  # type: ignore[arg-type]
            self.assertEqual(outcome.to_dict(), expected)
        with self.assertRaises(ValueError):
            base.move("north")  # type: ignore[arg-type]

    def test_move_on_finished_game_is_noop(self) -> None:
        game = Game2048.from_board(TERMINAL_BOARD, score=42, moves=20, seed=1)
        rng_before = game.rng.getstate()
        for action in Action:
            outcome = game.move(action)
            self.assertFalse(outcome.moved)
            self.assertEqual(outcome.score, 42)
            self.assertEqual(outcome.reward, 0)
            self.assertTrue(outcome.over)
            self.assertIsNone(outcome.new_tile)
        self.assertEqual(game.rng.getstate(), rng_before)
        self.assertEqual(game.score, 42)
        self.assertEqual(game.moves, 20)
        self.assertEqual(game.snapshot()["board"], TERMINAL_BOARD)

    def test_only_one_new_tile_per_move(self) -> None:
        rng = random.Random(123)
        for _ in range(30):
            game = Game2048(seed=rng.randrange(1 << 30))
            for _ in range(80):
                legal = game.legal_actions()
                if not legal:
                    break
                action = legal[rng.randrange(len(legal))]
                old = game.board
                old_count = sum(1 for v in old.flatten() if v)
                outcome = game.move(action)
                if not outcome.moved:
                    continue
                self.assertIsNotNone(outcome.new_tile)
                new_count = sum(1 for v in outcome.board.flatten() if v)
                merges = len(outcome.merges)
                self.assertEqual(new_count, old_count - merges + 1)
                # Without the spawned tile the board equals the afterstate.
                expected_afterstate, reward = old.afterstate(action)
                self.assertEqual(outcome.reward, reward)
                self.assertIsNotNone(outcome.new_tile)
                assert outcome.new_tile is not None
                stripped = [row[:] for row in outcome.board.grid]
                stripped[outcome.new_tile.row][outcome.new_tile.col] = 0
                self.assertEqual(stripped, expected_afterstate.grid)


class WinAndGameOverTests(unittest.TestCase):
    def test_win_at_2048_then_continue(self) -> None:
        game = Game2048.from_board(
            [[1024, 1024, 0, 0], [0] * 4, [0] * 4, [0] * 4],
            score=20000,
            moves=900,
            seed=3,
        )
        self.assertFalse(game.won)
        outcome = game.move(Action.LEFT)
        self.assertTrue(outcome.moved)
        self.assertTrue(outcome.won)
        self.assertTrue(outcome.won_now)
        self.assertTrue(game.won)
        self.assertFalse(outcome.over)
        self.assertEqual(outcome.max_tile, 2048)
        self.assertEqual(outcome.reward, 2048)
        self.assertEqual(game.score, 20000 + 2048)
        self.assertIn(2048, outcome.board.flatten())
        # Game continues: next legal move works and won_now is not raised again.
        legal = game.legal_actions()
        self.assertTrue(legal)
        follow = game.move(legal[0])
        self.assertTrue(follow.moved)
        self.assertTrue(follow.won)
        self.assertFalse(follow.won_now)
        self.assertTrue(game.won)

    def test_win_flag_latches_when_2048_later_merged_away(self) -> None:
        # Only two 1024 tiles exist; after merging them the 2048 remains, but test
        # the latch by constructing a game already marked won with no 2048 on board.
        game = Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], won=True, seed=1)
        outcome = game.move(Action.LEFT)
        self.assertTrue(outcome.won)
        self.assertFalse(outcome.won_now)
        self.assertTrue(game.won)

    def test_game_over_after_full_board_merge(self) -> None:
        grid = [
            [2, 4, 4, 16],
            [8, 16, 32, 64],
            [4, 8, 16, 32],
            [2, 4, 8, 16],
        ]
        spawn_values = set()
        for seed in range(60):
            game = Game2048.from_board(grid, score=120, moves=40, seed=seed)
            self.assertFalse(game.over)
            self.assertIn(Action.LEFT, game.legal_actions())
            outcome = game.move(Action.LEFT)
            self.assertTrue(outcome.moved)
            self.assertEqual(outcome.reward, 8)
            self.assertTrue(outcome.over, msg=f"seed={seed} board={outcome.board.grid}")
            self.assertTrue(game.over)
            self.assertFalse(outcome.won)
            self.assertIsNotNone(outcome.new_tile)
            assert outcome.new_tile is not None
            self.assertEqual((outcome.new_tile.row, outcome.new_tile.col), (0, 3))
            spawn_values.add(outcome.new_tile.value)
            self.assertTrue(outcome.board.is_terminal())
            self.assertEqual(outcome.board.grid[0][:3], [2, 8, 16])
            self.assertEqual(outcome.score, 128)
            # Once over, every further move is a no-op.
            noop = game.move(Action.RIGHT)
            self.assertFalse(noop.moved)
            self.assertTrue(noop.over)
            self.assertTrue(game.over)
        # Both spawn values must still result in a terminal board.
        self.assertEqual(spawn_values, {2, 4})

    def test_over_is_false_while_moves_remain(self) -> None:
        game = Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=1)
        outcome = game.move(Action.LEFT)
        self.assertFalse(outcome.over)
        self.assertFalse(game.over)
        self.assertTrue(game.legal_actions())

    def test_expected_random_tile_never_lands_on_occupied_cell(self) -> None:
        rng = random.Random(55)
        for _ in range(20):
            game = Game2048(seed=rng.randrange(1 << 30))
            for _ in range(120):
                legal = game.legal_actions()
                if not legal:
                    break
                before = game.board
                action = legal[rng.randrange(len(legal))]
                afterstate, _ = before.afterstate(action)
                outcome = game.move(action)
                if not outcome.moved or outcome.new_tile is None:
                    continue
                tile = outcome.new_tile
                # The tile lands in a cell that is empty in the afterstate (it may
                # have been occupied before the slide moved that tile away).
                self.assertEqual(afterstate.grid[tile.row][tile.col], 0)
                self.assertEqual(outcome.board.grid[tile.row][tile.col], tile.value)
                self.assertEqual(game.tile_ids[tile.row][tile.col], tile.tile_id)


class TransitionTests(unittest.TestCase):
    def test_simple_left_transitions(self) -> None:
        game = Game2048.from_board(
            [[2, 0, 2, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            seed=1,
        )
        old_ids = [row[:] for row in game.tile_ids]
        old_board = game.board
        outcome = game.move(Action.LEFT)
        self.assertTrue(outcome.moved)
        self.assertEqual(outcome.reward, 4)
        # Before: tiles at (0,0)=2, (0,2)=2, (0,3)=4.  After slide: 4 at (0,0), 4 at (0,1).
        self.assertEqual(outcome.transitions[0].tile_id, old_ids[0][0])
        self.assertEqual((outcome.transitions[0].from_row, outcome.transitions[0].from_col), (0, 0))
        self.assertEqual((outcome.transitions[0].to_row, outcome.transitions[0].to_col), (0, 0))
        self.assertTrue(outcome.transitions[0].merged)
        self.assertFalse(outcome.transitions[0].moved)
        self.assertEqual(outcome.transitions[1].tile_id, old_ids[0][2])
        self.assertEqual((outcome.transitions[1].from_row, outcome.transitions[1].from_col), (0, 2))
        self.assertEqual((outcome.transitions[1].to_row, outcome.transitions[1].to_col), (0, 0))
        self.assertTrue(outcome.transitions[1].merged)
        self.assertTrue(outcome.transitions[1].moved)
        self.assertEqual(outcome.transitions[1].merge_id, outcome.transitions[0].merge_id)
        self.assertEqual(outcome.transitions[2].tile_id, old_ids[0][3])
        self.assertEqual((outcome.transitions[2].from_row, outcome.transitions[2].from_col), (0, 3))
        self.assertEqual((outcome.transitions[2].to_row, outcome.transitions[2].to_col), (0, 1))
        self.assertFalse(outcome.transitions[2].merged)
        self.assertTrue(outcome.transitions[2].moved)
        self.assertEqual(len(outcome.merges), 1)
        merge = outcome.merges[0]
        self.assertEqual(merge.value, 4)
        self.assertEqual((merge.row, merge.col), (0, 0))
        self.assertEqual(merge.source_ids, (old_ids[0][0], old_ids[0][2]))
        self.assertEqual(merge.tile_id, outcome.transitions[0].merge_id)
        # New merged tile id lives on the new board.
        self.assertEqual(outcome.board.grid[0][0], 4)
        self.assertEqual(game.tile_ids[0][0], merge.tile_id)
        self.assertEqual(game.tile_ids[0][1], old_ids[0][3])
        # Old board is untouched.
        self.assertEqual(old_board.grid[0], [2, 0, 2, 4])

    def test_transition_dict_wire_format(self) -> None:
        game = Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=4)
        outcome = game.move(Action.LEFT)
        data = outcome.to_dict()
        json.dumps(data)  # must be JSON-serialisable
        self.assertEqual(data["action"], "left")
        self.assertTrue(data["moved"])
        self.assertEqual(data["reward"], 4)
        self.assertEqual(data["score"], 4)
        self.assertEqual(data["moves"], 1)
        self.assertFalse(data["won"])
        self.assertFalse(data["won_now"])
        self.assertFalse(data["over"])
        self.assertEqual(data["max_tile"], 4)
        self.assertIsNotNone(data["new_tile"])
        self.assertEqual(len(data["transitions"]), 2)
        self.assertEqual(len(data["merges"]), 1)
        first = data["transitions"][0]
        self.assertEqual(set(first), {"tile_id", "value", "from", "to", "moved", "merged", "merge_id"})
        self.assertEqual(first["from"], [0, 0])
        self.assertEqual(first["to"], [0, 0])
        self.assertTrue(first["merged"])
        merge = data["merges"][0]
        self.assertEqual(set(merge), {"tile_id", "value", "row", "col", "source_ids"})
        self.assertEqual(merge["value"], 4)
        self.assertEqual(len(merge["source_ids"]), 2)
        new_tile = data["new_tile"]
        self.assertEqual(set(new_tile), {"tile_id", "value", "row", "col"})
        self.assertIn(new_tile["value"], (2, 4))
        # IDs in transitions/merges/new_tile are mutually consistent.
        merged_ids = {t["merge_id"] for t in data["transitions"] if t["merged"]}
        self.assertEqual(merged_ids, {merge["tile_id"]})
        all_ids = {t["tile_id"] for t in data["transitions"]} | {merge["tile_id"]} | {new_tile["tile_id"]}
        self.assertEqual(len(all_ids), 4)

    def test_noop_outcome_wire_format(self) -> None:
        game = Game2048.from_board([[2, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4], seed=1)
        data = game.move(Action.LEFT).to_dict()
        self.assertFalse(data["moved"])
        self.assertEqual(data["reward"], 0)
        self.assertEqual(data["transitions"], [])
        self.assertEqual(data["merges"], [])
        self.assertIsNone(data["new_tile"])
        self.assertEqual(data["action"], "left")

    def test_direction_transitions_map_correctly(self) -> None:
        grid = [[2, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0]]
        for action, expected_target, expected_reward in (
            (Action.UP, (0, 0), 4),
            (Action.DOWN, (2, 0), 4),  # bottom tile 4 stays at row 3; the 2+2 merge lands at row 2
        ):
            game = Game2048.from_board(grid, seed=1)
            outcome = game.move(action)
            self.assertEqual(outcome.reward, expected_reward)
            merged = [t for t in outcome.transitions if t.merged]
            self.assertEqual(len(merged), 2)
            for t in merged:
                self.assertEqual((t.to_row, t.to_col), expected_target)
            self.assertEqual(len(outcome.merges), 1)
            self.assertEqual((outcome.merges[0].row, outcome.merges[0].col), expected_target)
        # RIGHT: row [2,2,4,0] -> [0,0,4,4]; the 4 slides to (0,3), the 2+2 merge lands at (0,2).
        game = Game2048.from_board([[2, 2, 4, 0], [0] * 4, [0] * 4, [0] * 4], seed=1)
        outcome = game.move(Action.RIGHT)
        self.assertEqual(outcome.reward, 4)
        merged = [t for t in outcome.transitions if t.merged]
        self.assertEqual({(t.to_row, t.to_col) for t in merged}, {(0, 2)})
        self.assertEqual((outcome.merges[0].row, outcome.merges[0].col), (0, 2))
        self.assertEqual(outcome.board.grid[0][:3], [0, 0, 4])
        self.assertIn(outcome.board.grid[0][3], (2, 4))

    def test_playout_invariants(self) -> None:
        """Verify all transition/score/id invariants across many random games."""
        rng = random.Random(314159)
        total_moves = 0
        total_merges = 0
        games_with_win = 0
        for game_index in range(36):
            game = Game2048(seed=rng.randrange(1 << 30))
            for step in range(260):
                legal = game.legal_actions()
                actions = list(Action)
                # Occasionally try an illegal action and verify it is a pure no-op.
                illegal = [a for a in actions if a not in legal]
                if illegal:
                    before = game.snapshot()
                    rng_state = game.rng.getstate()
                    bad = game.move(illegal[rng.randrange(len(illegal))])
                    self.assertFalse(bad.moved)
                    self.assertEqual(game.snapshot(), before)
                    self.assertEqual(game.rng.getstate(), rng_state)
                if not legal:
                    self.assertTrue(game.over)
                    self.assertTrue(game.board.is_terminal())
                    break
                self.assertFalse(game.over)
                old_board = game.board
                old_ids = [row[:] for row in game.tile_ids]
                old_score = game.score
                old_moves = game.moves
                old_won = game.won
                old_nonzero = [(r, c) for r in range(4) for c in range(4) if old_board.grid[r][c]]
                action = legal[rng.randrange(len(legal))]
                outcome = game.move(action)
                total_moves += 1
                # --- basic flags and scores ---
                self.assertTrue(outcome.moved)
                self.assertEqual(outcome.action, action)
                self.assertEqual(outcome.moves, old_moves + 1)
                self.assertEqual(outcome.score, old_score + outcome.reward)
                self.assertEqual(game.score, outcome.score)
                self.assertEqual(game.moves, outcome.moves)
                self.assertEqual(outcome.reward, sum(m.value for m in outcome.merges))
                total_merges += len(outcome.merges)
                self.assertEqual(outcome.max_tile, outcome.board.max_tile())
                self.assertEqual(outcome.won, old_won or outcome.board.max_tile() >= WIN_TILE)
                self.assertEqual(outcome.won_now, outcome.won and not old_won)
                self.assertEqual(outcome.over, outcome.board.is_terminal())
                self.assertEqual(game.over, outcome.over)
                self.assertEqual(game.won, outcome.won)
                # --- old board untouched ---
                self.assertEqual(old_board.grid, old_board.copy().grid)
                self.assertIsNot(outcome.board, old_board)
                # --- transitions cover every old tile exactly once ---
                self.assertEqual(
                    sorted((t.from_row, t.from_col) for t in outcome.transitions),
                    sorted(old_nonzero),
                )
                self.assertEqual(
                    sorted(t.tile_id for t in outcome.transitions),
                    sorted(old_ids[r][c] for r, c in old_nonzero),
                )
                self.assertEqual(len(outcome.merges), sum(1 for t in outcome.transitions if t.merged) // 2)
                # --- reconstruct the afterstate from transitions ---
                reconstructed = [[0] * 4 for _ in range(4)]
                reconstructed_ids = [[0] * 4 for _ in range(4)]
                for t in outcome.transitions:
                    if t.merged:
                        self.assertIsNotNone(t.merge_id)
                        reconstructed[t.to_row][t.to_col] = t.value * 2
                        reconstructed_ids[t.to_row][t.to_col] = t.merge_id  # type: ignore[assignment]
                    else:
                        self.assertIsNone(t.merge_id)
                        reconstructed[t.to_row][t.to_col] = t.value
                        reconstructed_ids[t.to_row][t.to_col] = t.tile_id
                expected_afterstate, expected_reward = old_board.afterstate(action)
                self.assertEqual(reconstructed, expected_afterstate.grid)
                self.assertEqual(outcome.reward, expected_reward)
                # --- merges are consistent with transitions ---
                for merge in outcome.merges:
                    self.assertEqual(reconstructed[merge.row][merge.col], merge.value)
                    self.assertEqual(reconstructed_ids[merge.row][merge.col], merge.tile_id)
                    self.assertEqual(len(merge.source_ids), 2)
                    sources = [t for t in outcome.transitions if t.tile_id in merge.source_ids]
                    self.assertEqual(len(sources), 2)
                    for src in sources:
                        self.assertTrue(src.merged)
                        self.assertEqual(src.merge_id, merge.tile_id)
                        self.assertEqual((src.to_row, src.to_col), (merge.row, merge.col))
                        self.assertEqual(src.value * 2, merge.value)
                # --- new tile ---
                new_tile = outcome.new_tile
                self.assertIsNotNone(new_tile)
                assert new_tile is not None
                self.assertIn(new_tile.value, (2, 4))
                self.assertEqual(expected_afterstate.grid[new_tile.row][new_tile.col], 0)
                expected_final = [row[:] for row in expected_afterstate.grid]
                expected_final[new_tile.row][new_tile.col] = new_tile.value
                self.assertEqual(outcome.board.grid, expected_final)
                self.assertEqual(outcome.board.grid[new_tile.row][new_tile.col], new_tile.value)
                # --- tile ids on final board ---
                expected_final_ids = [row[:] for row in reconstructed_ids]
                expected_final_ids[new_tile.row][new_tile.col] = new_tile.tile_id
                self.assertEqual(game.tile_ids, expected_final_ids)
                final_ids = [tid for row in game.tile_ids for tid in row if tid]
                self.assertEqual(len(final_ids), len(set(final_ids)))
                # Merged-away source ids are retired; ids are never reused and every
                # live id is strictly below the allocator high-water mark.
                self.assertTrue(all(1 <= tid < game._next_tile_id for tid in final_ids))
                self.assertLess(game._next_tile_id, 10 ** 6)
                # --- board/tile-id value consistency ---
                for r in range(4):
                    for c in range(4):
                        v = game.board.grid[r][c]
                        tid = game.tile_ids[r][c]
                        self.assertEqual(bool(v), bool(tid))
                # --- legal actions consistency ---
                brute = [a for a in Action if game.board.afterstate(a)[0].grid != game.board.grid]
                self.assertEqual(game.legal_actions(), brute)
                self.assertEqual(game.over, not brute)
                if game.won:
                    games_with_win += 1
            if not game.legal_actions():
                self.assertTrue(game.over)
                self.assertTrue(game.move(Action.UP).over)
        self.assertGreater(total_moves, 2000)
        self.assertGreater(total_merges, 300)
        # Random play occasionally reaches 2048; either way the invariants held.
        self.assertGreaterEqual(games_with_win, 0)

    def test_consecutive_moves_keep_old_outcome_boards_immutable(self) -> None:
        game = Game2048(seed=42)
        boards = [game.board.copy()]
        outcomes = []
        for _ in range(30):
            legal = game.legal_actions()
            if not legal:
                break
            outcome = game.move(legal[0])
            outcomes.append(outcome)
            boards.append(game.board.copy())
        for index, outcome in enumerate(outcomes):
            self.assertEqual(outcome.board, boards[index + 1])
        # Each outcome board is a distinct object from every later board.
        self.assertEqual(len({id(o.board) for o in outcomes}), len(outcomes))
        self.assertIs(outcomes[-1].board, game.board)


class IntrospectionTests(unittest.TestCase):
    def test_game_queries_delegate_to_board(self) -> None:
        game = Game2048.from_board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4], seed=1)
        self.assertEqual(game.legal_actions(), game.board.legal_actions())
        self.assertEqual(game.empty_cells(), game.board.empty_cells())
        self.assertEqual(game.max_tile(), game.board.max_tile())
        self.assertFalse(game.is_terminal())
        afterstate, reward = game.afterstate(Action.LEFT)
        self.assertEqual(afterstate, game.board.afterstate(Action.LEFT)[0])
        self.assertEqual(reward, 4)

    def test_various_max_tiles(self) -> None:
        board = Board([[2, 4, 8, 16], [32, 64, 128, 256], [512, 1024, 2048, 4096], [0, 0, 0, 0]])
        self.assertEqual(board.max_tile(), 4096)
        self.assertEqual(board.to_exponents()[2][3], 12)
        self.assertEqual(Board.from_exponents(board.to_exponents()), board)

    def test_win_tile_constant(self) -> None:
        self.assertEqual(WIN_TILE, 2048)
        self.assertEqual(RANDOM_FOUR_PROB, 0.1)
        self.assertEqual(PROB_TWO + PROB_FOUR, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
