"""Tests for the GAME-backed 2048 environment wrapper (src/common/envs)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.envs import (
    CANONICAL_ACTION_NAMES,
    PROB_FOUR,
    PROB_TWO,
    Environment,
    Game2048Env,
    StepOutcome,
    exponents_from_board,
)

try:
    from GAME.game2048 import Action, Board, Game2048
    from GAME.game2048 import possible_next_states as game_possible_next_states

    GAME_AVAILABLE = True
    GAME_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only when GAME is missing/broken
    GAME_AVAILABLE = False
    GAME_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

GAME_SKIP_REASON = f"GAME.game2048 is unavailable ({GAME_IMPORT_ERROR}); run GAME tests once GAME/ is present"


def _exps(rows):
    """Validate a literal 4x4 exponent grid for a test."""
    assert len(rows) == 4 and all(len(row) == 4 for row in rows), rows
    return [list(row) for row in rows]


@unittest.skipUnless(GAME_AVAILABLE, GAME_SKIP_REASON)
class TestExponentsFromBoard(unittest.TestCase):
    """Board -> exponent grid helper."""

    def test_roundtrip_and_dtype(self):
        exps = _exps([[1, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0], [4, 0, 0, 5]])
        board = Board.from_exponents(exps)
        result = exponents_from_board(board)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, np.int8)
        self.assertEqual(result.shape, (4, 4))
        self.assertEqual(result.tolist(), exps)

    def test_tile_values_become_exponents(self):
        board = Board([[2, 4, 0, 0], [0, 8, 0, 0], [0, 0, 0, 0], [16, 0, 0, 32]])
        self.assertEqual(exponents_from_board(board).tolist(), [[1, 2, 0, 0], [0, 3, 0, 0], [0, 0, 0, 0], [4, 0, 0, 5]])

    def test_board_like_object_and_errors(self):
        class _Stub:
            def to_exponents(self):
                return [[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

        self.assertEqual(exponents_from_board(_Stub()).tolist()[0], [0, 1, 0, 0])
        with self.assertRaises(TypeError):
            exponents_from_board(object())

        class _BadStub:
            def to_exponents(self):
                return [[0, 0, 0, 0]]

        with self.assertRaises(ValueError):
            exponents_from_board(_BadStub())


@unittest.skipUnless(GAME_AVAILABLE, GAME_SKIP_REASON)
class TestGame2048Env(unittest.TestCase):
    """Environment semantics: reset, state, actions, afterstates, transitions."""

    @staticmethod
    def _env_from(exps, *, seed=None):
        """A live (steppable) env over a crafted board."""
        game = Game2048.from_board(Board.from_exponents(_exps(exps)), seed=seed)
        return Game2048Env(game=game)

    # -- construction/reset ------------------------------------------------ #
    def test_initial_env_and_reset_determinism(self):
        direct = Game2048(seed=42)
        env = Game2048Env(seed=42)
        self.assertEqual(env.state().tolist(), direct.board.to_exponents())
        self.assertEqual(env.state().dtype, np.int8)
        self.assertEqual(env.state().shape, (4, 4))
        self.assertEqual(env.board.grid, direct.board.grid)
        self.assertEqual(env.score, 0)
        self.assertEqual(env.moves, 0)
        self.assertFalse(env.is_terminal())
        self.assertFalse(env.is_view)
        self.assertIsNotNone(env.game)
        self.assertEqual(env.seed, 42)

        # reset(seed=42) reproduces the first game of seed 42.
        state = env.reset(seed=42)
        np.testing.assert_array_equal(state, env.state())
        self.assertEqual(state.tolist(), direct.board.to_exponents())
        env.step(env.legal_actions()[0])  # advance the RNG
        state_again = env.reset(seed=42)
        self.assertEqual(state_again.tolist(), direct.board.to_exponents())

        # reset() without a seed continues the RNG stream.
        env_a = Game2048Env(seed=42)
        env_b = Game2048Env(seed=42)
        first_state = env_a.reset(seed=42)
        state_a = env_a.reset()
        state_b = env_b.reset()
        self.assertEqual(state_a.tolist(), state_b.tolist())
        self.assertNotEqual(state_a.tolist(), first_state.tolist())
        self.assertEqual(env_a.seed, 42)

    def test_reset_after_seeded_game_is_reproducible(self):
        env = Game2048Env()
        self.assertIsNone(env.seed)
        initial = env.reset(seed=7)
        action = env.legal_actions()[0]
        outcome = env.step(action)
        again = env.reset(seed=7)
        np.testing.assert_array_equal(again, initial)
        outcome_again = env.step(action)
        self.assertEqual(outcome_again.board.grid, outcome.board.grid)
        self.assertEqual(outcome_again.reward, outcome.reward)
        self.assertEqual(env.seed, 7)

    # -- actions ----------------------------------------------------------- #
    def test_legal_actions_are_canonical_and_unique(self):
        single = self._env_from([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(single.legal_actions(), [Action.RIGHT, Action.DOWN])
        all_four = self._env_from([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1]])
        self.assertEqual(all_four.legal_actions(), [Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT])
        self.assertEqual(CANONICAL_ACTION_NAMES, ("UP", "RIGHT", "DOWN", "LEFT"))
        for env in (single, all_four):
            legal = env.legal_actions()
            self.assertEqual(legal, sorted(set(legal), key=int))
        # The action order agrees with the wrapped board.
        self.assertEqual(all_four.legal_actions(), all_four.game.board.legal_actions())

    def test_legal_actions_match_game_rules_across_seeded_games(self):
        env = Game2048Env()
        for seed in (1, 2, 3, 4, 5):
            env.reset(seed=seed)
            for _ in range(15):
                if env.is_terminal():
                    break
                expected = sorted(set(env.board.legal_actions()), key=int)
                self.assertEqual(env.legal_actions(), expected)
                for action in env.legal_actions():
                    self.assertTrue(action in (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT))
                    afterstate, reward = env.afterstate(action)
                    self.assertGreaterEqual(reward, 0)
                    self.assertNotEqual(afterstate.grid, env.board.grid)
                env.step(env.legal_actions()[0])

    # -- state & afterstate ------------------------------------------------ #
    def test_state_and_board_properties(self):
        exps = _exps([[1, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0], [4, 0, 0, 0]])
        env = self._env_from(exps)
        self.assertEqual(env.state().tolist(), exps)
        np.testing.assert_array_equal(env.board_exponents(), env.state())
        self.assertIsInstance(env.board, Board)
        self.assertEqual(env.board.grid, [[2, 4, 0, 0], [0, 0, 8, 0], [0, 0, 0, 0], [16, 0, 0, 0]])
        self.assertEqual(env.max_tile(), 16)
        self.assertFalse(env.is_terminal())
        self.assertEqual(env.score, 0)
        self.assertEqual(env.moves, 0)

    def test_afterstate_is_pure_and_rewarded(self):
        exps = _exps([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        env = self._env_from(exps)
        before = env.state().tolist()
        board_before = env.board

        after_left, reward_left = env.afterstate(Action.LEFT)
        self.assertEqual(reward_left, 4)  # two 2-tiles merge into a 4-tile
        self.assertIsInstance(after_left, Board)
        self.assertIsNot(after_left, board_before)
        self.assertEqual(after_left.to_exponents(), [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])

        after_right, reward_right = env.afterstate(Action.RIGHT)
        self.assertEqual(reward_right, 4)
        self.assertEqual(after_right.to_exponents(), [[0, 0, 0, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])

        after_up, reward_up = env.afterstate(Action.UP)
        # Both tiles are already in the top row, so UP is a no-op.
        self.assertEqual(reward_up, 0)
        self.assertEqual(after_up.to_exponents(), before)
        self.assertIsNot(after_up, board_before)

        # No move touched the live board.
        self.assertEqual(env.state().tolist(), before)
        self.assertEqual(env.board.grid, board_before.grid)
        self.assertEqual(env.score, 0)
        self.assertEqual(env.moves, 0)

        # A vertical pair merges under UP (and DOWN), with reward 4.
        vertical = self._env_from([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        after_up, reward_up = vertical.afterstate(Action.UP)
        self.assertEqual(reward_up, 4)
        self.assertEqual(after_up.to_exponents(), [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        after_down, reward_down = vertical.afterstate(Action.DOWN)
        self.assertEqual(reward_down, 4)
        self.assertEqual(after_down.to_exponents(), [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0]])

    def test_afterstate_matches_step_board_before_random_tile(self):
        env = Game2048Env()
        env.reset(seed=2024)
        rng = random.Random(9)
        for _ in range(12):
            if env.is_terminal():
                break
            action = rng.choice(env.legal_actions())
            before = env.state().tolist()
            afterstate, reward = env.afterstate(action)
            outcome = env.step(action)
            self.assertTrue(outcome.moved)
            self.assertEqual(outcome.reward, reward)
            after_exps = afterstate.to_exponents()
            next_exps = env.state().tolist()
            # The next state is the afterstate plus exactly one 2 or 4 tile.
            changed = []
            for row in range(4):
                for col in range(4):
                    if after_exps[row][col] != next_exps[row][col]:
                        changed.append((row, col, after_exps[row][col], next_exps[row][col]))
            self.assertEqual(len(changed), 1)
            row, col, old_value, new_value = changed[0]
            self.assertEqual(old_value, 0)
            self.assertIn(new_value, (1, 2))
            self.assertEqual(after_exps[row][col], 0)
            self.assertEqual(next_exps, outcome.board.to_exponents())
            self.assertNotEqual(next_exps, before)

    # -- transitions ------------------------------------------------------- #
    def test_possible_next_states_probabilities_and_order(self):
        env = self._env_from([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        afterstate, reward = env.afterstate(Action.LEFT)
        self.assertEqual(reward, 4)
        after_exps = afterstate.to_exponents()
        empties = [(r, c) for r in range(4) for c in range(4) if after_exps[r][c] == 0]
        self.assertEqual(len(empties), 15)
        next_states = env.possible_next_states(afterstate)
        self.assertEqual(len(next_states), 30)
        self.assertAlmostEqual(sum(prob for prob, _ in next_states), 1.0, places=12)
        expected = []
        for row, col in empties:
            for exponent, prob in ((1, 0.9 / 15), (2, 0.1 / 15)):
                grid = [r[:] for r in after_exps]
                grid[row][col] = exponent
                expected.append((prob, grid))
        for index, ((prob, board), (exp_prob, exp_grid)) in enumerate(zip(next_states, expected)):
            self.assertAlmostEqual(prob, exp_prob, places=15)
            self.assertIsInstance(board, Board)
            self.assertEqual(board.to_exponents(), exp_grid)
            self.assertEqual(board, Board.from_exponents(exp_grid))
            expected_prob = (PROB_TWO if index % 2 == 0 else PROB_FOUR) / 15
            self.assertAlmostEqual(prob, expected_prob, places=15)
        # Identical to the GAME helper (same order, same boards).
        reference = game_possible_next_states(afterstate)
        self.assertEqual(len(reference), len(next_states))
        for (p1, b1), (p2, b2) in zip(next_states, reference):
            self.assertAlmostEqual(p1, p2, places=15)
            self.assertEqual(b1, b2)

    def test_possible_next_states_edge_counts(self):
        env = self._env_from([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        afterstate, _ = env.afterstate(Action.RIGHT)  # 1 tile on board -> 15 empties
        states = env.possible_next_states(afterstate)
        self.assertEqual(len(states), 30)
        self.assertAlmostEqual(states[0][0], 0.9 / 15, places=15)
        self.assertAlmostEqual(states[1][0], 0.1 / 15, places=15)
        # Only one empty cell: 2 next states with probabilities 0.9 and 0.1.
        one_empty = Board.from_exponents([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 0]])
        states = env.possible_next_states(one_empty)
        self.assertEqual(len(states), 2)
        self.assertAlmostEqual(states[0][0], 0.9, places=15)
        self.assertAlmostEqual(states[1][0], 0.1, places=15)
        self.assertEqual(states[0][1].to_exponents()[3][3], 1)
        self.assertEqual(states[1][1].to_exponents()[3][3], 2)
        # A full board has no random-tile successors.
        full = Board.from_exponents([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 0]])
        full_with_tile = Board.from_exponents([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 4]])
        self.assertEqual(env.possible_next_states(full_with_tile), [])

    def test_step_outcome_fields_and_state_updates(self):
        env = self._env_from([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], seed=3)
        previous_board = env.board
        outcome = env.step(Action.LEFT)
        self.assertIsInstance(outcome, StepOutcome)
        self.assertTrue(outcome.moved)
        self.assertEqual(outcome.reward, 4)
        self.assertEqual(outcome.score, 4)
        self.assertEqual(outcome.moves, 1)
        self.assertFalse(outcome.win)
        self.assertFalse(outcome.won)
        self.assertFalse(outcome.over)
        self.assertEqual(outcome.action, Action.LEFT)
        self.assertEqual(outcome.max_tile, 4)
        self.assertIs(outcome.board, env.board)
        self.assertIsNot(outcome.board, previous_board)
        self.assertEqual(outcome.board.to_exponents()[0][0], 2)  # merged 4-tile
        self.assertEqual(env.score, 4)
        self.assertEqual(env.moves, 1)
        self.assertEqual(env.max_tile(), 4)
        self.assertEqual(env.state().tolist(), outcome.board.to_exponents())

    def test_illegal_move_is_a_noop_and_consumes_no_rng(self):
        env = self._env_from([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], seed=11)
        board_before = env.state().tolist()
        rng_before = env.game.rng.getstate()
        outcome = env.step(Action.UP)  # tile is already at the top; no slide/merge
        self.assertFalse(outcome.moved)
        self.assertEqual(outcome.reward, 0)
        self.assertEqual(outcome.score, 0)
        self.assertEqual(outcome.moves, 0)
        self.assertEqual(outcome.board.to_exponents(), board_before)
        self.assertEqual(env.state().tolist(), board_before)
        self.assertEqual(env.game.rng.getstate(), rng_before)
        self.assertEqual(env.score, 0)
        self.assertEqual(env.moves, 0)

    def test_win_flag_latches_and_game_continues(self):
        # Two 1024-tiles in a row: LEFT merges them into 2048 (reward 2048).
        env = self._env_from([[10, 10, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], seed=1)
        self.assertFalse(env.game.won)
        outcome = env.step(Action.LEFT)
        self.assertTrue(outcome.moved)
        self.assertEqual(outcome.reward, 2048)
        self.assertEqual(outcome.max_tile, 2048)
        self.assertTrue(outcome.win)
        self.assertTrue(outcome.won)
        self.assertTrue(env.game.won)
        self.assertFalse(outcome.over)
        self.assertFalse(env.is_terminal())
        self.assertEqual(env.max_tile(), 2048)
        # Play another legal move: the win flag stays latched.
        next_outcome = env.step(env.legal_actions()[0])
        self.assertTrue(next_outcome.moved)
        self.assertTrue(next_outcome.win)
        self.assertTrue(env.game.won)

    def test_terminal_detection_and_noop_on_over_game(self):
        terminal_board = _exps([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]])
        env = self._env_from(terminal_board)
        self.assertTrue(env.is_terminal())
        self.assertEqual(env.legal_actions(), [])
        self.assertEqual(env.max_tile(), 4)
        rng_before = env.game.rng.getstate()
        outcome = env.step(Action.UP)
        self.assertFalse(outcome.moved)
        self.assertEqual(outcome.reward, 0)
        self.assertTrue(outcome.over)
        self.assertFalse(outcome.win)
        self.assertEqual(env.state().tolist(), terminal_board)
        self.assertEqual(env.game.rng.getstate(), rng_before)
        # A full board with an adjacent equal pair is not terminal.
        mergeable = self._env_from([[1, 1, 2, 3], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]])
        self.assertFalse(mergeable.is_terminal())
        self.assertIn(Action.LEFT, mergeable.legal_actions())

    def test_win_on_initial_board_is_latched(self):
        env = self._env_from([[11, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], seed=2)
        self.assertTrue(env.game.won)
        outcome = env.step(Action.RIGHT)
        self.assertTrue(outcome.win)
        self.assertTrue(outcome.moved)

    def test_play_full_seeded_game(self):
        for seed in (1, 2):
            env = Game2048Env()
            env.reset(seed=seed)
            rng = random.Random(seed + 1000)
            score = 0
            moves = 0
            max_tile = 0
            while not env.is_terminal():
                legal = env.legal_actions()
                self.assertTrue(legal)
                outcome = env.step(rng.choice(legal))
                self.assertTrue(outcome.moved)
                score += outcome.reward
                moves += 1
                max_tile = max(max_tile, outcome.max_tile)
                self.assertEqual(outcome.score, score)
                self.assertEqual(outcome.moves, moves)
                self.assertEqual(env.score, score)
                self.assertEqual(env.moves, moves)
                self.assertEqual(outcome.over, env.is_terminal())
                self.assertEqual(env.state().tolist(), outcome.board.to_exponents())
                if moves > 5000:  # safety against a rules bug causing an endless game
                    self.fail("game did not terminate within 5000 moves")
            self.assertTrue(env.is_terminal())
            self.assertEqual(env.legal_actions(), [])
            self.assertEqual(env.score, score)
            self.assertEqual(env.moves, moves)
            self.assertEqual(env.max_tile(), max_tile)
            self.assertTrue(env.board.is_terminal())

    def test_large_exponents_are_preserved_in_state(self):
        env = self._env_from([[14, 15, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], seed=4)
        self.assertEqual(env.state()[0][:2].tolist(), [14, 15])
        self.assertEqual(env.max_tile(), 1 << 15)
        self.assertEqual(env.afterstate(Action.RIGHT)[0].max_tile(), 1 << 15)

    # -- read-only views --------------------------------------------------- #
    def test_view_mode_is_read_only_and_pure(self):
        exps = _exps([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        original = Board.from_exponents(exps)
        original_grid = [row[:] for row in original.grid]
        view = Game2048Env.from_board(original)
        self.assertTrue(view.is_view)
        self.assertIsNone(view.game)
        self.assertEqual(view.score, 0)
        self.assertEqual(view.moves, 0)
        self.assertEqual(view.state().tolist(), exps)
        self.assertEqual(view.legal_actions(), [Action.RIGHT, Action.DOWN, Action.LEFT])
        self.assertEqual(view.max_tile(), 2)
        self.assertFalse(view.is_terminal())
        afterstate, reward = view.afterstate(Action.LEFT)
        self.assertEqual(reward, 4)
        self.assertEqual(len(view.possible_next_states(afterstate)), 30)
        # The view owns a copy: neither the original board nor its grid changed.
        self.assertEqual(original.grid, original_grid)
        self.assertEqual(original.to_exponents(), exps)
        with self.assertRaises(RuntimeError):
            view.reset()
        with self.assertRaises(RuntimeError):
            view.step(Action.LEFT)
        self.assertEqual(original.grid, original_grid)
        # A terminal board view reports terminal.
        terminal = _exps([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]])
        terminal_view = Game2048Env.from_board(Board.from_exponents(terminal))
        self.assertTrue(terminal_view.is_terminal())
        self.assertEqual(terminal_view.legal_actions(), [])
        self.assertEqual(terminal_view.max_tile(), 4)
        with self.assertRaises(TypeError):
            Game2048Env.from_board(object())

    def test_protocol_conformance(self):
        env = Game2048Env(seed=1)
        self.assertIsInstance(env, Environment)
        view = Game2048Env.from_board(env.board)
        self.assertIsInstance(view, Environment)
        self.assertIsInstance(env.game, Game2048)

    def test_wrapping_existing_game(self):
        game = Game2048(seed=8)
        env = Game2048Env(game=game)
        self.assertIs(env.game, game)
        self.assertFalse(env.is_view)
        self.assertEqual(env.state().tolist(), game.board.to_exponents())
        outcome = env.step(env.legal_actions()[0])
        self.assertIs(env.game, game)
        self.assertEqual(game.board.grid, outcome.board.grid)
        self.assertEqual(env.score, game.score)
        self.assertEqual(env.moves, game.moves)
        self.assertEqual(env.is_terminal(), game.over)


if __name__ == "__main__":
    unittest.main()
