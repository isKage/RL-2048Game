"""Numerical correctness tests for the Coupled Dual-TD two-stage update.

The pure-Python reference in ``tests.post_decision.reference_step`` is the
semantic anchor: it derives tuple addresses straight from ``cfg.tuple_cells``
and rebuilds 2048 moves from ``_move_row_left`` instead of the kernel LUTs.

Covered here:

* ``q_cand(a) = r + U(f(s,a))`` with a strict-``>`` greedy scan over 0..3;
* ``V(s) += alpha_v * (q_max - V(s))``;
* ``U(s') += alpha_u * (y_U - U(s'))`` where the non-terminal target is
  ``V(s'')`` read from the UPDATED V table (shared tuple addresses make the
  pre/post-update difference observable);
* the terminal boundary ``y_U = 0`` for Coupled Dual-TD and TD-afterstate;
* a constructed afterstate with exactly one empty cell where spawning either
  a 2-tile or a 4-tile is terminal;
* full-game kernel parity: ``train_coupled_dual_batch`` == reference bitwise
  for weights, scores, max tiles, moves and the final SplitMix64 state.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.post_decision import config, kernels, tables
from src.common.game_rules import apply_move_nb, is_terminal_nb, max_exponent
from tests.post_decision import reference_step as ref


def _grid_board(grid: list[list[int]]) -> int:
    return ref.grid_to_board(grid)


def _empty_cells(board: int) -> list[int]:
    """Flat row-major indices of the empty cells of a board."""
    return [i for i, value in enumerate(v for row in ref.board_to_grid(board) for v in row) if value == 0]


class ReferenceHelperParityTests(unittest.TestCase):
    """The pure-Python reference agrees with the shared kernel primitives."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rule_tables = tables.get_tables()
        cls.cfg = config.get_config("td_coupled_dual")
        rng = np.random.default_rng(20240614)
        boards: list[int] = [0, 0x11]
        # a full terminal board, a dense board, and random exponent fillings
        boards.append(_grid_board([[3, 4, 2, 5], [1, 3, 1, 3], [6, 2, 4, 1], [1, 5, 1, 6]]))
        boards.append(_grid_board([[3, 4, 0, 4], [0, 0, 3, 0], [1, 0, 0, 0], [2, 1, 3, 0]]))
        for _ in range(250):
            board = 0
            for cell in range(16):
                board |= int(rng.integers(0, 16)) << (4 * cell)  # includes 15 -> clamping
            boards.append(board)
        for _ in range(100):
            board = 0
            for cell in range(16):
                board |= int(rng.integers(0, 7)) << (4 * cell)
            boards.append(board)
        cls.boards = boards

        # Moves need exponents <= 14: merging two exp-15 tiles would need 16,
        # which does not fit in the 4-bit board encoding (and is unreachable
        # in the real game: tiles above exp 14 are clamped by the addressing).
        rng_moves = np.random.default_rng(20240615)
        move_boards: list[int] = [0, 0x11, boards[2], boards[3]]
        for _ in range(200):
            board = 0
            for cell in range(16):
                board |= int(rng_moves.integers(0, 15)) << (4 * cell)
            move_boards.append(board)
        cls.move_boards = move_boards

    def test_apply_move_py_matches_apply_move_nb(self) -> None:
        rt = self.rule_tables
        for board in self.move_boards:
            for action in range(4):
                expected_board, expected_reward = apply_move_nb(
                    np.uint64(board), action, rt["row_left"], rt["row_right"]
                )
                actual_board, actual_reward = ref.apply_move_py(board, action)
                self.assertEqual(actual_board, int(expected_board), msg=f"board={board:#x} action={action}")
                self.assertEqual(actual_reward, int(expected_reward), msg=f"board={board:#x} action={action}")

    def test_is_terminal_py_matches_is_terminal_nb(self) -> None:
        rt = self.rule_tables
        flags = [ref.is_terminal_py(board) for board in self.boards]
        kernel_flags = [
            bool(is_terminal_nb(np.uint64(board), rt["empty_count"], rt["row_adjacent_equal"]))
            for board in self.boards
        ]
        self.assertEqual(flags, kernel_flags)
        self.assertFalse(flags[0])  # empty board
        self.assertFalse(flags[1])  # two 2-tiles with a merge available
        self.assertTrue(flags[2])  # full terminal board

    def test_max_exponent_py_matches_kernel(self) -> None:
        for board in self.boards:
            self.assertEqual(ref.max_exponent_py(board), int(max_exponent(np.uint64(board))))

    def test_tuple_addresses_and_eval_match_kernel(self) -> None:
        rng = np.random.default_rng(99)
        weights = rng.normal(0.0, 0.05, self.cfg.total_weights)
        for board in self.boards:
            addresses = ref.tuple_addresses(board, self.cfg)
            kernel_addresses = np.empty(self.cfg.num_tuples, dtype=np.int64)
            kernels._fill_addrs(
                np.uint64(board),
                self.rule_tables["row_index"],
                self.rule_tables["square_index"],
                kernel_addresses,
            )
            self.assertEqual(addresses, kernel_addresses.tolist(), msg=f"board={board:#x}")
            self.assertEqual(
                ref.eval_table(weights, board, self.cfg),
                float(kernels._eval_addrs(weights, kernel_addresses)),
            )


class GreedyDecisionTests(unittest.TestCase):
    """Strict-``>`` greedy scan in action order 0..3 (lowest index wins ties)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("td_coupled_dual")
        cls.W = cls.cfg.tuple_weights
        cls.board = 0x11  # row 0 = [1, 1, 0, 0] (two 2-tiles)

    def test_zero_u_uses_reward_and_lowest_action_index_on_ties(self) -> None:
        u = np.zeros(self.cfg.total_weights, dtype=np.float64)
        candidates = ref.legal_candidates(u, self.board, self.cfg)
        # UP (0) is illegal; RIGHT (1) and LEFT (3) both merge for reward 4;
        # DOWN (2) just slides the pair down for reward 0.
        self.assertEqual([c.action for c in candidates], [1, 2, 3])
        self.assertEqual([c.q_value for c in candidates], [4.0, 0.0, 4.0])
        chosen = ref.greedy_choice(candidates)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.action, 1)  # strict >: LEFT (3) does not replace the tie
        self.assertEqual(chosen.after_board, 8192)  # row 0 = [0, 0, 0, 2]
        self.assertEqual(chosen.reward, 4)

        step = ref.coupled_dual_step(
            np.zeros(self.cfg.total_weights), u, self.board, 8193,
            alpha_v=0.1, alpha_u=0.5, cfg=self.cfg,
        )
        self.assertEqual(step.action, 1)
        self.assertEqual(step.q_max, 4.0)
        self.assertEqual(step.delta_v, 0.1 * 4.0)
        self.assertEqual(step.v_s_before, 0.0)

    def test_nonzero_u_breaks_the_tie_towards_left(self) -> None:
        u = np.zeros(self.cfg.total_weights, dtype=np.float64)
        u[0 * self.W + 6750] = 1.0  # row tuple of [2, 0, 0, 0] = LEFT afterstate
        candidates = ref.legal_candidates(u, self.board, self.cfg)
        self.assertEqual([c.action for c in candidates], [1, 2, 3])
        self.assertEqual([c.q_value for c in candidates], [4.0, 0.0, 5.0])
        chosen = ref.greedy_choice(candidates)
        self.assertEqual(chosen.action, 3)
        self.assertEqual(chosen.after_board, 2)  # row 0 = [2, 0, 0, 0]
        self.assertEqual(chosen.q_value, 5.0)

    def test_terminal_board_has_no_legal_candidates(self) -> None:
        terminal = _grid_board([[3, 4, 2, 5], [1, 3, 1, 3], [6, 2, 4, 1], [1, 5, 1, 6]])
        self.assertTrue(ref.is_terminal_py(terminal))
        self.assertEqual(ref.legal_candidates(np.zeros(self.cfg.total_weights), terminal, self.cfg), [])
        self.assertIsNone(ref.greedy_choice([]))
        with self.assertRaises(ValueError):
            ref.coupled_dual_step(
                np.zeros(self.cfg.total_weights), np.zeros(self.cfg.total_weights),
                terminal, terminal, alpha_v=0.1, alpha_u=0.5, cfg=self.cfg,
            )


class CoupledDualStepNumericsTests(unittest.TestCase):
    """Exact arithmetic of one coupled-dual step, including update ordering.

    Board (row-major exponents, 0..15 row-major):
        [3, 4, 0, 4]
        [0, 0, 3, 0]       -- UP -> reward 16, afterstate [3,4,4,4],[1,1,0,0],...
        [1, 0, 0, 0]
        [2, 1, 3, 0]

    The afterstate hashes to the same (tuple 7, address 13500) entry as the
    state itself, so V(s'') is 2.0 before the V update and 2.0 + delta_v after.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("td_coupled_dual")
        cls.W = cls.cfg.tuple_weights
        cls.board = _grid_board([
            [3, 4, 0, 4],
            [0, 0, 3, 0],
            [1, 0, 0, 0],
            [2, 1, 3, 0],
        ])
        cls.after = _grid_board([
            [3, 4, 4, 4],
            [1, 1, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        cls.next_board = _grid_board([
            [3, 4, 4, 4],
            [1, 1, 1, 0],
            [2, 0, 0, 0],
            [0, 0, 0, 0],
        ])
        cls.v0 = np.zeros(cls.cfg.total_weights, dtype=np.float64)
        cls.u0 = np.zeros(cls.cfg.total_weights, dtype=np.float64)
        cls.v0[7 * cls.W + 13500] = 2.0  # shared by s and s''
        cls.v0[0 * cls.W + 11029] = 5.0  # only on s
        cls.u0[0 * cls.W + 11089] = 100.0  # only on the chosen afterstate

    def _step(self):
        return ref.coupled_dual_step(
            self.v0, self.u0, self.board, self.next_board,
            alpha_v=0.1, alpha_u=0.5, cfg=self.cfg,
        )

    def test_fixture_shares_exactly_one_tuple_entry_with_next_state(self) -> None:
        addrs_s = ref.tuple_addresses(self.board, self.cfg)
        addrs_next = ref.tuple_addresses(self.next_board, self.cfg)
        self.assertEqual(addrs_s[0], 11029)
        self.assertEqual(addrs_s[7], 13500)
        shared = [(i, addrs_s[i]) for i in range(self.cfg.num_tuples) if addrs_s[i] == addrs_next[i]]
        self.assertEqual(shared, [(7, 13500)])
        self.assertEqual(addrs_next[0], 11089)

    def test_greedy_decision_and_q_values(self) -> None:
        step = self._step()
        self.assertEqual(step.action, 0)  # UP wins thanks to U[0, 11089] = 100
        self.assertEqual(step.reward, 16)
        self.assertEqual(step.after_board, self.after)
        self.assertEqual(step.q_values, {0: 116.0, 1: 32.0, 2: 16.0, 3: 32.0})
        self.assertEqual(step.q_max, 116.0)
        self.assertEqual(step.v_s_before, 7.0)  # 2.0 (shared) + 5.0 (s only)
        self.assertFalse(step.terminal)

    def test_u_target_reads_v_after_the_v_update(self) -> None:
        step = self._step()
        # V(s) update A
        self.assertEqual(step.delta_v, 0.1 * (116.0 - 7.0))
        self.assertAlmostEqual(step.delta_v, 10.9, places=12)
        self.assertEqual(step.v_s_after, 7.0 + step.delta_v)
        # V(s'') before the update was 2.0; after update A it is 2.0 + delta_v
        self.assertEqual(step.v_next_before, 2.0)
        self.assertEqual(step.v_next_after, 2.0 + step.delta_v)
        self.assertAlmostEqual(step.v_next_after, 12.9, places=12)
        self.assertNotEqual(step.v_next_after, step.v_next_before)
        # update B uses the post-update target: (12.9 - 100) * 0.5 = -43.55
        self.assertEqual(step.u_chosen, 100.0)
        self.assertEqual(step.y_u, step.v_next_after)
        self.assertEqual(step.delta_u, 0.5 * (step.v_next_after - 100.0))
        self.assertAlmostEqual(step.delta_u, -43.55, places=12)
        self.assertEqual(step.u_weights[0 * self.W + 11089], 100.0 + step.delta_u)
        self.assertAlmostEqual(step.u_weights[0 * self.W + 11089], 56.45, places=12)
        # Using the pre-update V(s'')=2.0 would have given delta_u=-49.0 (result 51.0).
        wrong_delta_u = 0.5 * (step.v_next_before - 100.0)
        self.assertEqual(wrong_delta_u, -49.0)
        self.assertNotEqual(step.delta_u, wrong_delta_u)
        self.assertNotEqual(step.u_weights[0 * self.W + 11089], 100.0 + wrong_delta_u)

    def test_v_update_touches_exactly_the_17_state_tuple_entries(self) -> None:
        step = self._step()
        addrs_s = ref.tuple_addresses(self.board, self.cfg)
        expected_v = sorted(i * self.W + a for i, a in enumerate(addrs_s))
        changed_v = sorted(np.flatnonzero(step.v_weights != self.v0).tolist())
        self.assertEqual(changed_v, expected_v)
        self.assertEqual(len(changed_v), 17)
        for flat_index in expected_v:
            self.assertEqual(step.v_weights[flat_index], self.v0[flat_index] + step.delta_v)
        self.assertEqual(step.v_weights[7 * self.W + 13500], 2.0 + step.delta_v)
        self.assertEqual(step.v_weights[0 * self.W + 11029], 5.0 + step.delta_v)
        self.assertEqual(step.v_weights[1 * self.W + 45], step.delta_v)
        self.assertEqual(step.v_weights[0], 0.0)  # untouched

    def test_u_update_touches_exactly_the_afterstate_tuple_entries(self) -> None:
        step = self._step()
        addrs_after = ref.tuple_addresses(self.after, self.cfg)
        # duplicate tuple addresses inside one afterstate are added once per tuple
        expected_u = sorted({i * self.W + a for i, a in enumerate(addrs_after)})
        changed_u = sorted(np.flatnonzero(step.u_weights != self.u0).tolist())
        self.assertEqual(changed_u, expected_u)
        for flat_index in expected_u:
            occurrences = sum(1 for i, a in enumerate(addrs_after) if i * self.W + a == flat_index)
            self.assertEqual(
                step.u_weights[flat_index],
                self.u0[flat_index] + occurrences * step.delta_u,
            )

    def test_reference_does_not_mutate_its_inputs(self) -> None:
        v_before = self.v0.copy()
        u_before = self.u0.copy()
        self._step()
        self.assertTrue(np.array_equal(self.v0, v_before))
        self.assertTrue(np.array_equal(self.u0, u_before))


class TerminalBoundaryTests(unittest.TestCase):
    """The terminal boundary: y_U is exactly 0, but V(s) is still updated.

    Board (row-major exponents):
        [2, 1, 4, 3]
        [4, 0, 6, 5]
        [6, 2, 6, 4]
        [1, 5, 2, 6]

    LEFT (action 3) leaves [2,1,4,3] / [4,6,5,0] / [6,2,6,4] / [1,5,2,6]: exactly
    one empty cell, and spawning a 2-tile (exp 1) OR a 4-tile (exp 2) there is
    terminal.  U[1, 14925] = 300 makes LEFT the greedy action.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("td_coupled_dual")
        cls.W = cls.cfg.tuple_weights
        cls.board = _grid_board([
            [2, 1, 4, 3],
            [4, 0, 6, 5],
            [6, 2, 6, 4],
            [1, 5, 2, 6],
        ])
        cls.after = _grid_board([
            [2, 1, 4, 3],
            [4, 6, 5, 0],
            [6, 2, 6, 4],
            [1, 5, 2, 6],
        ])
        cls.next_tile2 = _grid_board([
            [2, 1, 4, 3],
            [4, 6, 5, 1],
            [6, 2, 6, 4],
            [1, 5, 2, 6],
        ])
        cls.next_tile4 = _grid_board([
            [2, 1, 4, 3],
            [4, 6, 5, 2],
            [6, 2, 6, 4],
            [1, 5, 2, 6],
        ])
        cls.v0 = np.zeros(cls.cfg.total_weights, dtype=np.float64)
        cls.u0 = np.zeros(cls.cfg.total_weights, dtype=np.float64)
        cls.v0[0 * cls.W + 7038] = 4.0  # state tuple of the pre-terminal board
        cls.u0[1 * cls.W + 14925] = 300.0  # afterstate tuple: makes LEFT greedy

    def test_constructed_boundary_has_exactly_one_empty_cell(self) -> None:
        empties = _empty_cells(self.after)
        self.assertEqual(len(empties), 1)
        self.assertFalse(ref.is_terminal_py(self.after))
        self.assertTrue(ref.is_terminal_py(self.next_tile2))
        self.assertTrue(ref.is_terminal_py(self.next_tile4))
        rt = tables.get_tables()
        self.assertFalse(
            bool(is_terminal_nb(np.uint64(self.after), rt["empty_count"], rt["row_adjacent_equal"]))
        )
        self.assertTrue(
            bool(is_terminal_nb(np.uint64(self.next_tile2), rt["empty_count"], rt["row_adjacent_equal"]))
        )
        self.assertTrue(
            bool(is_terminal_nb(np.uint64(self.next_tile4), rt["empty_count"], rt["row_adjacent_equal"]))
        )
        self.assertEqual(
            self.next_tile2,
            self.after | (1 << (4 * empties[0])),
        )
        self.assertEqual(
            self.next_tile4,
            self.after | (2 << (4 * empties[0])),
        )
        after_state, reward = ref.apply_move_py(self.board, 3)
        self.assertEqual(after_state, self.after)
        self.assertEqual(reward, 0)

    def test_greedy_action_leads_to_the_terminal_boundary(self) -> None:
        step = ref.coupled_dual_step(
            self.v0, self.u0, self.board, self.next_tile2,
            alpha_v=0.1, alpha_u=0.5, cfg=self.cfg,
        )
        self.assertEqual(step.action, 3)  # LEFT
        self.assertEqual(step.after_board, self.after)
        self.assertEqual(step.q_values, {0: 128.0, 1: 0.0, 2: 128.0, 3: 300.0})
        self.assertEqual(step.q_max, 300.0)
        self.assertAlmostEqual(step.delta_v, 0.1 * (300.0 - 4.0), places=12)
        self.assertAlmostEqual(step.v_s_after, 4.0 + 29.6, places=12)

    def test_terminal_step_sets_u_target_to_exactly_zero(self) -> None:
        step = ref.coupled_dual_step(
            self.v0, self.u0, self.board, self.next_tile2,
            alpha_v=0.1, alpha_u=0.5, cfg=self.cfg,
        )
        self.assertTrue(step.terminal)
        self.assertIsNone(step.v_next_before)
        self.assertIsNone(step.v_next_after)
        self.assertEqual(step.y_u, 0.0)
        self.assertEqual(step.u_chosen, 300.0)
        self.assertEqual(step.delta_u, 0.5 * (0.0 - 300.0))
        self.assertEqual(step.delta_u, -150.0)
        self.assertEqual(step.u_weights[1 * self.W + 14925], 150.0)
        # the V update for the pre-terminal state still happened
        self.assertEqual(step.v_weights[0 * self.W + 7038], 4.0 + 29.6)
        self.assertAlmostEqual(step.v_s_after, 33.6, places=12)

    def test_both_possible_spawn_tiles_give_the_same_terminal_update(self) -> None:
        step2 = ref.coupled_dual_step(
            self.v0, self.u0, self.board, self.next_tile2,
            alpha_v=0.1, alpha_u=0.5, cfg=self.cfg,
        )
        step4 = ref.coupled_dual_step(
            self.v0, self.u0, self.board, self.next_tile4,
            alpha_v=0.1, alpha_u=0.5, cfg=self.cfg,
        )
        self.assertTrue(step2.terminal and step4.terminal)
        self.assertEqual(step2.y_u, step4.y_u)
        self.assertEqual(step2.delta_u, step4.delta_u)
        self.assertTrue(np.array_equal(step2.v_weights, step4.v_weights))
        self.assertTrue(np.array_equal(step2.u_weights, step4.u_weights))

    def test_afterstate_td_terminal_target_is_zero(self) -> None:
        step = ref.afterstate_terminal_step(
            self.u0, self.board, self.next_tile2, alpha=0.5, cfg=self.cfg,
        )
        self.assertTrue(step.terminal)
        self.assertEqual(step.action, 3)
        self.assertEqual(step.after_board, self.after)
        self.assertEqual(step.u_after_before, 300.0)
        self.assertEqual(step.y, 0.0)
        self.assertEqual(step.delta, 0.5 * (0.0 - 300.0))
        self.assertEqual(step.delta, -150.0)
        self.assertEqual(step.u_weights[1 * self.W + 14925], 150.0)
        # only the afterstate tuple entries move; an untouched entry stays zero
        self.assertEqual(step.u_weights[0], 0.0)
        self.assertEqual(step.u_weights[1 * self.W + 14925], 150.0)


class KernelFullGameParityTests(unittest.TestCase):
    """train_coupled_dual_batch == pure-Python reference, bit for bit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("td_coupled_dual")
        cls.kwargs = tables.table_kwargs()
        cls.alpha_v = cls.cfg.effective_alpha_v
        cls.alpha_u = cls.cfg.effective_alpha_u

    def _assert_parity(self, v0: np.ndarray, u0: np.ndarray, rng_seed: int, n_games: int):
        cfg = self.cfg
        v_kernel = np.array(v0, dtype=np.float64, copy=True)
        u_kernel = np.array(u0, dtype=np.float64, copy=True)
        rng = np.array([rng_seed], dtype=np.uint64)
        scores = np.empty(n_games, dtype=np.int64)
        max_tiles = np.empty(n_games, dtype=np.int64)
        moves = np.empty(n_games, dtype=np.int64)
        kernels.train_coupled_dual_batch(
            v_kernel, u_kernel, self.alpha_v, self.alpha_u, rng, n_games,
            scores, max_tiles, moves, **self.kwargs,
        )
        reference = ref.train_coupled_dual_games(
            v0, u0, rng_seed, n_games,
            alpha_v=self.alpha_v, alpha_u=self.alpha_u, cfg=cfg,
        )
        self.assertTrue(np.array_equal(v_kernel, reference.v_weights), "V weights differ")
        self.assertTrue(np.array_equal(u_kernel, reference.u_weights), "U weights differ")
        self.assertTrue(np.array_equal(scores, reference.scores))
        self.assertTrue(np.array_equal(max_tiles, reference.max_tiles))
        self.assertTrue(np.array_equal(moves, reference.moves))
        self.assertEqual(int(rng[0]), reference.rng_state)
        self.assertFalse(np.array_equal(v_kernel, v0))
        self.assertFalse(np.array_equal(u_kernel, u0))
        # self-consistency of the per-game arrays: every game has >=1 move,
        # a non-negative score and a tile exponent >= 2.
        self.assertTrue((moves >= 1).all())
        self.assertTrue((scores >= 0).all())
        self.assertTrue((max_tiles >= 2).all())
        for game in range(n_games):
            self.assertEqual(max_tiles[game], ref.max_exponent_py(reference.terminal_next_boards[game]))
        return reference

    def test_zero_weights_one_game_matches_reference(self) -> None:
        cfg = self.cfg
        reference = self._assert_parity(
            np.zeros(cfg.total_weights), np.zeros(cfg.total_weights),
            int(cfg.train_seed), 1,
        )
        self.assertEqual(reference.terminal_updates, 1)
        self.assertGreater(int(reference.moves[0]), 0)

    def test_small_random_weights_two_games_match_reference(self) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(43)
        v0 = rng.normal(0.0, 0.1, cfg.total_weights)
        u0 = rng.normal(0.0, 0.1, cfg.total_weights)
        reference = self._assert_parity(v0, u0, 987654321, 2)
        self.assertEqual(reference.terminal_updates, 2)

    def test_unit_scale_random_weights_two_games_match_reference(self) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(44)
        v0 = rng.normal(0.0, 1.0, cfg.total_weights)
        u0 = rng.normal(0.0, 1.0, cfg.total_weights)
        reference = self._assert_parity(v0, u0, 13579, 2)
        self.assertEqual(reference.terminal_updates, 2)

    def test_every_game_ends_through_the_terminal_branch(self) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(45)
        v0 = rng.normal(0.0, 0.1, cfg.total_weights)
        u0 = rng.normal(0.0, 0.1, cfg.total_weights)
        reference = self._assert_parity(v0, u0, 24680, 3)
        self.assertEqual(reference.terminal_updates, 3)
        self.assertEqual(len(reference.terminal_next_boards), 3)
        for next_board, after_board in zip(
            reference.terminal_next_boards, reference.terminal_after_boards
        ):
            self.assertTrue(ref.is_terminal_py(next_board))
            empties = _empty_cells(after_board)
            self.assertEqual(len(empties), 1, "terminal branch needs a one-empty afterstate")
            cell = empties[0]
            tile = (ref.board_to_grid(next_board)[cell // 4][cell % 4])
            self.assertIn(tile, (1, 2))
            self.assertEqual(next_board, after_board | (tile << (4 * cell)))
            self.assertTrue(ref.is_terminal_py(next_board))


if __name__ == "__main__":
    unittest.main()
