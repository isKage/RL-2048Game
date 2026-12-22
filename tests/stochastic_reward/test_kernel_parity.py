"""Numba kernel vs pure-Python reference: per-game numerical parity.

The reference (tests/stochastic_reward/reference_step.py) recomputes moves from
the pure-Python row helper, derives tuple addresses straight from cfg.tuple_cells
and enumerates the 24 potential edges literally.  Both sides share only the
SplitMix64 spawner (same RNG stream).

Covered:
* helper parity: apply_move, terminal, max exponent, tuple addresses, table eval;
* full-game training parity for all three methods (zero and random weights):
  final weights, scores, max tiles, moves and final RNG state are bitwise equal;
* evaluation parity of ``eval_stochastic_batch`` and the high-level
  ``evaluate_weights`` for beta = 0 and beta = 1.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.common.game_rules import apply_move_nb, is_terminal_nb, max_exponent
from src.stochastic_reward import config, kernels, tables
from src.stochastic_reward.trainer import evaluate_weights
from tests.stochastic_reward import reference_step as ref


def _grid_board(grid: list[list[int]]) -> int:
    return ref.grid_to_board(grid)


class ReferenceHelperParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("pbrs_td_afterstate")
        cls.rule_tables = tables.get_tables(cls.cfg)
        rng = np.random.default_rng(20240614)
        boards: list[int] = [0, 0x11, 0x1111]
        boards.append(_grid_board([[3, 4, 2, 5], [1, 3, 1, 3], [6, 2, 4, 1], [1, 5, 1, 6]]))
        boards.append(_grid_board([[3, 4, 0, 4], [0, 0, 3, 0], [1, 0, 0, 0], [2, 1, 3, 0]]))
        for _ in range(100):
            board = 0
            for cell in range(16):
                board |= int(rng.integers(0, 7)) << (4 * cell)
            boards.append(board)
        cls.boards = boards

    def test_apply_move_py_matches_kernel(self) -> None:
        rt = self.rule_tables
        for board in self.boards:
            for action in range(4):
                expected_board, expected_reward = apply_move_nb(
                    np.uint64(board), action, rt["row_left"], rt["row_right"]
                )
                actual_board, actual_reward = ref.apply_move_py(board, action)
                self.assertEqual(actual_board, int(expected_board))
                self.assertEqual(actual_reward, int(expected_reward))

    def test_terminal_and_max_exponent_match_kernel(self) -> None:
        rt = self.rule_tables
        for board in self.boards:
            self.assertEqual(
                ref.is_terminal_py(board),
                bool(is_terminal_nb(np.uint64(board), rt["empty_count"], rt["row_adjacent_equal"])),
            )
            self.assertEqual(ref.max_exponent_py(board), int(max_exponent(np.uint64(board))))

    def test_tuple_addresses_and_table_eval_match_kernel(self) -> None:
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
            self.assertEqual(addresses, kernel_addresses.tolist())
            self.assertEqual(ref.eval_table(weights, board, self.cfg),
                             float(kernels._eval_addrs(weights, kernel_addresses)))


class TrainingKernelParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg1 = config.get_config("pbrs_td_afterstate")
        cls.cfg2 = config.get_config("pbrs_coupled_dual")
        cls.cfg3 = config.get_config("asym_coupled_dual")
        rng = np.random.default_rng(43)
        cls.w_rand = rng.normal(0.0, 0.1, cls.cfg1.total_weights)
        cls.v_rand = rng.normal(0.0, 0.1, cls.cfg1.total_weights)
        cls.u_rand = rng.normal(0.0, 0.1, cls.cfg1.total_weights)

    def _train_deg(self, method: str, weights_seed: str) -> dict:
        cfg = {"pbrs_td_afterstate": self.cfg1, "pbrs_coupled_dual": self.cfg2,
               "asym_coupled_dual": self.cfg3}[method]
        rng_seed = 987654321 if weights_seed == "rand" else int(cfg.train_seed)
        n = 2
        scores = np.empty(n, dtype=np.int64)
        max_tiles = np.empty(n, dtype=np.int64)
        moves = np.empty(n, dtype=np.int64)
        rng = np.array([rng_seed], dtype=np.uint64)
        if method == "pbrs_td_afterstate":
            u0 = self.w_rand.copy() if weights_seed == "rand" else np.zeros(cfg.total_weights)
            u = u0.copy()
            kernels.train_pbrs_td_afterstate_batch(
                u, cfg.alpha, cfg.beta, cfg.gamma, rng, n, scores, max_tiles, moves,
                **tables.table_kwargs(cfg),
            )
            reference = ref.train_pbrs_td_afterstate_games(u0, rng_seed, n, cfg=cfg)
            return {"kernel_weights": [u], "ref_weights": [reference["u_weights"]],
                    "scores": scores, "max_tiles": max_tiles, "moves": moves,
                    "rng": int(rng[0]), "reference": reference}
        if method == "pbrs_coupled_dual":
            v0 = self.v_rand.copy() if weights_seed == "rand" else np.zeros(cfg.total_weights)
            u0 = self.u_rand.copy() if weights_seed == "rand" else np.zeros(cfg.total_weights)
            v, u = v0.copy(), u0.copy()
            kernels.train_pbrs_coupled_dual_batch(
                v, u, cfg.effective_alpha_v, cfg.effective_alpha_u, cfg.beta, cfg.gamma,
                rng, n, scores, max_tiles, moves, **tables.table_kwargs(cfg),
            )
            reference = ref.train_pbrs_coupled_dual_games(v0, u0, rng_seed, n, cfg=cfg)
            return {"kernel_weights": [v, u], "ref_weights": [reference["v_weights"], reference["u_weights"]],
                    "scores": scores, "max_tiles": max_tiles, "moves": moves,
                    "rng": int(rng[0]), "reference": reference}
        v0 = self.v_rand.copy() if weights_seed == "rand" else np.zeros(cfg.total_weights)
        u0 = self.u_rand.copy() if weights_seed == "rand" else np.zeros(cfg.total_weights)
        v, u = v0.copy(), u0.copy()
        kernels.train_asym_coupled_dual_batch(
            v, u, cfg.effective_alpha_v, cfg.effective_alpha_u, cfg.gamma,
            cfg.lambda_pos, cfg.lambda_neg, rng, n, scores, max_tiles, moves,
            **tables.table_kwargs(cfg),
        )
        reference = ref.train_asym_coupled_dual_games(v0, u0, rng_seed, n, cfg=cfg)
        return {"kernel_weights": [v, u], "ref_weights": [reference["v_weights"], reference["u_weights"]],
                "scores": scores, "max_tiles": max_tiles, "moves": moves,
                "rng": int(rng[0]), "reference": reference}

    def _assert_parity(self, method: str, weights_seed: str) -> None:
        out = self._train_deg(method, weights_seed)
        for i, (kw, rw) in enumerate(zip(out["kernel_weights"], out["ref_weights"])):
            self.assertTrue(np.array_equal(kw, rw),
                            f"{method}/{weights_seed}: weight array {i} differs")
        self.assertTrue(np.array_equal(out["scores"], out["reference"]["scores"]))
        self.assertTrue(np.array_equal(out["max_tiles"], out["reference"]["max_tiles"]))
        self.assertTrue(np.array_equal(out["moves"], out["reference"]["moves"]))
        self.assertEqual(out["rng"], out["reference"]["rng_state"])
        self.assertEqual(out["reference"]["terminal_updates"], 2)
        self.assertTrue((out["moves"] >= 1).all())
        self.assertTrue((out["scores"] >= 0).all())
        # Non-trivial trained weights.
        self.assertFalse(np.array_equal(out["kernel_weights"][0], np.zeros(860625)))

    def test_pbrs_td_afterstate_zero_weights_parity(self) -> None:
        self._assert_parity("pbrs_td_afterstate", "zero")

    def test_pbrs_td_afterstate_random_weights_parity(self) -> None:
        self._assert_parity("pbrs_td_afterstate", "rand")

    def test_pbrs_coupled_dual_zero_weights_parity(self) -> None:
        self._assert_parity("pbrs_coupled_dual", "zero")

    def test_pbrs_coupled_dual_random_weights_parity(self) -> None:
        self._assert_parity("pbrs_coupled_dual", "rand")

    def test_asym_coupled_dual_zero_weights_parity(self) -> None:
        self._assert_parity("asym_coupled_dual", "zero")

    def test_asym_coupled_dual_random_weights_parity(self) -> None:
        self._assert_parity("asym_coupled_dual", "rand")

    def test_terminal_afterstates_are_covered_by_games(self) -> None:
        # The full-game rollouts above end in the terminal branch: each game
        # records exactly one terminal update.
        for method in config.METHODS:
            out = self._train_deg(method, "zero")
            self.assertEqual(out["reference"]["terminal_updates"], 2)


class EvaluationKernelParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(77)
        cls.weights = rng.normal(0.0, 0.2, config.get_config("pbrs_td_afterstate").total_weights)

    def _compare_eval(self, method: str, n_games: int = 2):
        cfg = config.get_config(method)
        scores = np.empty(n_games, dtype=np.int64)
        max_tiles = np.empty(n_games, dtype=np.int64)
        moves = np.empty(n_games, dtype=np.int64)
        rng = np.array([int(cfg.eval_seed)], dtype=np.uint64)
        kernels.eval_stochastic_batch(
            self.weights, cfg.eval_beta, rng, n_games, scores, max_tiles, moves,
            **tables.table_kwargs(cfg),
        )
        reference = ref.eval_pbrs_games(
            self.weights, int(cfg.eval_seed), n_games, cfg=cfg, beta=cfg.eval_beta
        )
        self.assertTrue(np.array_equal(scores, reference["scores"]))
        self.assertTrue(np.array_equal(max_tiles, reference["max_tiles"]))
        self.assertTrue(np.array_equal(moves, reference["moves"]))
        self.assertEqual(int(rng[0]), reference["rng_state"])
        return scores, max_tiles, moves

    def test_eval_pbrs_td_afterstate_parity(self) -> None:
        self._compare_eval("pbrs_td_afterstate")

    def test_eval_pbrs_coupled_dual_parity(self) -> None:
        self._compare_eval("pbrs_coupled_dual")

    def test_eval_asym_parity(self) -> None:
        self._compare_eval("asym_coupled_dual")

    def test_eval_beta_one_differs_from_beta_zero(self) -> None:
        cfg = config.get_config("pbrs_td_afterstate")
        s_zero, m_zero, v_zero = self._compare_eval_both_beta(cfg, 0.0)
        s_one, m_one, v_one = self._compare_eval_both_beta(cfg, 1.0)
        self.assertFalse(np.array_equal(s_zero, s_one) and np.array_equal(v_zero, v_one))

    def _compare_eval_both_beta(self, cfg, beta: float):
        from src.stochastic_reward import kernels as k

        n = 2
        scores = np.empty(n, dtype=np.int64)
        max_tiles = np.empty(n, dtype=np.int64)
        moves = np.empty(n, dtype=np.int64)
        rng = np.array([int(cfg.eval_seed)], dtype=np.uint64)
        k.eval_stochastic_batch(
            self.weights, beta, rng, n, scores, max_tiles, moves,
            **tables.table_kwargs(cfg),
        )
        return scores, max_tiles, moves

    def test_evaluate_weights_matches_reference_metrics(self) -> None:
        for method in config.METHODS:
            cfg = config.get_config(method)
            n = 2
            metrics = evaluate_weights(method, self.weights, n, cfg.eval_seed, cfg)
            reference = ref.eval_pbrs_games(
                self.weights, int(cfg.eval_seed), n, cfg=cfg, beta=cfg.eval_beta
            )
            self.assertAlmostEqual(metrics["mean_score"], float(reference["scores"].mean()), places=10)
            self.assertAlmostEqual(metrics["mean_moves"], float(reference["moves"].mean()), places=10)
            self.assertEqual(metrics["max_tile"], 1 << int(reference["max_tiles"].max()))
            self.assertEqual(metrics["wins"], int((reference["max_tiles"] >= cfg.win_exponent).sum()))
            self.assertEqual(metrics["num_games"], n)


if __name__ == "__main__":
    unittest.main()
