"""Kernel parity with the reproduce TD-afterstate baseline.

The post_decision branch re-implements the TD-afterstate kernel and must use
exactly the same alpha semantics as ``src.reproduce``: alpha is applied
directly to every addressed tuple weight (no division by the 17 tuples).
Running both kernels from the same weights and seed must give bitwise-equal
weights, scores, max tiles, moves and final RNG state.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.post_decision import config, kernels, tables
from src.reproduce.training import kernels as reproduce_kernels
from src.reproduce.training import tables as reproduce_tables


SHARED_KERNEL_KEYS = (
    "row_left",
    "row_right",
    "empty_count",
    "row_index",
    "square_index",
    "row_adjacent_equal",
    "tuple_cells",
    "tuple_powers",
)


class AfterstateKernelParityTests(unittest.TestCase):
    """post_decision.train_afterstate_batch == reproduce.train_afterstate_batch."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("td_afterstate")
        cls.alpha = cls.cfg.alpha
        cls.pd_kwargs = tables.table_kwargs()
        rep_tables = reproduce_tables.get_tables()
        cls.rep_kwargs = {key: rep_tables[key] for key in SHARED_KERNEL_KEYS}

    def _run_pair(self, weights0: np.ndarray, rng_seed: int, n_games: int):
        """Run the same afterstate training with both kernels and compare."""
        pd_weights = np.array(weights0, dtype=np.float64, copy=True)
        rep_weights = np.array(weights0, dtype=np.float64, copy=True)
        pd_rng = np.array([rng_seed], dtype=np.uint64)
        rep_rng = np.array([rng_seed], dtype=np.uint64)
        pd_scores = np.empty(n_games, dtype=np.int64)
        pd_max = np.empty(n_games, dtype=np.int64)
        pd_moves = np.empty(n_games, dtype=np.int64)
        rep_scores = np.empty(n_games, dtype=np.int64)
        rep_max = np.empty(n_games, dtype=np.int64)
        rep_moves = np.empty(n_games, dtype=np.int64)
        kernels.train_afterstate_batch(
            pd_weights, self.alpha, pd_rng, n_games,
            pd_scores, pd_max, pd_moves, **self.pd_kwargs,
        )
        reproduce_kernels.train_afterstate_batch(
            rep_weights, self.alpha, rep_rng, n_games,
            rep_scores, rep_max, rep_moves, **self.rep_kwargs,
        )
        self.assertTrue(np.array_equal(pd_weights, rep_weights), "weights differ from reproduce")
        self.assertTrue(np.array_equal(pd_scores, rep_scores), "scores differ from reproduce")
        self.assertTrue(np.array_equal(pd_max, rep_max), "max tiles differ from reproduce")
        self.assertTrue(np.array_equal(pd_moves, rep_moves), "moves differ from reproduce")
        self.assertEqual(int(pd_rng[0]), int(rep_rng[0]), "final rng state differs")
        return pd_weights, pd_scores

    def test_zero_weight_run_matches_reproduce_bitwise(self) -> None:
        cfg = self.cfg
        weights, _scores = self._run_pair(
            np.zeros(cfg.total_weights, dtype=np.float64), int(cfg.train_seed), 1,
        )
        self.assertFalse(np.array_equal(weights, np.zeros(cfg.total_weights)))

    def test_random_weight_run_matches_reproduce_bitwise(self) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(101)
        weights0 = rng.normal(0.0, 0.2, cfg.total_weights)
        weights, scores = self._run_pair(weights0, 20240614, 2)
        self.assertFalse(np.array_equal(weights, weights0))
        self.assertEqual(scores.shape, (2,))
        self.assertTrue((scores > 0).all())

    def test_unit_scale_random_weight_run_matches_reproduce_bitwise(self) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(102)
        weights0 = rng.normal(0.0, 1.0, cfg.total_weights)
        weights, _scores = self._run_pair(weights0, 13579, 1)
        self.assertFalse(np.array_equal(weights, weights0))

    def test_eval_afterstate_batch_matches_reproduce(self) -> None:
        cfg = self.cfg
        rng = np.random.default_rng(103)
        weights = rng.normal(0.0, 0.2, cfg.total_weights)
        n_games = 3
        seed = cfg.eval_seed
        pd_rng = np.array([seed], dtype=np.uint64)
        rep_rng = np.array([seed], dtype=np.uint64)
        pd_scores = np.empty(n_games, dtype=np.int64)
        pd_max = np.empty(n_games, dtype=np.int64)
        pd_moves = np.empty(n_games, dtype=np.int64)
        rep_scores = np.empty(n_games, dtype=np.int64)
        rep_max = np.empty(n_games, dtype=np.int64)
        rep_moves = np.empty(n_games, dtype=np.int64)
        kernels.eval_afterstate_batch(
            weights, pd_rng, n_games, pd_scores, pd_max, pd_moves, **self.pd_kwargs,
        )
        reproduce_kernels.eval_afterstate_batch(
            weights, rep_rng, n_games, rep_scores, rep_max, rep_moves, **self.rep_kwargs,
        )
        self.assertTrue(np.array_equal(pd_scores, rep_scores))
        self.assertTrue(np.array_equal(pd_max, rep_max))
        self.assertTrue(np.array_equal(pd_moves, rep_moves))
        self.assertEqual(int(pd_rng[0]), int(rep_rng[0]))
        self.assertNotEqual(int(pd_rng[0]), seed)

    def test_eval_coupled_dual_batch_equals_afterstate_eval(self) -> None:
        cfg = config.get_config("td_coupled_dual")
        rng = np.random.default_rng(104)
        weights = rng.normal(0.0, 0.2, cfg.total_weights)
        n_games = 3
        seed = cfg.eval_seed
        a_rng = np.array([seed], dtype=np.uint64)
        b_rng = np.array([seed], dtype=np.uint64)
        a_scores = np.empty(n_games, dtype=np.int64)
        a_max = np.empty(n_games, dtype=np.int64)
        a_moves = np.empty(n_games, dtype=np.int64)
        b_scores = np.empty(n_games, dtype=np.int64)
        b_max = np.empty(n_games, dtype=np.int64)
        b_moves = np.empty(n_games, dtype=np.int64)
        kernels.eval_afterstate_batch(
            weights, a_rng, n_games, a_scores, a_max, a_moves, **self.pd_kwargs,
        )
        kernels.eval_coupled_dual_batch(
            weights, b_rng, n_games, b_scores, b_max, b_moves, **self.pd_kwargs,
        )
        self.assertTrue(np.array_equal(a_scores, b_scores))
        self.assertTrue(np.array_equal(a_max, b_max))
        self.assertTrue(np.array_equal(a_moves, b_moves))
        self.assertEqual(int(a_rng[0]), int(b_rng[0]))


if __name__ == "__main__":
    unittest.main()
