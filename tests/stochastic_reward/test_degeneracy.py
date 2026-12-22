"""Degeneracy-consistency tests (acceptance item 2).

* beta = 0 makes pbrs_td_afterstate a literal TD-Afterstate single-step update;
* beta = 0 makes pbrs_coupled_dual a literal Coupled Dual-TD single-step update;
* lambda_pos = lambda_neg = 0 makes asym_coupled_dual a literal Coupled Dual-TD
  single-step update;
* at those degenerate settings the full-game Numba kernels are bitwise identical
  to the existing post_decision kernels (read-only parity anchor) and the
  beta = 0 evaluation kernel is bitwise identical to post_decision evaluation.

The post_decision modules are imported read-only; nothing there is modified.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from src.common.game_rules import add_random_tile_nb
from src.stochastic_reward import config, kernels, tables
from tests.stochastic_reward import reference_step as ref


def _board(rows: list[list[int]]) -> int:
    return ref.grid_to_board(rows)


# Post-decision's constructed terminal boundary board: one empty cell after LEFT,
# and spawning either tile there is terminal.
BOUNDARY_BOARD = _board([
    [2, 1, 4, 3],
    [4, 0, 6, 5],
    [6, 2, 6, 4],
    [1, 5, 2, 6],
])
BOUNDARY_AFTER = _board([
    [2, 1, 4, 3],
    [4, 6, 5, 0],
    [6, 2, 6, 4],
    [1, 5, 2, 6],
])
BOUNDARY_NEXT_2 = _board([
    [2, 1, 4, 3],
    [4, 6, 5, 1],
    [6, 2, 6, 4],
    [1, 5, 2, 6],
])
BOUNDARY_NEXT_4 = _board([
    [2, 1, 4, 3],
    [4, 6, 5, 2],
    [6, 2, 6, 4],
    [1, 5, 2, 6],
])

SAMPLES = [
    _board([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    _board([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 0]]),
    _board([[2, 0, 4, 4], [0, 2, 0, 2], [1, 1, 0, 0], [8, 0, 0, 0]]),
    _board([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
]


def _next_board(board: int, seed: int) -> int:
    """A reachable next state: LEGAL action's afterstate + one SplitMix64 spawn."""
    rng = np.random.default_rng(seed)
    actions = rng.permutation(4).tolist()
    rule = tables.get_tables()["empty_count"]
    for action in actions:
        after, _ = ref.apply_move_py(board, action)
        if after != board:
            nxt, _ = add_random_tile_nb(np.uint64(after), np.uint64(seed), rule)
            return int(nxt)
    return board


class SingleStepDegeneracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg1 = config.get_config("pbrs_td_afterstate")
        cls.cfg2 = config.get_config("pbrs_coupled_dual")
        cls.cfg3 = config.get_config("asym_coupled_dual")
        cls.cfg1_zero = replace(cls.cfg1, beta=0.0)
        cls.cfg2_zero = replace(cls.cfg2, beta=0.0)
        cls.cfg3_zero = replace(cls.cfg3, lambda_pos=0.0, lambda_neg=0.0)
        rng = np.random.default_rng(2024)
        cls.u0 = rng.normal(0.0, 0.05, cls.cfg1.total_weights)
        cls.v0 = rng.normal(0.0, 0.05, cls.cfg1.total_weights)

    def _pairs(self):
        pairs = [(b, _next_board(b, 100 + i)) for i, b in enumerate(SAMPLES)]
        pairs.append((BOUNDARY_BOARD, BOUNDARY_NEXT_2))
        pairs.append((BOUNDARY_BOARD, BOUNDARY_NEXT_4))
        return pairs

    def test_beta_zero_td_afterstate_equals_standard_single_step(self) -> None:
        for i, (board, nxt) in enumerate(self._pairs()):
            with self.subTest(i=i, board=f"{board:#x}", next=f"{nxt:#x}"):
                ours = ref.pbrs_td_afterstate_step(
                    self.u0, board, nxt, cfg=self.cfg1_zero, alpha=self.cfg1.alpha
                )
                base = ref.standard_td_afterstate_step(
                    self.u0, board, nxt, cfg=self.cfg1, alpha=self.cfg1.alpha
                )
                self.assertEqual(ours["action"], base["action"])
                self.assertEqual(ours["after_board"], base["after_board"])
                self.assertEqual(ours["terminal"], base["terminal"])
                self.assertEqual(ours["q_values"], base["q_values"])
                self.assertEqual(ours["q_max"], base["q_max"])
                self.assertEqual(ours["delta"], base["delta"])
                self.assertEqual(ours["u_chosen"], base["u_chosen"])
                self.assertEqual(ours["y"], base["y"])
                self.assertTrue(np.array_equal(ours["u_weights"], base["u_weights"]))
                self.assertEqual(ours["delta"], self.cfg1.alpha * (base["y"] - base["u_chosen"]))
                self.assertFalse(np.array_equal(ours["u_weights"], self.u0))

    def test_beta_zero_pbrs_coupled_dual_equals_standard_single_step(self) -> None:
        for i, (board, nxt) in enumerate(self._pairs()):
            with self.subTest(i=i, board=f"{board:#x}", next=f"{nxt:#x}"):
                ours = ref.pbrs_coupled_dual_step(
                    self.v0, self.u0, board, nxt, cfg=self.cfg2_zero
                )
                base = ref.standard_coupled_dual_step(
                    self.v0, self.u0, board, nxt, cfg=self.cfg2
                )
                for key in ("action", "after_board", "terminal", "q_values", "q_max",
                            "u_chosen", "v_s_before", "delta_v", "v_s_after",
                            "v_next", "y_u", "delta_u"):
                    self.assertEqual(ours[key], base[key], msg=key)
                self.assertTrue(np.array_equal(ours["v_weights"], base["v_weights"]))
                self.assertTrue(np.array_equal(ours["u_weights"], base["u_weights"]))
                self.assertFalse(np.array_equal(ours["v_weights"], self.v0))
                self.assertFalse(np.array_equal(ours["u_weights"], self.u0))

    def test_zero_lambda_asym_equals_standard_coupled_dual_single_step(self) -> None:
        for i, (board, nxt) in enumerate(self._pairs()):
            with self.subTest(i=i, board=f"{board:#x}", next=f"{nxt:#x}"):
                ours = ref.asym_coupled_dual_step(
                    self.v0, self.u0, board, nxt, cfg=self.cfg3_zero
                )
                base = ref.standard_coupled_dual_step(
                    self.v0, self.u0, board, nxt, cfg=self.cfg3
                )
                for key in ("action", "after_board", "terminal", "q_values", "q_max",
                            "u_chosen", "v_s_before", "delta_v", "v_s_after",
                            "v_next", "delta_u"):
                    self.assertEqual(ours[key], base[key], msg=key)
                self.assertEqual(ours["y_u"], base["y_u"])
                self.assertTrue(np.array_equal(ours["v_weights"], base["v_weights"]))
                self.assertTrue(np.array_equal(ours["u_weights"], base["u_weights"]))


class FullGameDegeneracyParityTests(unittest.TestCase):
    """At degenerate parameters the full-game kernels match post_decision bitwise."""

    @classmethod
    def setUpClass(cls) -> None:
        # Read-only baseline kernels (never modified; same role as the reproduce
        # parity anchor in tests/post_decision/test_kernels_parity.py).
        from src.post_decision import config as pd_config
        from src.post_decision import kernels as pd_kernels
        from src.post_decision import tables as pd_tables

        cls.pd_cfg = {
            "td_afterstate": pd_config.get_config("td_afterstate"),
            "td_coupled_dual": pd_config.get_config("td_coupled_dual"),
        }
        cls.pd_kernels = pd_kernels
        cls.pd_tables = pd_tables

    def _run_pair_afterstate(self, weights0: np.ndarray, seed: int, n_games: int):
        from src.stochastic_reward import config as sr_config

        cfg = sr_config.get_config("pbrs_td_afterstate")
        cfg_zero = replace(cfg, beta=0.0)
        u_ours = np.array(weights0, dtype=np.float64, copy=True)
        u_pd = np.array(weights0, dtype=np.float64, copy=True)
        rng_ours = np.array([seed], dtype=np.uint64)
        rng_pd = np.array([seed], dtype=np.uint64)
        s1 = np.empty(n_games, dtype=np.int64)
        m1 = np.empty(n_games, dtype=np.int64)
        v1 = np.empty(n_games, dtype=np.int64)
        s2 = np.empty(n_games, dtype=np.int64)
        m2 = np.empty(n_games, dtype=np.int64)
        v2 = np.empty(n_games, dtype=np.int64)
        kernels.train_pbrs_td_afterstate_batch(
            u_ours, cfg_zero.alpha, 0.0, 1.0, rng_ours, n_games, s1, m1, v1,
            **tables.table_kwargs(cfg_zero),
        )
        self.pd_kernels.train_afterstate_batch(
            u_pd, self.pd_cfg["td_afterstate"].alpha, rng_pd, n_games, s2, m2, v2,
            **self.pd_tables.table_kwargs(),
        )
        self.assertTrue(np.array_equal(u_ours, u_pd), "weights differ from post_decision")
        self.assertTrue(np.array_equal(s1, s2))
        self.assertTrue(np.array_equal(m1, m2))
        self.assertTrue(np.array_equal(v1, v2))
        self.assertEqual(int(rng_ours[0]), int(rng_pd[0]))
        return u_ours

    def _run_pair_coupled(self, v0: np.ndarray, u0: np.ndarray, seed: int, n_games: int,
                          kind: str):
        from src.stochastic_reward import config as sr_config

        if kind == "pbrs":
            cfg = replace(sr_config.get_config("pbrs_coupled_dual"), beta=0.0)
            alpha_v, alpha_u = cfg.effective_alpha_v, cfg.effective_alpha_u
        else:
            cfg = replace(
                sr_config.get_config("asym_coupled_dual"), lambda_pos=0.0, lambda_neg=0.0
            )
            alpha_v, alpha_u = cfg.effective_alpha_v, cfg.effective_alpha_u
        v_ours = np.array(v0, dtype=np.float64, copy=True)
        u_ours = np.array(u0, dtype=np.float64, copy=True)
        v_pd = np.array(v0, dtype=np.float64, copy=True)
        u_pd = np.array(u0, dtype=np.float64, copy=True)
        rng_ours = np.array([seed], dtype=np.uint64)
        rng_pd = np.array([seed], dtype=np.uint64)
        s1 = np.empty(n_games, dtype=np.int64)
        m1 = np.empty(n_games, dtype=np.int64)
        mv1 = np.empty(n_games, dtype=np.int64)
        s2 = np.empty(n_games, dtype=np.int64)
        m2 = np.empty(n_games, dtype=np.int64)
        mv2 = np.empty(n_games, dtype=np.int64)
        if kind == "pbrs":
            kernels.train_pbrs_coupled_dual_batch(
                v_ours, u_ours, alpha_v, alpha_u, 0.0, 1.0, rng_ours, n_games,
                s1, m1, mv1, **tables.table_kwargs(cfg),
            )
        else:
            kernels.train_asym_coupled_dual_batch(
                v_ours, u_ours, alpha_v, alpha_u, 1.0, 0.0, 0.0, rng_ours, n_games,
                s1, m1, mv1, **tables.table_kwargs(cfg),
            )
        pd_cfg = self.pd_cfg["td_coupled_dual"]
        self.pd_kernels.train_coupled_dual_batch(
            v_pd, u_pd, pd_cfg.effective_alpha_v, pd_cfg.effective_alpha_u,
            rng_pd, n_games, s2, m2, mv2, **self.pd_tables.table_kwargs(),
        )
        self.assertTrue(np.array_equal(v_ours, v_pd), f"{kind}: V weights differ")
        self.assertTrue(np.array_equal(u_ours, u_pd), f"{kind}: U weights differ")
        self.assertTrue(np.array_equal(s1, s2))
        self.assertTrue(np.array_equal(m1, m2))
        self.assertTrue(np.array_equal(mv1, mv2))
        self.assertEqual(int(rng_ours[0]), int(rng_pd[0]))

    def test_td_afterstate_beta_zero_full_game_parity_zero_weights(self) -> None:
        w = self._run_pair_afterstate(
            np.zeros(860625, dtype=np.float64), int(self.pd_cfg["td_afterstate"].train_seed), 1
        )
        self.assertTrue(np.any(w != 0.0))

    def test_td_afterstate_beta_zero_full_game_parity_random_weights(self) -> None:
        rng = np.random.default_rng(43)
        w0 = rng.normal(0.0, 0.1, 860625)
        w = self._run_pair_afterstate(w0, 987654321, 1)
        self.assertFalse(np.array_equal(w, w0))

    def test_pbrs_coupled_beta_zero_full_game_parity(self) -> None:
        rng = np.random.default_rng(44)
        v0 = rng.normal(0.0, 0.1, 860625)
        u0 = rng.normal(0.0, 0.1, 860625)
        self._run_pair_coupled(v0, u0, 987654321, 1, "pbrs")
        self._run_pair_coupled(np.zeros(860625), np.zeros(860625), 20240614, 1, "pbrs")

    def test_asym_zero_lambda_full_game_parity(self) -> None:
        rng = np.random.default_rng(45)
        v0 = rng.normal(0.0, 0.1, 860625)
        u0 = rng.normal(0.0, 0.1, 860625)
        self._run_pair_coupled(v0, u0, 987654321, 1, "asym")
        self._run_pair_coupled(np.zeros(860625), np.zeros(860625), 20240614, 1, "asym")

    def test_eval_beta_zero_matches_post_decision_eval(self) -> None:
        from src.stochastic_reward import config as sr_config

        cfg = sr_config.get_config("pbrs_td_afterstate")
        rng = np.random.default_rng(46)
        weights = rng.normal(0.0, 0.2, cfg.total_weights)
        n = 2
        s1 = np.empty(n, dtype=np.int64)
        m1 = np.empty(n, dtype=np.int64)
        v1 = np.empty(n, dtype=np.int64)
        s2 = np.empty(n, dtype=np.int64)
        m2 = np.empty(n, dtype=np.int64)
        v2 = np.empty(n, dtype=np.int64)
        r1 = np.array([int(cfg.eval_seed)], dtype=np.uint64)
        r2 = np.array([int(cfg.eval_seed)], dtype=np.uint64)
        kernels.eval_stochastic_batch(
            weights, 0.0, r1, n, s1, m1, v1, **tables.table_kwargs(cfg)
        )
        self.pd_kernels.eval_afterstate_batch(
            weights, r2, n, s2, m2, v2, **self.pd_tables.table_kwargs()
        )
        self.assertTrue(np.array_equal(s1, s2))
        self.assertTrue(np.array_equal(m1, m2))
        self.assertTrue(np.array_equal(v1, v2))
        self.assertEqual(int(r1[0]), int(r2[0]))


if __name__ == "__main__":
    unittest.main()
