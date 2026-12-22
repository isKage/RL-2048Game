"""Numerical tests for the three new update rules (acceptance item 3).

Covered here:

* paired PBRS rewards: r_det = r_merge + beta*(Phi(s') - Phi(s)) and
  r_sto = beta*(gamma*Phi(s'') - Phi(s'));
* the evaluation-period decision rule r_merge + beta*Phi(s') + U~(s')
  (a explicitly constructed board where omitting +beta*Phi(s') changes the
  greedy action);
* Coupled Dual-TD update A keeps -beta*Phi(s) in q_max (constructed check);
* Coupled Dual-TD update B reads V~(s'') after update A and adds r_sto;
* the terminal targets y = -beta*Phi(s') (method 1) and y_U = -beta*Phi(s')
  (method 2) with Phi(terminal) = 0;
* asymmetric risk-sensitive r_sto = lambda_pos*max(0,delta) - lambda_neg*max(0,-delta)
  with delta = gamma*V(s'') - U(s'), for both signs of delta, and the equivalent
  expectile-like update (1+lambda)*delta;
* single-step alpha semantics: every addressed tuple weight gets exactly
  alpha*(target - current), never divided by 17.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.stochastic_reward import config
from tests.stochastic_reward import reference_step as ref


def _board(rows: list[list[int]]) -> int:
    return ref.grid_to_board(rows)


# A board where, with zero weights, the PBRS evaluation values
# r_merge + beta*Phi(s') + U(s') rank RIGHT (action 1) best (value -2.5),
# while the naive rule r_merge + U(s') makes every action tie at 0
# (so naive greedy would pick action 0).
EVAL_PHI_BOARD = _board([
    [0, 1, 0, 0],
    [0, 0, 0, 3],
    [0, 5, 0, 4],
    [4, 0, 0, 1],
])

# Post-decision's constructed terminal boundary (one empty cell after LEFT;
# spawning a 2-tile or 4-tile there is terminal).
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

SAMPLE_BOARD = _board([
    [1, 2, 1, 2],
    [2, 1, 2, 1],
    [1, 2, 1, 2],
    [2, 1, 2, 0],
])


def _next_board(board: int, seed: int) -> int:
    """A reachable next state: a legal action's afterstate + one spawn."""
    from src.common.game_rules import add_random_tile_nb
    from src.stochastic_reward import tables

    rule = tables.get_tables()["empty_count"]
    rng = np.random.default_rng(seed)
    for action in rng.permutation(4).tolist():
        after, _ = ref.apply_move_py(board, action)
        if after != board:
            nxt, _ = add_random_tile_nb(np.uint64(after), np.uint64(seed), rule)
            return int(nxt)
    return board


def _argmax_strict(values: dict[int, float]) -> int:
    best_a = -1
    best_v = -1e300
    for action in sorted(values):
        if values[action] > best_v:
            best_v = values[action]
            best_a = action
    return best_a


class PBRSDecisionFormulaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg1 = config.get_config("pbrs_td_afterstate")
        cls.cfg2 = config.get_config("pbrs_coupled_dual")
        rng = np.random.default_rng(123)
        cls.u0 = rng.normal(0.0, 0.05, cls.cfg1.total_weights)

    def test_decision_candidate_uses_r_det_plus_u(self) -> None:
        for board in (SAMPLE_BOARD, EVAL_PHI_BOARD, BOUNDARY_BOARD):
            phi_s = ref.phi_py(board, self.cfg1)
            cands = ref.pbrs_candidates(self.u0, board, self.cfg1)
            self.assertEqual(len(cands), len(ref.standard_candidates(self.u0, board, self.cfg1)))
            for c in cands:
                phi_after = ref.phi_py(c.after_board, self.cfg1)
                self.assertEqual(c.phi_after, phi_after)
                self.assertAlmostEqual(
                    c.r_det,
                    c.reward + self.cfg1.beta * (phi_after - phi_s),
                    places=12,
                )
                self.assertAlmostEqual(
                    c.q_value,
                    c.r_det + ref.eval_table(self.u0, c.after_board, self.cfg1),
                    places=12,
                )

    def test_evaluation_formula_adds_plus_beta_phi_after(self) -> None:
        phi_s = ref.phi_py(EVAL_PHI_BOARD, self.cfg1)
        self.assertEqual(phi_s, -1.0)
        self.assertEqual(self.cfg1.beta, 1.0)
        zero = np.zeros(self.cfg1.total_weights)
        values = ref.pbrs_eval_values(zero, EVAL_PHI_BOARD, self.cfg1)
        self.assertEqual(set(values), {0, 1, 2, 3})
        # explicit formula: r_merge + beta*Phi(s') + U(s') with U = 0
        for action, value in values.items():
            after, reward = ref.apply_move_py(EVAL_PHI_BOARD, action)
            self.assertAlmostEqual(
                value, float(reward) + self.cfg1.beta * ref.phi_py(after, self.cfg1), places=12
            )
        self.assertEqual(_argmax_strict(values), 1)  # RIGHT thanks to +beta*Phi(s')
        # Naive r_merge + U(s') = r_merge (all zero merges) ties at 0 -> action 0.
        naive = {
            action: float(ref.apply_move_py(EVAL_PHI_BOARD, action)[1])
            for action in values
        }
        self.assertEqual(set(naive.values()), {0.0})
        self.assertEqual(_argmax_strict(naive), 0)

    def test_training_q_and_evaluation_q_differ_by_beta_phi_s(self) -> None:
        cands = ref.pbrs_candidates(self.u0, SAMPLE_BOARD, self.cfg1)
        evals = ref.pbrs_eval_values(self.u0, SAMPLE_BOARD, self.cfg1)
        phi_s = ref.phi_py(SAMPLE_BOARD, self.cfg1)
        self.assertNotEqual(phi_s, 0.0)
        for c in cands:
            self.assertAlmostEqual(evals[c.action], c.q_value + self.cfg1.beta * phi_s, places=12)


class CoupledDualUpdateFormulaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg2 = config.get_config("pbrs_coupled_dual")
        cls.cfg3 = config.get_config("asym_coupled_dual")
        rng = np.random.default_rng(321)
        cls.u0 = rng.normal(0.0, 0.05, cls.cfg2.total_weights)
        cls.v0 = rng.normal(0.0, 0.05, cls.cfg2.total_weights)
        cls.board = SAMPLE_BOARD
        cls.next_board = _next_board(SAMPLE_BOARD, 777)

    def test_update_a_keeps_minus_beta_phi_s_in_q_max(self) -> None:
        cfg = self.cfg2
        step = ref.pbrs_coupled_dual_step(
            self.v0, self.u0, self.board, self.next_board, cfg=cfg
        )
        phi_s = ref.phi_py(self.board, cfg)
        self.assertNotEqual(phi_s, 0.0)
        cands = ref.pbrs_candidates(self.u0, self.board, cfg)
        q_max = max(c.q_value for c in cands)
        # q_max contains -beta*Phi(s): q_max == max[r + beta*Phi(s') + U] - beta*Phi(s)
        q_without_phi_s = max(
            c.reward + cfg.beta * c.phi_after + ref.eval_table(self.u0, c.after_board, cfg)
            for c in cands
        )
        self.assertAlmostEqual(step["q_max"], q_max, places=12)
        self.assertAlmostEqual(
            step["q_max"], q_without_phi_s - cfg.beta * phi_s, places=12
        )
        self.assertNotAlmostEqual(step["q_max"], q_without_phi_s, places=6)
        # update A: V~ <- V~ + alpha_v * (q_max - V~(s))
        v_s_before = ref.eval_table(self.v0, self.board, cfg)
        self.assertAlmostEqual(step["v_s_before"], v_s_before, places=12)
        self.assertAlmostEqual(step["delta_v"], cfg.effective_alpha_v * (step["q_max"] - v_s_before), places=12)
        for t, addr in enumerate(ref.tuple_addresses(self.board, cfg)):
            expected = self.v0[t * cfg.tuple_weights + addr] + step["delta_v"]
            self.assertAlmostEqual(step["v_weights"][t * cfg.tuple_weights + addr], expected, places=12)

    def test_update_b_formula_uses_phi_next_and_v_after_update_a(self) -> None:
        cfg = self.cfg2
        step = ref.pbrs_coupled_dual_step(
            self.v0, self.u0, self.board, self.next_board, cfg=cfg
        )
        self.assertFalse(step["terminal"])
        phi_after = ref.phi_py(step["after_board"], cfg)
        phi_next = ref.phi_py(self.next_board, cfg)
        self.assertEqual(step["phi_after"], phi_after)
        self.assertEqual(step["phi_next"], phi_next)
        # V~(s'') must be read from the table AFTER update A.
        v_next = ref.eval_table(step["v_weights"], self.next_board, cfg)
        self.assertAlmostEqual(step["v_next"], v_next, places=12)
        expected_y = cfg.beta * (cfg.gamma * phi_next - phi_after) + cfg.gamma * v_next
        self.assertAlmostEqual(step["y_u"], expected_y, places=12)
        self.assertAlmostEqual(step["r_sto"], cfg.beta * (cfg.gamma * phi_next - phi_after), places=12)
        self.assertAlmostEqual(
            step["delta_u"], cfg.effective_alpha_u * (expected_y - step["u_chosen"]), places=12
        )
        for t, addr in enumerate(ref.tuple_addresses(step["after_board"], cfg)):
            expected = self.u0[t * cfg.tuple_weights + addr] + step["delta_u"]
            self.assertAlmostEqual(step["u_weights"][t * cfg.tuple_weights + addr], expected, places=12)

    def test_update_b_reads_v_after_update_a_observably(self) -> None:
        # Put large weights on tuple addresses shared by V(s) and V(s'') so the
        # V update A measurably changes V(s''); y_U must use the updated value.
        cfg = self.cfg2
        v0 = np.zeros(cfg.total_weights)
        addrs_s = ref.tuple_addresses(self.board, cfg)
        addrs_next = ref.tuple_addresses(self.next_board, cfg)
        shared = sorted(set(addrs_s) & set(addrs_next))
        self.assertTrue(shared, "constructed board pair should share tuple addresses")
        for t, addr in enumerate(addrs_s):
            v0[t * cfg.tuple_weights + addr] = 1.0
        step = ref.pbrs_coupled_dual_step(v0, self.u0, self.board, self.next_board, cfg=cfg)
        v_before = ref.eval_table(v0, self.next_board, cfg)
        v_after = ref.eval_table(step["v_weights"], self.next_board, cfg)
        self.assertNotEqual(v_before, v_after)
        self.assertAlmostEqual(step["v_next"], v_after, places=12)
        self.assertAlmostEqual(
            step["y_u"],
            cfg.beta * (cfg.gamma * step["phi_next"] - step["phi_after"]) + cfg.gamma * v_after,
            places=12,
        )


class TerminalTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg1 = config.get_config("pbrs_td_afterstate")
        cls.cfg2 = config.get_config("pbrs_coupled_dual")
        cls.u0 = np.zeros(cls.cfg1.total_weights)
        cls.v0 = np.zeros(cls.cfg1.total_weights)
        # 300 on the afterstate tuple makes LEFT greedy (same trick as post_decision).
        cls.u0[1 * cls.cfg1.tuple_weights + 14925] = 300.0
        cls.v0[0 * cls.cfg1.tuple_weights + 7038] = 4.0

    def _assert_boundary(self) -> None:
        self.assertFalse(ref.is_terminal_py(BOUNDARY_BOARD))
        self.assertTrue(ref.is_terminal_py(BOUNDARY_NEXT_2))
        self.assertTrue(ref.is_terminal_py(BOUNDARY_NEXT_4))
        self.assertEqual(ref.apply_move_py(BOUNDARY_BOARD, 3), (BOUNDARY_AFTER, 0))

    def test_method1_terminal_target_is_minus_beta_phi_after(self) -> None:
        self._assert_boundary()
        for nxt in (BOUNDARY_NEXT_2, BOUNDARY_NEXT_4):
            step = ref.pbrs_td_afterstate_step(
                self.u0, BOUNDARY_BOARD, nxt, cfg=self.cfg1, alpha=0.5
            )
            self.assertEqual(step["action"], 3)  # LEFT
            self.assertEqual(step["after_board"], BOUNDARY_AFTER)
            self.assertTrue(step["terminal"])
            phi_after = ref.phi_py(BOUNDARY_AFTER, self.cfg1)
            self.assertNotEqual(phi_after, 0.0)
            self.assertEqual(step["phi_after"], phi_after)
            self.assertEqual(step["phi_next"], 0.0)  # hard terminal convention
            self.assertAlmostEqual(step["r_sto"], -self.cfg1.beta * phi_after, places=12)
            self.assertAlmostEqual(step["y"], -self.cfg1.beta * phi_after, places=12)
            self.assertNotEqual(step["y"], 0.0)
            self.assertAlmostEqual(
                step["delta"], 0.5 * (step["y"] - step["u_chosen"]), places=12
            )
            self.assertEqual(step["u_chosen"], 300.0)
            for t, addr in enumerate(ref.tuple_addresses(BOUNDARY_AFTER, self.cfg1)):
                self.assertAlmostEqual(
                    step["u_weights"][t * self.cfg1.tuple_weights + addr],
                    self.u0[t * self.cfg1.tuple_weights + addr] + step["delta"],
                    places=12,
                )

    def test_method1_terminal_target_is_zero_when_beta_zero(self) -> None:
        from dataclasses import replace

        cfg0 = replace(self.cfg1, beta=0.0)
        step = ref.pbrs_td_afterstate_step(
            self.u0, BOUNDARY_BOARD, BOUNDARY_NEXT_2, cfg=cfg0, alpha=0.5
        )
        self.assertEqual(step["y"], 0.0)
        self.assertEqual(step["r_sto"], 0.0)

    def test_method2_terminal_target_and_v_update(self) -> None:
        self._assert_boundary()
        for nxt in (BOUNDARY_NEXT_2, BOUNDARY_NEXT_4):
            step = ref.pbrs_coupled_dual_step(
                self.v0, self.u0, BOUNDARY_BOARD, nxt, cfg=self.cfg2
            )
            self.assertEqual(step["action"], 3)
            self.assertTrue(step["terminal"])
            phi_after = ref.phi_py(BOUNDARY_AFTER, self.cfg2)
            self.assertAlmostEqual(step["y_u"], -self.cfg2.beta * phi_after, places=12)
            self.assertNotEqual(step["y_u"], 0.0)
            self.assertEqual(step["v_next"], 0.0)
            self.assertEqual(step["phi_next"], 0.0)
            self.assertAlmostEqual(
                step["delta_u"], self.cfg2.effective_alpha_u * (step["y_u"] - step["u_chosen"]), places=12
            )
            # update A still happens on the pre-terminal state
            self.assertAlmostEqual(step["v_s_before"], 4.0, places=12)
            self.assertAlmostEqual(
                step["delta_v"], self.cfg2.effective_alpha_v * (step["q_max"] - 4.0), places=12
            )
            for t, addr in enumerate(ref.tuple_addresses(BOUNDARY_BOARD, self.cfg2)):
                self.assertAlmostEqual(
                    step["v_weights"][t * self.cfg2.tuple_weights + addr],
                    self.v0[t * self.cfg2.tuple_weights + addr] + step["delta_v"],
                    places=12,
                )

    def test_method3_terminal_uses_zero_v_next(self) -> None:
        self._assert_boundary()
        step = ref.asym_coupled_dual_step(
            self.v0, self.u0, BOUNDARY_BOARD, BOUNDARY_NEXT_2, cfg=config.get_config("asym_coupled_dual")
        )
        self.assertTrue(step["terminal"])
        self.assertEqual(step["v_next"], 0.0)
        self.assertAlmostEqual(step["delta_sto"], -step["u_chosen"], places=12)
        cfg = config.get_config("asym_coupled_dual")
        expected = cfg.lambda_pos * max(0.0, step["delta_sto"]) - cfg.lambda_neg * max(0.0, -step["delta_sto"])
        self.assertAlmostEqual(step["r_sto"], expected, places=12)


class AsymmetricRiskFormulaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = config.get_config("asym_coupled_dual")
        rng = np.random.default_rng(555)
        cls.u0 = rng.normal(0.0, 0.05, cls.cfg.total_weights)
        cls.v0 = rng.normal(0.0, 0.05, cls.cfg.total_weights)
        cls.board = SAMPLE_BOARD
        cls.next_board = _next_board(SAMPLE_BOARD, 999)

    def test_asym_r_sto_and_target_formula(self) -> None:
        cfg = self.cfg
        step = ref.asym_coupled_dual_step(
            self.v0, self.u0, self.board, self.next_board, cfg=cfg
        )
        self.assertAlmostEqual(step["delta_sto"], cfg.gamma * step["v_next"] - step["u_chosen"], places=12)
        expected_r = (
            cfg.lambda_pos * max(0.0, step["delta_sto"])
            - cfg.lambda_neg * max(0.0, -step["delta_sto"])
        )
        self.assertAlmostEqual(step["r_sto"], expected_r, places=12)
        self.assertAlmostEqual(step["y_u"], expected_r + cfg.gamma * step["v_next"], places=12)
        self.assertAlmostEqual(
            step["delta_u"], cfg.effective_alpha_u * (step["y_u"] - step["u_chosen"]), places=12
        )
        # equivalently y_U - U(s') = (1 + lambda) * delta_sto
        mult = 1.0 + cfg.lambda_pos if step["delta_sto"] >= 0 else 1.0 + cfg.lambda_neg
        self.assertAlmostEqual(step["y_u"] - step["u_chosen"], mult * step["delta_sto"], places=12)

    def test_asym_negative_surprise_penalized_with_lambda_neg(self) -> None:
        cfg = self.cfg
        u0 = np.zeros(cfg.total_weights)
        v0 = np.zeros(cfg.total_weights)
        board = _board([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        nxt = _next_board(board, 21)
        # Give the greedy afterstate (RIGHT: [0,0,0,2]) a high U value so that
        # U(s') = 100 while V(s'') stays small -> delta_sto < 0.
        chosen_after = ref.apply_move_py(board, 1)[0]
        for t, addr in enumerate(ref.tuple_addresses(chosen_after, cfg)):
            u0[t * cfg.tuple_weights + addr] += 100.0 / 17.0
        step = ref.asym_coupled_dual_step(v0, u0, board, nxt, cfg=cfg)
        self.assertEqual(step["action"], 1)
        self.assertLess(step["delta_sto"], 0.0)
        self.assertAlmostEqual(step["r_sto"], cfg.lambda_neg * step["delta_sto"], places=10)
        self.assertLess(step["r_sto"], 0.0)
        self.assertAlmostEqual(
            step["y_u"] - step["u_chosen"], (1.0 + cfg.lambda_neg) * step["delta_sto"], places=10
        )

    def test_asym_positive_surprise_uses_lambda_pos(self) -> None:
        cfg = self.cfg
        u0 = np.zeros(cfg.total_weights)
        v0 = np.zeros(cfg.total_weights)
        board = _board([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        nxt = _next_board(board, 21)
        # make V(s'') == 100 via the updated V table (V(s) is ~0 so update A is tiny)
        for t, addr in enumerate(ref.tuple_addresses(nxt, cfg)):
            v0[t * cfg.tuple_weights + addr] = 100.0 / 17.0
        step = ref.asym_coupled_dual_step(v0, u0, board, nxt, cfg=cfg)
        self.assertGreater(step["delta_sto"], 0.0)
        self.assertAlmostEqual(step["r_sto"], cfg.lambda_pos * step["delta_sto"], places=10)
        self.assertAlmostEqual(
            step["y_u"] - step["u_chosen"], (1.0 + cfg.lambda_pos) * step["delta_sto"], places=10
        )

    def test_lambda_neg_zero_does_not_penalize_negative_surprise(self) -> None:
        from dataclasses import replace

        cfg0 = replace(self.cfg, lambda_pos=0.0, lambda_neg=0.0)
        step = ref.asym_coupled_dual_step(self.v0, self.u0, self.board, self.next_board, cfg=cfg0)
        self.assertEqual(step["r_sto"], 0.0)

    def test_lambda_neg_penalizes_negative_surprise_only(self) -> None:
        cfg = self.cfg
        step = ref.asym_coupled_dual_step(self.v0, self.u0, self.board, self.next_board, cfg=cfg)
        if step["delta_sto"] < 0:
            self.assertLess(step["r_sto"], 0.0)
        else:
            self.assertGreaterEqual(step["r_sto"], 0.0)


class AlphaSemanticsTests(unittest.TestCase):
    """Single-step alpha semantics: direct alpha per addressed tuple weight."""

    def _assert_updates(self, before, after, addrs, delta, cfg):
        expected = np.array(before, dtype=np.float64, copy=True)
        for t, addr in enumerate(addrs):
            expected[t * cfg.tuple_weights + addr] += delta
        self.assertTrue(np.array_equal(after, expected))

    def test_afterstate_alpha_direct(self) -> None:
        cfg = config.get_config("pbrs_td_afterstate")
        u0 = np.random.default_rng(1).normal(0.0, 0.05, cfg.total_weights)
        step = ref.pbrs_td_afterstate_step(u0, SAMPLE_BOARD, _next_board(SAMPLE_BOARD, 5), cfg=cfg, alpha=0.5)
        addrs = ref.tuple_addresses(step["after_board"], cfg)
        self._assert_updates(u0, step["u_weights"], addrs, step["delta"], cfg)
        self.assertAlmostEqual(step["delta"], 0.5 * (step["y"] - step["u_chosen"]), places=12)
        # Not divided by 17: the weight change equals alpha*(y-U) for a unique address.
        t = 0
        addr = addrs[t]
        self.assertAlmostEqual(
            step["u_weights"][t * cfg.tuple_weights + addr] - u0[t * cfg.tuple_weights + addr],
            step["delta"],
            places=12,
        )

    def test_coupled_alpha_direct(self) -> None:
        for method in ("pbrs_coupled_dual", "asym_coupled_dual"):
            cfg = config.get_config(method)
            rng = np.random.default_rng(2)
            v0 = rng.normal(0.0, 0.05, cfg.total_weights)
            u0 = rng.normal(0.0, 0.05, cfg.total_weights)
            nxt = _next_board(SAMPLE_BOARD, 5)
            if method == "pbrs_coupled_dual":
                step = ref.pbrs_coupled_dual_step(v0, u0, SAMPLE_BOARD, nxt, cfg=cfg)
            else:
                step = ref.asym_coupled_dual_step(v0, u0, SAMPLE_BOARD, nxt, cfg=cfg)
            self._assert_updates(
                v0, step["v_weights"], ref.tuple_addresses(SAMPLE_BOARD, cfg),
                step["delta_v"], cfg,
            )
            self._assert_updates(
                u0, step["u_weights"], ref.tuple_addresses(step["after_board"], cfg),
                step["delta_u"], cfg,
            )
            self.assertAlmostEqual(
                step["delta_v"], cfg.effective_alpha_v * (step["q_max"] - step["v_s_before"]), places=12
            )


if __name__ == "__main__":
    unittest.main()
