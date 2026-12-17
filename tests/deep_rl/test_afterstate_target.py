"""Tests for the TD-afterstate target and loss (src.deep_rl.targets).

For an afterstate ``z_t`` reached by action ``a_t`` from state ``s_t``:

    y_t = 0                                       if s_{t+1} terminal
    y_t = r(s_{t+1}, a_{t+1}) + gamma V(z_{t+1})  otherwise
    L   = 0.5 * mean((V(z_t) - stopgrad(y_t))^2)

The current action's reward ``r_t`` is NOT part of ``V(z_t)``'s target: only
the *next* action reward enters ``y_t``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.targets import td_afterstate_loss, td_afterstate_target


class TestTDAfterstateTarget(unittest.TestCase):
    def test_nonterminal_is_next_reward_plus_discounted_next_value(self):
        next_values = torch.tensor([10.0, 20.0, -4.0, 0.0])
        next_rewards = torch.tensor([4.0, 8.0, 2.0, 0.0])
        terminal = torch.zeros(4, dtype=torch.bool)
        gamma = 0.5
        y = td_afterstate_target(next_values, next_rewards, terminal, gamma=gamma)
        expected = next_rewards + gamma * next_values
        torch.testing.assert_close(y, expected)
        self.assertEqual(tuple(y.shape), (4,))
        # concrete numbers: 4+0.5*10=9, 8+0.5*20=18, 2+0.5*(-4)=0, 0
        torch.testing.assert_close(y, torch.tensor([9.0, 18.0, 0.0, 0.0]))

    def test_default_gamma_is_one_and_next_reward_is_used(self):
        next_values = torch.tensor([3.0, 4.0, 5.0])
        next_rewards = torch.tensor([100.0, 0.0, 7.0])
        y = td_afterstate_target(next_values, next_rewards, torch.zeros(3, dtype=torch.bool))
        # 100 + 1*3, 0 + 1*4, 7 + 1*5
        torch.testing.assert_close(y, torch.tensor([103.0, 4.0, 12.0]))
        # it is neither the reward alone nor the value alone
        self.assertFalse(torch.allclose(y, next_rewards))
        self.assertFalse(torch.allclose(y, next_values))
        # and not some "current reward" duplicate: changing only next_rewards
        # changes the target linearly with coefficient 1
        changed = td_afterstate_target(
            next_values, next_rewards + 10.0, torch.zeros(3, dtype=torch.bool)
        )
        torch.testing.assert_close(changed, y + 10.0)

    def test_gamma_zero_returns_next_reward(self):
        next_values = torch.tensor([10.0, -99.0, 3.0])
        next_rewards = torch.tensor([1.0, 2.0, 3.0])
        terminal = torch.tensor([False, False, True])
        y = td_afterstate_target(next_values, next_rewards, terminal, gamma=0.0)
        torch.testing.assert_close(y, torch.tensor([1.0, 2.0, 0.0]))

    def test_gamma_one_keeps_full_next_value(self):
        next_values = torch.tensor([123.5, -7.25])
        next_rewards = torch.tensor([1.0, 2.0])
        y = td_afterstate_target(
            next_values, next_rewards, torch.zeros(2, dtype=torch.bool), gamma=1.0
        )
        torch.testing.assert_close(y, torch.tensor([124.5, -5.25]))

    def test_terminal_rows_are_exactly_zero(self):
        next_values = torch.tensor([1e6, -1e6, 10.0, 5.0, 0.0])
        next_rewards = torch.tensor([100.0, 50.0, 3.0, 1.0, 0.0])
        terminal = torch.tensor([True, True, False, True, True])
        y = td_afterstate_target(next_values, next_rewards, terminal, gamma=0.9)
        expected = torch.tensor([0.0, 0.0, 3.0 + 0.9 * 10.0, 0.0, 0.0])
        torch.testing.assert_close(y, expected)
        # exact zeros for terminal rows (not merely close)
        self.assertTrue(torch.equal(y[terminal], torch.zeros(4)))
        self.assertEqual(float(y[0]), 0.0)
        self.assertEqual(float(y[1]), 0.0)
        self.assertEqual(float(y[3]), 0.0)
        self.assertEqual(float(y[4]), 0.0)

    def test_all_terminal_batch(self):
        next_values = torch.tensor([4.0, 5.0])
        next_rewards = torch.tensor([1.0, 2.0])
        terminal = torch.tensor([True, True])
        y = td_afterstate_target(next_values, next_rewards, terminal)
        self.assertTrue(torch.equal(y, torch.zeros(2)))

    def test_stop_gradient(self):
        next_values = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        next_rewards = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
        terminal = torch.tensor([False, True, False])
        y = td_afterstate_target(next_values, next_rewards, terminal, gamma=0.9)
        self.assertFalse(y.requires_grad)
        self.assertIsNone(y.grad_fn)
        self.assertIsNone(next_values.grad)
        self.assertIsNone(next_rewards.grad)
        with self.assertRaises(RuntimeError):
            y.sum().backward()
        self.assertIsNone(next_values.grad)
        self.assertIsNone(next_rewards.grad)

    def test_accepts_both_batch_shapes(self):
        for shape in [(4,), (4, 1)]:
            with self.subTest(shape=shape):
                next_values = torch.tensor([10.0, 20.0, 30.0, 40.0]).reshape(shape)
                next_rewards = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(shape)
                terminal = torch.tensor([False, True, False, True]).reshape(shape)
                y = td_afterstate_target(next_values, next_rewards, terminal, gamma=0.5)
                self.assertEqual(tuple(y.shape), (4,))
                expected = torch.tensor([6.0, 0.0, 18.0, 0.0])
                torch.testing.assert_close(y, expected)

    def test_dtype_follows_next_values(self):
        nv = torch.tensor([1.0, 2.0], dtype=torch.float64)
        nr = torch.tensor([1.0, 2.0], dtype=torch.float32)
        y = td_afterstate_target(nv, nr, torch.zeros(2, dtype=torch.bool))
        self.assertEqual(y.dtype, torch.float64)
        torch.testing.assert_close(y, torch.tensor([2.0, 4.0], dtype=torch.float64))

    def test_shape_mismatches_raise(self):
        mask = torch.zeros(3, dtype=torch.bool)
        with self.assertRaises(ValueError):
            td_afterstate_target(torch.zeros(3), torch.zeros(2), mask)
        with self.assertRaises(ValueError):
            td_afterstate_target(torch.zeros(3, 1), torch.zeros(3), mask)
        with self.assertRaises(ValueError):
            td_afterstate_target(torch.zeros(3), torch.zeros(3), torch.zeros(2, dtype=torch.bool))


class TestTDAfterstateLoss(unittest.TestCase):
    def test_loss_value_matches_half_mean_squared_error(self):
        current = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        next_values = torch.tensor([10.0, 20.0, 30.0])
        next_rewards = torch.tensor([1.0, 2.0, 3.0])
        terminal = torch.tensor([False, True, False])
        gamma = 0.5
        # y = [1+0.5*10, 0, 3+0.5*30] = [6, 0, 18]
        y_expected = torch.tensor([6.0, 0.0, 18.0])
        loss = td_afterstate_loss(current, next_values, next_rewards, terminal, gamma=gamma)
        expected = 0.5 * torch.mean((torch.tensor([1.0, 2.0, 3.0]) - y_expected) ** 2)
        torch.testing.assert_close(loss, expected)
        self.assertEqual(loss.ndim, 0)
        # (25 + 4 + 225) / 3 * 0.5 = 127 / 3 ~= 42.3333
        self.assertAlmostEqual(loss.item(), 127.0 / 3.0, delta=2e-5)

        loss.backward()
        expected_grad = (torch.tensor([1.0, 2.0, 3.0]) - y_expected) / 3.0
        torch.testing.assert_close(current.grad, expected_grad)

    def test_gradient_flows_only_to_current_values(self):
        current = torch.tensor([1.0, 2.0, -1.0], requires_grad=True)
        next_values = torch.tensor([5.0, 6.0, 7.0], requires_grad=True)
        next_rewards = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        terminal = torch.tensor([False, True, False])
        loss = td_afterstate_loss(current, next_values, next_rewards, terminal, gamma=0.9)
        loss.backward()
        self.assertIsNotNone(current.grad)
        self.assertIsNone(next_values.grad)
        self.assertIsNone(next_rewards.grad)
        # target values are detached: gradient = (current - y) / B
        y = td_afterstate_target(next_values, next_rewards, terminal, gamma=0.9)
        torch.testing.assert_close(current.grad, (torch.tensor([1.0, 2.0, -1.0]) - y) / 3.0)

    def test_zero_loss_when_prediction_equals_target(self):
        current = torch.tensor([1.0, 2.0], requires_grad=True)
        next_values = torch.tensor([0.0, 0.0], requires_grad=True)
        next_rewards = torch.tensor([1.0, 2.0])
        terminal = torch.tensor([False, False])
        loss = td_afterstate_loss(current, next_values, next_rewards, terminal)
        self.assertAlmostEqual(loss.item(), 0.0, places=7)
        loss.backward()
        torch.testing.assert_close(current.grad, torch.zeros(2))
        self.assertIsNone(next_values.grad)

    def test_terminal_row_contributes_current_value_squared(self):
        current = torch.tensor([2.0], requires_grad=True)
        next_values = torch.tensor([100.0])
        next_rewards = torch.tensor([7.0])
        terminal = torch.tensor([True])
        loss = td_afterstate_loss(current, next_values, next_rewards, terminal)
        # target = 0 -> 0.5 * 2^2 = 2.0
        self.assertAlmostEqual(loss.item(), 2.0, places=7)
        loss.backward()
        torch.testing.assert_close(current.grad, torch.tensor([2.0]))

    def test_loss_accepts_batch_and_column_shapes(self):
        for shape in [(3,), (3, 1)]:
            with self.subTest(shape=shape):
                current = torch.tensor([1.0, 2.0, 3.0]).reshape(shape).requires_grad_(True)
                next_values = torch.tensor([10.0, 20.0, 30.0]).reshape(shape)
                next_rewards = torch.tensor([1.0, 2.0, 3.0]).reshape(shape)
                terminal = torch.tensor([False, True, False]).reshape(shape)
                loss = td_afterstate_loss(
                    current, next_values, next_rewards, terminal, gamma=0.5
                )
                self.assertEqual(loss.ndim, 0)
                self.assertAlmostEqual(loss.item(), 127.0 / 3.0, delta=2e-5)
                loss.backward()
                self.assertEqual(tuple(current.grad.shape), shape)

    def test_terminal_mask_accepts_bool_and_numeric(self):
        current = torch.tensor([1.0, 2.0])
        nv = torch.tensor([10.0, 10.0])
        nr = torch.tensor([1.0, 2.0])
        y_bool = td_afterstate_loss(current, nv, nr, torch.tensor([True, False]))
        y_int = td_afterstate_loss(current, nv, nr, torch.tensor([1, 0]))
        self.assertAlmostEqual(y_bool.item(), y_int.item(), places=7)

    def test_shape_mismatches_raise(self):
        nv = torch.zeros(3)
        nr = torch.zeros(3)
        term = torch.zeros(3, dtype=torch.bool)
        with self.assertRaises(ValueError):
            td_afterstate_loss(torch.zeros(2), nv, nr, term)
        with self.assertRaises(ValueError):
            td_afterstate_loss(torch.zeros(3), torch.zeros(2), nr, term)
        with self.assertRaises(ValueError):
            td_afterstate_loss(torch.zeros(3), nv, torch.zeros(2), term)
        with self.assertRaises(ValueError):
            td_afterstate_loss(torch.zeros(3), nv, nr, torch.zeros(2, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
