"""Tests for Double DQN targets, loss, mask validation and epsilon annealing.

    a* = argmax_{a' in A(s')} Q_online(s', a')
    y  = r + gamma * Q_target(s', a*)   (non-terminal)
    y  = r                              (terminal; no argmax on terminal rows)

Targets are computed under ``torch.no_grad()``; illegal actions are masked;
a non-terminal next state with an all-false legal mask is an environment
consistency error (``ValueError``).
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.targets import (
    double_dqn_loss,
    double_dqn_target,
    epsilon_for_env_steps,
    validate_next_legal_mask,
)


def _mask(rows):
    return torch.tensor(rows, dtype=torch.bool)


class TestDoubleDQNTarget(unittest.TestCase):
    def test_online_selects_action_target_evaluates(self):
        # online argmax = 1, target argmax = 0 (value 10)
        online = torch.tensor([[0.0, 5.0, 0.0, 0.0]])
        target = torch.tensor([[10.0, 1.0, 2.0, 3.0]])
        rewards = torch.tensor([2.0])
        done = torch.tensor([False])
        mask = _mask([[True, True, True, True]])
        y, a_star = double_dqn_target(online, target, rewards, done, mask, gamma=1.0)
        self.assertEqual(a_star.tolist(), [1])
        torch.testing.assert_close(y, torch.tensor([3.0]))  # 2 + 1*Q_target[1]=1
        # not the vanilla-DQN target 2 + max(target)=12, nor 2 + target[0]=12
        self.assertNotAlmostEqual(y.item(), 12.0)
        self.assertNotAlmostEqual(y.item(), 11.0)

    def test_online_selection_uses_discount_on_target_value(self):
        online = torch.tensor([[0.0, 5.0, 0.0, 0.0]])
        target = torch.tensor([[10.0, 1.0, 2.0, 3.0]])
        y, a_star = double_dqn_target(
            online,
            target,
            torch.tensor([2.0]),
            torch.tensor([False]),
            _mask([[True, True, True, True]]),
            gamma=0.5,
        )
        self.assertEqual(a_star.tolist(), [1])
        torch.testing.assert_close(y, torch.tensor([2.5]))  # 2 + 0.5*1

    def test_batch_mixed_online_argmax_and_target_values(self):
        online = torch.tensor(
            [[0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 9.0], [3.0, 2.0, 1.0, 0.0]]
        )
        target = torch.tensor(
            [[10.0, 1.0, 2.0, 3.0], [8.0, 7.0, 6.0, 5.0], [0.0, 4.0, 2.0, 1.0]]
        )
        rewards = torch.tensor([2.0, 4.0, 6.0])
        done = torch.tensor([False, False, False])
        mask = _mask([[True] * 4] * 3)
        y, a_star = double_dqn_target(online, target, rewards, done, mask, gamma=1.0)
        self.assertEqual(a_star.tolist(), [1, 3, 0])
        # row0: 2+target[1]=3; row1: 4+target[3]=9; row2: 6+target[0]=6
        torch.testing.assert_close(y, torch.tensor([3.0, 9.0, 6.0]))
        # if target were the online network (vanilla DQN) row0 would be 2+5=7
        self.assertNotAlmostEqual(y[0].item(), 7.0)

    def test_done_returns_reward_and_does_not_use_next_q(self):
        online = torch.tensor([[0.5, 2.0, 1.0, 3.0]])
        target = torch.tensor([[100.0, 200.0, 300.0, 400.0]])
        rewards = torch.tensor([7.5])
        done = torch.tensor([True])
        mask = _mask([[False, False, False, False]])
        y, a_star = double_dqn_target(online, target, rewards, done, mask, gamma=0.9)
        self.assertTrue(torch.equal(y, torch.tensor([7.5])))
        self.assertEqual(a_star.tolist(), [0])  # placeholder only; no argmax performed

    def test_terminal_row_with_all_minus_inf_online_and_empty_mask(self):
        online = torch.full((1, 4), float("-inf"))
        target = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
        y, a_star = double_dqn_target(
            online,
            target,
            torch.tensor([3.0]),
            torch.tensor([True]),
            _mask([[False, False, False, False]]),
        )
        self.assertTrue(torch.equal(y, torch.tensor([3.0])))
        self.assertEqual(a_star.tolist(), [0])
        self.assertTrue(torch.isfinite(y).all())

    def test_done_row_ignores_mask_and_next_values_even_if_mask_all_true(self):
        online = torch.tensor([[9.0, 8.0, 7.0, 6.0]])
        target = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        y, a_star = double_dqn_target(
            online,
            target,
            torch.tensor([5.0]),
            torch.tensor([True]),
            _mask([[True, True, True, True]]),
        )
        self.assertTrue(torch.equal(y, torch.tensor([5.0])))
        self.assertEqual(a_star.tolist(), [0])

    def test_mixed_terminal_and_nonterminal_batch(self):
        online = torch.tensor(
            [
                [float("-inf")] * 4,  # terminal: never argmaxed
                [0.0, 0.0, 7.0, 0.0],  # non-terminal: online picks 2
                [1.0, 2.0, 3.0, 4.0],  # terminal: placeholder
            ]
        )
        target = torch.tensor(
            [
                [100.0, 200.0, 300.0, 400.0],
                [8.0, 9.0, 10.0, 11.0],
                [5.0, 6.0, 7.0, 8.0],
            ]
        )
        rewards = torch.tensor([3.0, 2.0, 6.0])
        done = torch.tensor([True, False, True])
        mask = _mask(
            [
                [False, False, False, False],
                [True, True, True, True],
                [False, False, False, False],
            ]
        )
        y, a_star = double_dqn_target(online, target, rewards, done, mask, gamma=1.0)
        torch.testing.assert_close(y, torch.tensor([3.0, 12.0, 6.0]))
        self.assertEqual(a_star.tolist(), [0, 2, 0])

    def test_illegal_actions_are_masked_in_online_argmax(self):
        # online would pick illegal action 0 (Q=100) without masking
        online = torch.tensor([[100.0, 2.0, 0.0, 0.0]])
        target = torch.tensor([[1000.0, 5.0, 7.0, 9.0]])
        y, a_star = double_dqn_target(
            online,
            target,
            torch.tensor([1.0]),
            torch.tensor([False]),
            _mask([[False, True, True, True]]),
            gamma=1.0,
        )
        self.assertEqual(a_star.tolist(), [1])
        torch.testing.assert_close(y, torch.tensor([6.0]))  # 1 + target[1]=5
        self.assertNotAlmostEqual(y.item(), 1001.0)

    def test_per_row_legal_masks(self):
        online = torch.tensor([[100.0, 2.0, 0.0, 0.0], [1.0, 100.0, 3.0, 4.0]])
        target = torch.tensor([[1000.0, 5.0, 7.0, 9.0], [8.0, 500.0, 6.0, 7.0]])
        mask = _mask([[False, True, True, True], [True, False, True, True]])
        y, a_star = double_dqn_target(
            online, target, torch.tensor([1.0, 0.0]), torch.tensor([False, False]), mask
        )
        # row0 legal {1,2,3}: online max is action 1 (Q=2); row1 legal {0,2,3}:
        # online max is action 3 (Q=4) -> target[3] = 7
        self.assertEqual(a_star.tolist(), [1, 3])
        torch.testing.assert_close(y, torch.tensor([6.0, 7.0]))

    def test_only_legal_actions_compete_even_when_their_q_is_lower(self):
        online = torch.tensor([[0.0, 100.0, 100.0, 100.0]])
        target = torch.tensor([[5.0, 1.0, 2.0, 3.0]])
        y, a_star = double_dqn_target(
            online,
            target,
            torch.tensor([0.0]),
            torch.tensor([False]),
            _mask([[True, False, False, False]]),
        )
        self.assertEqual(a_star.tolist(), [0])
        torch.testing.assert_close(y, torch.tensor([5.0]))

    def test_single_legal_action_row_is_selected(self):
        online = torch.tensor([[0.0, 0.0, 0.0, 5.0]])
        target = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        y, a_star = double_dqn_target(
            online,
            target,
            torch.tensor([1.0]),
            torch.tensor([False]),
            _mask([[False, False, False, True]]),
        )
        self.assertEqual(a_star.tolist(), [3])
        torch.testing.assert_close(y, torch.tensor([5.0]))

    def test_nonterminal_all_false_next_mask_raises_environment_consistency_error(self):
        online = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
        target = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
        rewards = torch.tensor([1.0, 1.0])
        done = torch.tensor([False, False])
        mask = _mask([[True, False, False, False], [False, False, False, False]])
        with self.assertRaisesRegex(ValueError, "consistency"):
            double_dqn_target(online, target, rewards, done, mask)
        # same check through the loss helper
        with self.assertRaisesRegex(ValueError, "consistency"):
            double_dqn_loss(
                torch.zeros(2), online, target, rewards, done, mask
            )
        # and directly through the validator
        with self.assertRaisesRegex(ValueError, "consistency"):
            validate_next_legal_mask(mask, done)

    def test_validate_next_legal_mask(self):
        # terminal rows may have an all-false mask
        validate_next_legal_mask(
            _mask([[False, False, False, False], [True, False, False, False], [False, True, False, True]]),
            torch.tensor([True, False, False]),
        )
        # numeric 0/1 masks are accepted
        validate_next_legal_mask(
            torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]]),
            torch.tensor([True, False]),
        )
        # all terminal, all-false masks: no error
        validate_next_legal_mask(
            _mask([[False] * 4, [False] * 4]),
            torch.tensor([True, True]),
        )
        # non-terminal with zero legal actions raises
        with self.assertRaisesRegex(ValueError, "consistency"):
            validate_next_legal_mask(
                _mask([[True, True, True, True], [False] * 4]),
                torch.tensor([False, False]),
            )
        # malformed masks / mismatched batch sizes raise ValueError
        with self.assertRaises(ValueError):
            validate_next_legal_mask(torch.zeros(2, 3, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
        with self.assertRaises(ValueError):
            validate_next_legal_mask(torch.zeros(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            validate_next_legal_mask(torch.ones(2, 4, dtype=torch.bool), torch.zeros(3, dtype=torch.bool))

    def test_q_shape_validation(self):
        good = torch.zeros(2, 4)
        with self.assertRaises(ValueError):
            double_dqn_target(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2), torch.zeros(2, dtype=torch.bool), torch.ones(2, 4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            double_dqn_target(good, torch.zeros(2, 5), torch.zeros(2), torch.zeros(2, dtype=torch.bool), torch.ones(2, 4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            double_dqn_target(good, good, torch.zeros(3), torch.zeros(2, dtype=torch.bool), torch.ones(2, 4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            double_dqn_target(good, good, torch.zeros(2), torch.zeros(3, dtype=torch.bool), torch.ones(2, 4, dtype=torch.bool))

    def test_no_grad_and_detached_outputs(self):
        online = torch.tensor([[0.0, 5.0, 0.0, 0.0], [1.0, 1.0, 1.0, 9.0]], requires_grad=True)
        target = torch.tensor([[10.0, 1.0, 2.0, 3.0], [8.0, 7.0, 6.0, 5.0]], requires_grad=True)
        rewards = torch.tensor([2.0, 4.0], requires_grad=True)
        done = torch.tensor([False, False])
        mask = _mask([[True] * 4] * 2)
        online_before = online.detach().clone()
        target_before = target.detach().clone()
        rewards_before = rewards.detach().clone()
        y, a_star = double_dqn_target(online, target, rewards, done, mask)
        self.assertFalse(y.requires_grad)
        self.assertIsNone(y.grad_fn)
        self.assertFalse(a_star.requires_grad)
        self.assertIsNone(a_star.grad_fn)
        self.assertIsNone(online.grad)
        self.assertIsNone(target.grad)
        self.assertIsNone(rewards.grad)
        with self.assertRaises(RuntimeError):
            y.sum().backward()
        self.assertIsNone(online.grad)
        self.assertIsNone(target.grad)
        self.assertIsNone(rewards.grad)
        # inputs are not modified in place
        self.assertTrue(torch.equal(online.detach(), online_before))
        self.assertTrue(torch.equal(target.detach(), target_before))
        self.assertTrue(torch.equal(rewards.detach(), rewards_before))
        torch.testing.assert_close(y, torch.tensor([3.0, 9.0]))


class TestDoubleDQNLoss(unittest.TestCase):
    def test_loss_value_matches_mean_squared_error(self):
        q_sa = torch.tensor([1.0, 2.0, 3.0])
        online = torch.tensor([[0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 9.0], [3.0, 2.0, 1.0, 0.0]])
        target = torch.tensor([[10.0, 1.0, 2.0, 3.0], [8.0, 7.0, 6.0, 5.0], [0.0, 4.0, 2.0, 1.0]])
        rewards = torch.tensor([2.0, 4.0, 6.0])
        done = torch.tensor([False, False, False])
        mask = _mask([[True] * 4] * 3)
        loss = double_dqn_loss(q_sa, online, target, rewards, done, mask, gamma=1.0)
        # y = [3, 9, 6] -> mean((1-3)^2, (2-9)^2, (3-6)^2) = (4+49+9)/3
        expected = torch.tensor((4.0 + 49.0 + 9.0) / 3.0)
        torch.testing.assert_close(loss, expected)
        self.assertEqual(loss.ndim, 0)

    def test_terminal_loss_uses_reward_only(self):
        q_sa = torch.tensor([5.0])
        online = torch.tensor([[9.0, 8.0, 7.0, 6.0]])
        target = torch.tensor([[100.0, 200.0, 300.0, 400.0]])
        loss = double_dqn_loss(
            q_sa,
            online,
            target,
            torch.tensor([7.0]),
            torch.tensor([True]),
            _mask([[False, False, False, False]]),
            gamma=0.99,
        )
        # y = 7 -> (5-7)^2 = 4
        self.assertAlmostEqual(loss.item(), 4.0, places=7)

    def test_discount_applied_in_loss(self):
        q_sa = torch.tensor([1.0])
        online = torch.tensor([[0.0, 5.0, 0.0, 0.0]])
        target = torch.tensor([[10.0, 1.0, 2.0, 3.0]])
        loss = double_dqn_loss(
            q_sa,
            online,
            target,
            torch.tensor([2.0]),
            torch.tensor([False]),
            _mask([[True, True, True, True]]),
            gamma=0.5,
        )
        # y = 2 + 0.5*1 = 2.5 -> (1-2.5)^2 = 2.25
        self.assertAlmostEqual(loss.item(), 2.25, places=7)

    def test_gradient_flows_only_to_q_sa(self):
        q_sa = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        online = torch.tensor([[0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 9.0], [3.0, 2.0, 1.0, 0.0]], requires_grad=True)
        target = torch.tensor([[10.0, 1.0, 2.0, 3.0], [8.0, 7.0, 6.0, 5.0], [0.0, 4.0, 2.0, 1.0]], requires_grad=True)
        rewards = torch.tensor([2.0, 4.0, 6.0], requires_grad=True)
        loss = double_dqn_loss(
            q_sa,
            online,
            target,
            rewards,
            torch.tensor([False, False, False]),
            _mask([[True] * 4] * 3),
        )
        loss.backward()
        self.assertIsNotNone(q_sa.grad)
        self.assertIsNone(online.grad)
        self.assertIsNone(target.grad)
        self.assertIsNone(rewards.grad)
        y = torch.tensor([3.0, 9.0, 6.0])
        torch.testing.assert_close(q_sa.grad, 2.0 * (torch.tensor([1.0, 2.0, 3.0]) - y) / 3.0)

    def test_loss_accepts_column_q_sa(self):
        q_sa = torch.tensor([[1.0], [2.0], [3.0]])
        online = torch.tensor([[0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 9.0], [3.0, 2.0, 1.0, 0.0]])
        target = torch.tensor([[10.0, 1.0, 2.0, 3.0], [8.0, 7.0, 6.0, 5.0], [0.0, 4.0, 2.0, 1.0]])
        loss = double_dqn_loss(
            q_sa,
            online,
            target,
            torch.tensor([2.0, 4.0, 6.0]),
            torch.tensor([False, False, False]),
            _mask([[True] * 4] * 3),
        )
        self.assertAlmostEqual(loss.item(), 62.0 / 3.0, delta=2e-5)

    def test_loss_shape_mismatch_raises(self):
        online = torch.zeros(3, 4)
        target = torch.zeros(3, 4)
        rewards = torch.zeros(3)
        done = torch.zeros(3, dtype=torch.bool)
        mask = torch.ones(3, 4, dtype=torch.bool)
        with self.assertRaises(ValueError):
            double_dqn_loss(torch.zeros(2), online, target, rewards, done, mask)
        with self.assertRaises(ValueError):
            double_dqn_loss(torch.zeros(2, 2), online, target, rewards, done, mask)


class TestEpsilonSchedule(unittest.TestCase):
    def test_default_endpoints(self):
        self.assertEqual(epsilon_for_env_steps(0), 1.0)
        self.assertAlmostEqual(epsilon_for_env_steps(1_000_000), 0.1, places=12)
        self.assertAlmostEqual(epsilon_for_env_steps(1_000_001), 0.1, places=12)
        self.assertAlmostEqual(epsilon_for_env_steps(10_000_000), 0.1, places=12)
        self.assertEqual(epsilon_for_env_steps(-5), 1.0)  # clamped
        self.assertIsInstance(epsilon_for_env_steps(0), float)

    def test_midpoint_and_quarters(self):
        self.assertAlmostEqual(epsilon_for_env_steps(500_000), 0.55, places=12)
        self.assertAlmostEqual(epsilon_for_env_steps(250_000), 0.775, places=12)
        self.assertAlmostEqual(epsilon_for_env_steps(750_000), 0.325, places=12)
        self.assertAlmostEqual(epsilon_for_env_steps(100_000), 0.91, places=12)
        self.assertAlmostEqual(
            epsilon_for_env_steps(999_999), 0.1 + 0.9e-6, places=12
        )

    def test_monotonic_non_increasing(self):
        steps = [0, 1, 10, 100, 1_000, 10_000, 100_000, 250_000, 500_000, 750_000, 999_999, 1_000_000, 1_000_001, 5_000_000]
        values = [epsilon_for_env_steps(s) for s in steps]
        for earlier, later, step_lo, step_hi in zip(values, values[1:], steps, steps[1:]):
            self.assertLessEqual(later, earlier + 1e-15)
            if step_hi <= 1_000_000 and step_lo < step_hi:
                self.assertLess(later, earlier)
        self.assertEqual(values[0], 1.0)
        self.assertAlmostEqual(values[-1], 0.1, places=12)
        self.assertTrue(all(0.1 - 1e-12 <= v <= 1.0 + 1e-12 for v in values))

    def test_custom_start_end_and_decay(self):
        self.assertAlmostEqual(
            epsilon_for_env_steps(0, epsilon_start=0.5, epsilon_end=0.0, decay_env_steps=100), 0.5
        )
        self.assertAlmostEqual(
            epsilon_for_env_steps(50, epsilon_start=0.5, epsilon_end=0.0, decay_env_steps=100), 0.25
        )
        self.assertAlmostEqual(
            epsilon_for_env_steps(100, epsilon_start=0.5, epsilon_end=0.0, decay_env_steps=100), 0.0
        )
        self.assertAlmostEqual(
            epsilon_for_env_steps(500, epsilon_start=0.5, epsilon_end=0.0, decay_env_steps=100), 0.0
        )
        # non-positive decay means "already finished" -> epsilon_end
        self.assertAlmostEqual(
            epsilon_for_env_steps(10, epsilon_start=0.8, epsilon_end=0.05, decay_env_steps=0), 0.05
        )

    def test_defaults_are_the_published_schedule(self):
        params = inspect.signature(epsilon_for_env_steps).parameters
        self.assertEqual(params["epsilon_start"].default, 1.0)
        self.assertEqual(params["epsilon_end"].default, 0.1)
        self.assertEqual(params["decay_env_steps"].default, 1_000_000)


if __name__ == "__main__":
    unittest.main()
