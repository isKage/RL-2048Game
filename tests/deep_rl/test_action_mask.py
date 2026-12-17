"""Action masking, tie-breaking and agent selection tests.

Covers ``src.deep_rl.agents.common`` (validate/mask/tie-break), the greedy
FC-CNN Double DQN agent and the greedy 1-ply FC-CNN TD-afterstate agent.
Agents are built from *randomly initialised* small FC-CNN networks (no
checkpoint needed); ground truth for Q values is the agent's own masked
argmax, and afterstate rewards/scores are cross-checked against GAME rules.
"""

from __future__ import annotations

import random
import sys
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from GAME.game2048 import Game2048
from src.deep_rl.agents import (
    FCCNNDoubleDQNAgent,
    FCCNNTDAfterstateAgent,
    masked_argmax_scores,
    select_best_action,
    stable_board_seed,
    validate_legal_actions,
)
from src.deep_rl.encoding import encode_exponents_batch
from src.deep_rl.interfaces import BoardObservation, PlayerPort
from src.deep_rl.models import FCCNNGlobal
from src.deep_rl.rng import splitmix64_next, u64, uniform_unit_float

# Small valid FC-CNN variant: keeps the 384->32->128 embedding (needed for the
# fixed 24-channel CNN input) but shrinks conv/dense widths so CPU tests are
# fast.  Agent selection logic is independent of the layer widths.
SMALL_MODEL_KWARGS = {
    "global_fc_dims": (32, 128),
    "conv_channels": (8, 16),
    "dense_dims": (32, 16),
}


def _obs(exps):
    return BoardObservation(tuple(tuple(int(v) for v in row) for row in exps))


def _legal_actions(board: BoardObservation) -> list[int]:
    return [int(a) for a in board.to_game_board().legal_actions()]


@lru_cache(maxsize=None)
def _sample_boards() -> tuple[BoardObservation, ...]:
    """A deterministic mix of reachable boards and random exponent boards."""
    rng = random.Random(20261216)
    boards: list[BoardObservation] = []
    # boards reached by random play in the reference GAME engine
    for game_seed in range(10):
        game = Game2048(seed=game_seed)
        for step in range(30):
            legal = [int(a) for a in game.legal_actions()]
            if not legal:
                break
            game.move(rng.choice(legal))
            if step in (4, 9, 14, 19, 24, 29):
                boards.append(BoardObservation.from_game_board(game.board))
    # arbitrary valid exponent boards (mostly non-terminal, 2-4 legal actions)
    for _ in range(20):
        exps = [
            [rng.choice([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8]) for _ in range(4)]
            for _ in range(4)
        ]
        boards.append(_obs(exps))
    seen = set()
    unique = []
    for board in boards:
        if board.exponents not in seen:
            seen.add(board.exponents)
            unique.append(board)
    return tuple(unique)


def _reference_epsilon_choice(agent, q, board, legal, epsilon, policy_state, tie_state):
    """Pure-Python reference for FCCNNDoubleDQNAgent.select_action_with_tie_state."""
    actions = validate_legal_actions(legal)
    new_policy = policy_state
    if epsilon > 0.0:
        state = u64(policy_state if policy_state is not None else stable_board_seed(board))
        state, rnd = splitmix64_next(state)
        new_policy = state if policy_state is not None else None
        if uniform_unit_float(rnd) < float(epsilon):
            state, rnd2 = splitmix64_next(state)
            new_policy = state if policy_state is not None else None
            return int(actions[rnd2 % len(actions)]), new_policy, tie_state
    scores = [float(q[a]) for a in actions]
    action, new_tie = select_best_action(
        scores, actions, tie_state=tie_state, fallback_seed=stable_board_seed(board)
    )
    return int(action), new_policy, new_tie


class TestValidateLegalActions(unittest.TestCase):
    def test_valid_lists(self):
        cases = [
            ([0], [0]),
            ([0, 1, 2, 3], [0, 1, 2, 3]),
            ([3, 1], [3, 1]),
            ((2, 0), [2, 0]),
            ([np.int64(1), 2], [1, 2]),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                result = validate_legal_actions(raw)
                self.assertEqual(result, expected)
                self.assertIsInstance(result, list)
                self.assertTrue(all(isinstance(a, int) for a in result))
        raw = [0, 1, 2, 3]
        snapshot = list(raw)
        validate_legal_actions(raw)
        self.assertEqual(raw, snapshot)  # input not mutated

    def test_empty_raises(self):
        for empty in ([], (), (a for a in ())):
            with self.subTest(empty=empty):
                with self.assertRaises(ValueError):
                    validate_legal_actions(empty)

    def test_duplicates_raise(self):
        for dup in ([0, 0], [1, 2, 1], [3, 3, 3], [0, 1, 2, 3, 2]):
            with self.subTest(dup=dup):
                with self.assertRaises(ValueError):
                    validate_legal_actions(dup)

    def test_out_of_range_raises(self):
        for bad in ([-1], [4], [0, 5], [10], [2, -3], [-1, -1, 2]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_legal_actions(bad)

    def test_non_int_acceptance_rules(self):
        # implementation converts with int(a) then range-checks; document it
        self.assertEqual(validate_legal_actions(["1", 2]), [1, 2])
        self.assertEqual(validate_legal_actions([2.9, np.int64(3)]), [2, 3])
        self.assertEqual(validate_legal_actions([True]), [1])
        # values that cannot be converted, or convert outside 0..3, are rejected
        for bad in (["up"], [None], [object()], [[1]], [4.5], ["4"], [float("nan")]):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    validate_legal_actions(bad)


class TestSelectBestAction(unittest.TestCase):
    def test_unique_max_returns_it_without_advancing_tie_state(self):
        action, tie_state = select_best_action([0.1, 2.0, 0.5], [0, 1, 2], tie_state=12345)
        self.assertEqual(action, 1)
        self.assertEqual(tie_state, 12345)
        action, tie_state = select_best_action([-9.0, -2.0, -5.0], [3, 0, 2], tie_state=7)
        self.assertEqual(action, 0)
        self.assertEqual(tie_state, 7)
        action, tie_state = select_best_action([5.0], [3], tie_state=None, fallback_seed=7)
        self.assertEqual(action, 3)
        self.assertIsNone(tie_state)
        action, tie_state = select_best_action([1.0, 1.0], [2, 0], tie_state=None)
        self.assertIn(action, (0, 2))
        self.assertIsNone(tie_state)
        self.assertIs(type(action), int)

    def test_ties_are_not_biased_to_a_fixed_direction_with_fallback_seed(self):
        legal = [0, 1, 2, 3]
        scores = [1.0, 1.0, 1.0, 1.0]
        chosen = [
            select_best_action(scores, legal, fallback_seed=seed)[0]
            for seed in range(256)
        ]
        self.assertEqual(set(chosen), {0, 1, 2, 3})
        for action in legal:
            count = chosen.count(action)
            self.assertGreater(count, 20, msg=f"action {action} chosen only {count}/256")
            self.assertLess(count, 120, msg=f"action {action} chosen {count}/256")
        # deterministic for a fixed seed
        self.assertEqual(
            select_best_action(scores, legal, fallback_seed=42),
            select_best_action(scores, legal, fallback_seed=42),
        )

    def test_only_tied_actions_compete(self):
        # legal actions deliberately not sorted: [3, 1, 2, 0]
        legal = [3, 1, 2, 0]
        scores = [1.0, 3.0, 3.0, 1.0]
        chosen = {
            select_best_action(scores, legal, fallback_seed=seed)[0]
            for seed in range(128)
        }
        self.assertEqual(chosen, {1, 2})
        # tie over a subset of legal actions
        chosen = {
            select_best_action([2.0, 2.0, 2.0], [1, 2, 3], fallback_seed=seed)[0]
            for seed in range(128)
        }
        self.assertEqual(chosen, {1, 2, 3})
        # a tie in scores of illegal actions must not matter
        chosen = {
            select_best_action([9.0, 1.0, 1.0], [0, 2, 3], fallback_seed=seed)[0]
            for seed in range(16)
        }
        self.assertEqual(chosen, {0})

    def test_tie_state_stream_advances_only_on_ties(self):
        # unique maximum: state untouched
        action, after = select_best_action([0.0, 5.0, 1.0], [0, 1, 2], tie_state=999)
        self.assertEqual(action, 1)
        self.assertEqual(after, 999)
        # tie: state advances exactly as SplitMix64 and selects among tied
        state = 999
        tied_index = None
        for _ in range(200):
            before = state
            action, state = select_best_action(
                [1.0, 1.0, 1.0, 1.0], [0, 1, 2, 3], tie_state=before
            )
            next_state, rnd = splitmix64_next(before)
            self.assertEqual(state, next_state)
            self.assertEqual(action, [0, 1, 2, 3][rnd % 4])
            self.assertNotEqual(state, before)
            tied_index = action
        self.assertIsNotNone(tied_index)

    def test_tie_state_sequence_is_deterministic_and_balanced(self):
        legal = [0, 1, 2, 3]
        scores = [2.0, 2.0, 2.0, 2.0]
        state = 0
        first_run = []
        for _ in range(256):
            action, state = select_best_action(scores, legal, tie_state=state)
            first_run.append((action, state))
        state = 0
        second_run = []
        for _ in range(256):
            action, state = select_best_action(scores, legal, tie_state=state)
            second_run.append((action, state))
        self.assertEqual(first_run, second_run)
        counts = {a: sum(1 for action, _ in first_run if action == a) for a in legal}
        self.assertEqual(set(counts), set(legal))
        for action, count in counts.items():
            self.assertGreater(count, 25, msg=f"action {action}: {count}/256")
            self.assertLess(count, 115, msg=f"action {action}: {count}/256")

    def test_tie_with_tie_state_returns_advanced_state(self):
        action, new_state = select_best_action([1.0, 1.0], [1, 3], tie_state=None)
        self.assertIsNone(new_state)
        self.assertIn(action, (1, 3))
        expected_state, rnd = splitmix64_next(0)
        action, new_state = select_best_action(
            [1.0, 1.0], [1, 3], tie_state=0, fallback_seed=999
        )
        self.assertEqual(new_state, expected_state)
        self.assertEqual(action, [1, 3][rnd % 2])

    def test_errors(self):
        with self.assertRaises(ValueError):
            select_best_action([1.0, 2.0], [0])
        with self.assertRaises(ValueError):
            select_best_action([], [])
        with self.assertRaises(ValueError):
            select_best_action([1.0, 2.0], [0, 0])
        with self.assertRaises(ValueError):
            select_best_action([1.0, 2.0], [0, 4])
        with self.assertRaises(ValueError):
            select_best_action([1.0, 2.0], [-1, 0])

    def test_masked_argmax_scores(self):
        q = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(masked_argmax_scores(q, [1, 3]), [20.0, 40.0])
        self.assertEqual(masked_argmax_scores(q, [0]), [10.0])
        self.assertEqual(masked_argmax_scores(q, [3, 0, 2]), [40.0, 10.0, 30.0])
        self.assertTrue(all(isinstance(v, float) for v in masked_argmax_scores(q, [1, 2])))

    def test_stable_board_seed(self):
        boards = _sample_boards()
        seeds = [stable_board_seed(board) for board in boards]
        self.assertTrue(all(isinstance(s, int) and 0 <= s < (1 << 64) for s in seeds))
        self.assertEqual(seeds, [stable_board_seed(board) for board in boards])
        self.assertEqual(stable_board_seed(boards[0]), stable_board_seed(_obs(boards[0].exponents)))
        self.assertGreater(len(set(seeds)), 1)


class TestDoubleDQNAgentSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(20261216)
        cls.agent = FCCNNDoubleDQNAgent(model_kwargs=SMALL_MODEL_KWARGS)
        cls.boards = _sample_boards()
        cls.legal = [_legal_actions(board) for board in cls.boards]
        cls.q = cls.agent.q_values_observations(list(cls.boards))

    def _nonempty_indices(self, min_legal=1):
        return [i for i, legal in enumerate(self.legal) if len(legal) >= min_legal]

    def test_q_values_paths_agree(self):
        self.assertEqual(self.q.shape, (len(self.boards), 4))
        self.assertEqual(self.q.dtype, np.float64)
        self.assertTrue(np.isfinite(self.q).all())
        exps = np.stack([board.to_numpy() for board in self.boards], axis=0)
        q_exps = self.agent.q_values_exponents(exps)
        self.assertEqual(q_exps.shape, self.q.shape)
        np.testing.assert_allclose(q_exps, self.q, rtol=0, atol=1e-6)
        single = self.agent.q_values_observations([self.boards[0]])
        self.assertEqual(single.shape, (1, 4))
        np.testing.assert_allclose(single[0], self.q[0], rtol=0, atol=1e-6)
        self.assertEqual(self.agent.q_values_observations([]).shape, (0, 4))
        # the Q row is produced by exactly the encoded network input
        value, position = encode_exponents_batch(exps[:2])
        with torch.no_grad():
            raw = self.agent.online(torch.from_numpy(value), torch.from_numpy(position))
        np.testing.assert_allclose(raw.numpy(), self.q[:2], rtol=0, atol=1e-6)

    def test_greedy_masked_argmax_and_illegal_actions_never_selected(self):
        checked = 0
        for idx in self._nonempty_indices(min_legal=1):
            board = self.boards[idx]
            legal = list(self.legal[idx])
            q = self.q[idx]
            subsets = [list(legal), list(reversed(legal))]
            subsets.extend([[a] for a in legal])
            if len(legal) >= 2:
                subsets.append(legal[:2])
                subsets.append(legal[-2:])
                best_value = max(float(q[a]) for a in legal)
                without_best = [a for a in legal if float(q[a]) < best_value]
                if without_best:
                    subsets.append(without_best)
            seen_subsets = set()
            for subset in subsets:
                key = tuple(subset)
                if key in seen_subsets:
                    continue
                seen_subsets.add(key)
                scores = [float(q[a]) for a in subset]
                tie_state = 424242
                policy_state = 987654321
                expected_action, expected_tie = select_best_action(
                    scores, subset, tie_state=tie_state
                )
                action, new_policy, new_tie = self.agent.select_action_with_tie_state(
                    board,
                    subset,
                    epsilon=0.0,
                    policy_state=policy_state,
                    tie_state=tie_state,
                )
                self.assertIs(type(action), int)
                self.assertEqual(action, expected_action, msg=(idx, subset))
                self.assertIn(action, subset)
                for illegal in set(range(4)) - set(subset):
                    self.assertNotEqual(action, illegal)
                best_q = max(scores)
                self.assertEqual(float(q[action]), best_q, msg=(idx, subset))
                self.assertEqual(new_policy, policy_state)  # epsilon=0: no draw
                self.assertEqual(new_tie, expected_tie)
                if len(subset) == 1:
                    self.assertEqual(action, subset[0])
                    self.assertEqual(new_tie, tie_state)

                # stateless greedy PlayerPort path (fallback tie seed = board)
                expected_plain, _ = select_best_action(
                    scores, subset, fallback_seed=stable_board_seed(board)
                )
                plain = self.agent.select_action(board, subset)
                self.assertIs(type(plain), int)
                self.assertEqual(plain, expected_plain, msg=(idx, subset))
                self.assertIn(plain, subset)
                self.assertEqual(plain, self.agent.select_action(board, subset))
                checked += 1
        self.assertGreater(checked, 50)

    def test_epsilon_zero_does_not_consume_policy_state(self):
        board = self.boards[self._nonempty_indices(min_legal=1)[0]]
        legal = list(self.legal[self.boards.index(board)])
        for policy_state in (0, 1, 123456789, 2**64 - 1, None):
            with self.subTest(policy_state=policy_state):
                action, new_policy, new_tie = self.agent.select_action_with_tie_state(
                    board,
                    legal,
                    epsilon=0.0,
                    policy_state=policy_state,
                    tie_state=555,
                )
                self.assertEqual(new_policy, policy_state)
                self.assertIn(action, legal)
                # repeated greedy calls return the same action
                action2, new_policy2, new_tie2 = self.agent.select_action_with_tie_state(
                    board,
                    legal,
                    epsilon=0.0,
                    policy_state=policy_state,
                    tie_state=555,
                )
                self.assertEqual((action, new_policy, new_tie), (action2, new_policy2, new_tie2))

    def test_epsilon_one_always_legal_and_uses_seeded_exploration(self):
        # choose a board with all four legal actions if possible
        idx = next(i for i, legal in enumerate(self.legal) if len(legal) == 4)
        board = self.boards[idx]
        legal = list(self.legal[idx])
        chosen = []
        for seed in range(96):
            ns, rnd = splitmix64_next(seed)
            self.assertLess(uniform_unit_float(rnd), 1.0)
            ns2, rnd2 = splitmix64_next(ns)
            expected = legal[rnd2 % len(legal)]
            action, new_policy, new_tie = self.agent.select_action_with_tie_state(
                board, legal, epsilon=1.0, policy_state=seed, tie_state=777
            )
            self.assertEqual(action, expected)
            self.assertIs(type(action), int)
            self.assertIn(action, legal)
            self.assertEqual(new_policy, ns2)
            self.assertNotEqual(new_policy, seed)
            self.assertEqual(new_tie, 777)  # exploration never touches tie state
            chosen.append(action)
        self.assertEqual(set(chosen), set(legal))  # explores all actions
        greedy_action, _, _ = self.agent.select_action_with_tie_state(
            board, legal, epsilon=0.0, tie_state=777
        )
        self.assertTrue(any(a != greedy_action for a in chosen))
        # deterministic replay
        first = self.agent.select_action_with_tie_state(
            board, legal, epsilon=1.0, policy_state=5, tie_state=777
        )
        second = self.agent.select_action_with_tie_state(
            board, legal, epsilon=1.0, policy_state=5, tie_state=777
        )
        self.assertEqual(first, second)

    def test_epsilon_one_returns_legal_on_many_boards_and_subsets(self):
        for idx in self._nonempty_indices(min_legal=1)[:16]:
            board = self.boards[idx]
            legal = list(self.legal[idx])
            subsets = [legal, [legal[0]], legal[:2], legal[-2:]]
            for subset in subsets:
                for seed in (0, 1, 2, 7, 42, 999):
                    action, new_policy, new_tie = self.agent.select_action_with_tie_state(
                        board, subset, epsilon=1.0, policy_state=seed, tie_state=11
                    )
                    self.assertIn(action, subset)
                    after_first, _ = splitmix64_next(seed)
                    after_second, _ = splitmix64_next(after_first)
                    self.assertEqual(new_policy, after_second)
                    self.assertEqual(new_tie, 11)

    def test_epsilon_one_without_policy_state_uses_board_seed(self):
        idx = next(i for i, legal in enumerate(self.legal) if len(legal) == 4)
        board = self.boards[idx]
        legal = list(self.legal[idx])
        state, rnd = splitmix64_next(stable_board_seed(board))
        state, rnd2 = splitmix64_next(state)
        expected = legal[rnd2 % len(legal)]
        action, new_policy, new_tie = self.agent.select_action_with_tie_state(
            board, legal, epsilon=1.0, policy_state=None, tie_state=3
        )
        self.assertEqual(action, expected)
        self.assertIn(action, legal)
        self.assertIsNone(new_policy)
        self.assertEqual(new_tie, 3)
        # deterministic per board, and different boards need not agree
        self.assertEqual(
            (action, new_policy, new_tie),
            self.agent.select_action_with_tie_state(
                board, legal, epsilon=1.0, policy_state=None, tie_state=3
            ),
        )
        actions = set()
        for i in self._nonempty_indices(min_legal=4)[:20]:
            a, p, _ = self.agent.select_action_with_tie_state(
                self.boards[i], list(self.legal[i]), epsilon=1.0, policy_state=None, tie_state=0
            )
            self.assertIsNone(p)
            self.assertIn(a, self.legal[i])
            actions.add(a)
        self.assertGreater(len(actions), 1)

    def test_partial_epsilon_matches_reference_for_both_branches(self):
        idx = next(i for i, legal in enumerate(self.legal) if len(legal) == 4)
        board = self.boards[idx]
        legal = list(self.legal[idx])
        q = self.q[idx]
        explore_seen = False
        greedy_seen = False
        for epsilon in (0.25, 0.5, 0.75):
            for seed in range(24):
                tie_state = 321
                expected = _reference_epsilon_choice(
                    self.agent, q, board, legal, epsilon, seed, tie_state
                )
                got = self.agent.select_action_with_tie_state(
                    board, legal, epsilon=epsilon, policy_state=seed, tie_state=tie_state
                )
                self.assertEqual(got, expected, msg=(epsilon, seed))
                self.assertIn(got[0], legal)
                self.assertNotEqual(got[1], seed)
                # determine which branch the reference took
                _, rnd = splitmix64_next(seed)
                if uniform_unit_float(rnd) < epsilon:
                    explore_seen = True
                    self.assertEqual(got[2], tie_state)
                else:
                    greedy_seen = True
                # deterministic replay
                self.assertEqual(
                    got,
                    self.agent.select_action_with_tie_state(
                        board, legal, epsilon=epsilon, policy_state=seed, tie_state=tie_state
                    ),
                )
        self.assertTrue(explore_seen)
        self.assertTrue(greedy_seen)
        # without an explicit policy state the board seed is derived per board
        expected = _reference_epsilon_choice(
            self.agent, q, board, legal, 0.5, None, 321
        )
        got = self.agent.select_action_with_tie_state(
            board, legal, epsilon=0.5, policy_state=None, tie_state=321
        )
        self.assertEqual(got, expected)
        self.assertIsNone(got[1])

    def test_constructor_guards_and_player_port(self):
        self.assertIsInstance(self.agent, PlayerPort)
        self.assertEqual(self.agent.online.output_dim, 4)
        self.assertFalse(self.agent.online.training)
        self.assertIsNone(self.agent.target)
        with self.assertRaises(ValueError):
            FCCNNDoubleDQNAgent(model=FCCNNGlobal(1, **SMALL_MODEL_KWARGS))
        with self.assertRaises(ValueError):
            FCCNNDoubleDQNAgent(
                model=FCCNNGlobal(4, **SMALL_MODEL_KWARGS),
                target_model=FCCNNGlobal(1, **SMALL_MODEL_KWARGS),
            )
        target = FCCNNGlobal(4, **SMALL_MODEL_KWARGS)
        agent = FCCNNDoubleDQNAgent(
            model=FCCNNGlobal(4, **SMALL_MODEL_KWARGS), target_model=target
        )
        self.assertIs(agent.target, target)
        self.assertFalse(agent.target.training)
        # default full-size agent construction works too
        torch.manual_seed(3)
        default_agent = FCCNNDoubleDQNAgent()
        self.assertEqual(default_agent.online.output_dim, 4)

    def test_invalid_legal_actions_raise(self):
        board = self.boards[0]
        for bad in ([], [0, 0], [4], [-1], ["up"]):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    self.agent.select_action(board, bad)
                with self.assertRaises((ValueError, TypeError)):
                    self.agent.select_action_with_tie_state(board, bad, epsilon=0.0)


class TestTDAfterstateAgentSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(555)
        cls.agent = FCCNNTDAfterstateAgent(model_kwargs=SMALL_MODEL_KWARGS)
        cls.boards = _sample_boards()
        cls.legal = [_legal_actions(board) for board in cls.boards]

    def _nonempty_indices(self, min_legal=1):
        return [i for i, legal in enumerate(self.legal) if len(legal) >= min_legal]

    def test_action_scores_are_afterstate_reward_plus_network_value(self):
        checked = 0
        for idx in self._nonempty_indices(min_legal=1)[:16]:
            board = self.boards[idx]
            legal = list(self.legal[idx])
            actions, scores, afters = self.agent.action_scores(board, legal)
            self.assertEqual(actions, legal)
            self.assertEqual(len(scores), len(legal))
            self.assertEqual(len(afters), len(legal))
            game_board = board.to_game_board()
            rewards = []
            for j, action in enumerate(actions):
                expected_after, expected_reward = game_board.afterstate(action)
                expected_obs = BoardObservation.from_game_board(expected_after)
                self.assertEqual(afters[j], expected_obs, msg=(idx, action))
                rewards.append(float(expected_reward))
            values = self.agent.evaluate_observations(afters)
            self.assertEqual(values.shape, (len(actions),))
            for j in range(len(actions)):
                self.assertIsInstance(scores[j], float)
                self.assertEqual(scores[j], rewards[j] + float(values[j]))
            checked += 1
        self.assertGreater(checked, 10)

    def test_reward_term_is_included_in_action_scores(self):
        # two adjacent 2-tiles: LEFT/RIGHT merge for reward 4, DOWN does not merge
        board = _obs([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        game_board = board.to_game_board()
        legal = _legal_actions(board)
        self.assertEqual(legal, [1, 2, 3])  # RIGHT, DOWN, LEFT
        actions, scores, afters = self.agent.action_scores(board, legal)
        self.assertEqual(actions, legal)
        rewards = [float(game_board.afterstate(a)[1]) for a in actions]
        self.assertEqual(rewards, [4.0, 0.0, 4.0])
        values = self.agent.evaluate_observations(afters)
        for j in range(len(actions)):
            self.assertEqual(scores[j], rewards[j] + float(values[j]))
            self.assertAlmostEqual(scores[j] - float(values[j]), rewards[j], places=12)

    def test_evaluate_exponent_grids_matches_observations(self):
        exps = np.stack([board.to_numpy() for board in self.boards[:8]], axis=0)
        from_grids = self.agent.evaluate_exponent_grids(exps)
        from_obs = self.agent.evaluate_observations(list(self.boards[:8]))
        self.assertEqual(from_grids.shape, (8,))
        np.testing.assert_allclose(from_grids, from_obs, rtol=0, atol=1e-6)
        single = self.agent.evaluate_exponent_grids(exps[0])
        self.assertEqual(single.shape, (1,))
        np.testing.assert_allclose(single[0], from_obs[0], rtol=0, atol=1e-6)
        self.assertEqual(self.agent.evaluate_observations([]).shape, (0,))

    def test_select_action_always_legal_and_matches_masked_argmax(self):
        checked = 0
        for idx in self._nonempty_indices(min_legal=1)[:18]:
            board = self.boards[idx]
            legal = list(self.legal[idx])
            _, full_scores, _ = self.agent.action_scores(board, legal)
            best_value = max(full_scores)
            subsets = [list(legal), list(reversed(legal))]
            subsets.extend([[a] for a in legal])
            if len(legal) >= 2:
                subsets.append(legal[:2])
                subsets.append(legal[-2:])
                without_best = [a for a, s in zip(legal, full_scores) if s != best_value]
                if without_best:
                    subsets.append(without_best)
            seen_subsets = set()
            for subset in subsets:
                key = tuple(subset)
                if key in seen_subsets:
                    continue
                seen_subsets.add(key)
                actions, scores, _ = self.agent.action_scores(board, subset)
                expected, expected_tie = select_best_action(
                    scores, actions, tie_state=31337
                )
                action, new_tie = self.agent.select_action_with_tie_state(
                    board, subset, tie_state=31337
                )
                self.assertIs(type(action), int)
                self.assertEqual(action, expected, msg=(idx, subset))
                self.assertEqual(new_tie, expected_tie)
                self.assertIn(action, subset)
                self.assertEqual(scores[actions.index(action)], max(scores))

                expected_plain, _ = select_best_action(
                    scores, actions, fallback_seed=stable_board_seed(board)
                )
                plain = self.agent.select_action(board, subset)
                self.assertIs(type(plain), int)
                self.assertEqual(plain, expected_plain, msg=(idx, subset))
                self.assertIn(plain, subset)
                self.assertEqual(plain, self.agent.select_action(board, subset))
                if len(subset) == 1:
                    self.assertEqual(action, subset[0])
                    self.assertEqual(new_tie, 31337)
                checked += 1
        self.assertGreater(checked, 50)

    def test_select_action_with_tie_state_replay_is_consistent(self):
        torch.manual_seed(556)
        clone = FCCNNTDAfterstateAgent(model=FCCNNGlobal(1, **SMALL_MODEL_KWARGS))
        clone.model.load_state_dict(self.agent.model.state_dict())
        clone.model.eval()
        for idx in self._nonempty_indices(min_legal=2)[:10]:
            board = self.boards[idx]
            legal = list(self.legal[idx])
            actions, scores, _ = self.agent.action_scores(board, legal)
            # replay from the same tie state yields the same (action, tie state)
            first = self.agent.select_action_with_tie_state(board, legal, tie_state=2026)
            second = self.agent.select_action_with_tie_state(board, legal, tie_state=2026)
            self.assertEqual(first, second)
            clone_result = clone.select_action_with_tie_state(board, legal, tie_state=2026)
            self.assertEqual(clone_result, first)
            # matches the pure selection helper
            expected, expected_tie = select_best_action(scores, actions, tie_state=2026)
            self.assertEqual(first, (expected, expected_tie))
            if scores.count(max(scores)) == 1:
                self.assertEqual(first[1], 2026)  # unique max: state not advanced
            # stateless select_action is deterministic and consistent with tie_state=None
            plain = self.agent.select_action(board, legal)
            expected_plain, _ = select_best_action(
                scores, actions, fallback_seed=stable_board_seed(board)
            )
            self.assertEqual(plain, expected_plain)
            self.assertEqual(plain, self.agent.select_action(board, legal))
            self.assertEqual(plain, clone.select_action(board, legal))
            self.assertEqual(
                (plain, None),
                self.agent.select_action_with_tie_state(board, legal, tie_state=None),
            )
            # a chain of tie states can be replayed from the same start
            state = 123456789
            chain_a, chain_b = [], []
            for _ in range(12):
                a1, state = self.agent.select_action_with_tie_state(board, legal, tie_state=state)
                chain_a.append((a1, state))
            state = 123456789
            for _ in range(12):
                a2, state = self.agent.select_action_with_tie_state(board, legal, tie_state=state)
                chain_b.append((a2, state))
            self.assertEqual(chain_a, chain_b)
            self.assertTrue(all(a in legal for a, _ in chain_a))

    def test_constructor_guards_and_player_port(self):
        self.assertIsInstance(self.agent, PlayerPort)
        self.assertEqual(self.agent.model.output_dim, 1)
        self.assertFalse(self.agent.model.training)
        with self.assertRaises(ValueError):
            FCCNNTDAfterstateAgent(model=FCCNNGlobal(4, **SMALL_MODEL_KWARGS))
        torch.manual_seed(4)
        default_agent = FCCNNTDAfterstateAgent()
        self.assertEqual(default_agent.model.output_dim, 1)
        self.assertEqual(len(default_agent.model.head.weight), 1)

    def test_invalid_legal_actions_raise(self):
        board = self.boards[0]
        for bad in ([], [0, 0], [4], [-1], ["up"]):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    self.agent.select_action(board, bad)
                with self.assertRaises((ValueError, TypeError)):
                    self.agent.action_scores(board, bad)


if __name__ == "__main__":
    unittest.main()
