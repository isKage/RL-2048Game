"""Tests for agents, reference TD learners, evaluation, logging and kernel parity."""

from __future__ import annotations

import contextlib
import io
import json
import random
import statistics
import sys
import tempfile
import unittest
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reproduce import config
from src.reproduce.agents import (
    ALGORITHM_BY_MODE,
    MODE_AFTERSTATE,
    MODE_BY_ALGORITHM,
    MODE_Q,
    MODE_STATE,
    MODES,
    STEP_RECORD_KEYS,
    Agent,
    EpisodeOutcome,
    NtupleAgent,
    QLearner,
    QValueFunctions,
    RandomAgent,
    TDAfterstateLearner,
    TDLearner,
    TDStateLearner,
    action_sort_key,
    action_values_for_mode,
    algorithm_for_mode,
    evaluate_afterstate_action,
    evaluate_q_action,
    greedy_action,
    mode_for_algorithm,
    normalize_mode,
    run_episode,
    tile_exponent,
)
from src.common.envs import Game2048Env, StepOutcome
from src.reproduce.models import NTupleNetwork, save_checkpoint
from src.reproduce.utils import (
    TRAIN_CSV_HEADER,
    EvalResult,
    TrainLogger,
    derive_game_seed,
    evaluate_agent,
    format_duration,
    load_json,
    play_one_game,
    read_training_csv,
    safe_name,
    save_json,
    timestamp,
)

try:
    from GAME.game2048 import Action, Board, Game2048
    from GAME.game2048 import possible_next_states as game_possible_next_states

    GAME_AVAILABLE = True
    GAME_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only when GAME is missing/broken
    GAME_AVAILABLE = False
    GAME_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    from src.reproduce.training import kernels
    from src.reproduce.training.tables import get_tables
    from src.reproduce.training.trainer import flat_from_weights, table_kwargs, zero_weights

    KERNELS_AVAILABLE = True
    KERNELS_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only if Lead's training package is absent/in flux
    KERNELS_AVAILABLE = False
    KERNELS_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

GAME_SKIP_REASON = f"GAME.game2048 is unavailable ({GAME_IMPORT_ERROR})"
KERNEL_SKIP_REASON = f"src.reproduce.training kernels or GAME are unavailable ({KERNELS_IMPORT_ERROR or GAME_IMPORT_ERROR})"

# --------------------------------------------------------------------------- #
# Scripted environments and spy value functions (no GAME dependency)
# --------------------------------------------------------------------------- #


def _key(exponents):
    """Hashable key of a board-like object or exponent grid."""
    if hasattr(exponents, "to_exponents"):
        exponents = exponents.to_exponents()
    array = np.asarray(exponents, dtype=int)
    if array.shape == (16,):
        array = array.reshape(4, 4)
    if array.shape != (4, 4):
        raise ValueError(f"not a board: shape {array.shape}")
    return tuple(int(value) for value in array.ravel())


def _map(*pairs):
    """Build a board-keyed mapping from alternating ``(board, value)`` arguments."""
    if len(pairs) % 2:
        raise ValueError("expected alternating board, value arguments")
    return {_key(pairs[index]): pairs[index + 1] for index in range(0, len(pairs), 2)}


class MockBoard:
    """Minimal board-like object used by the scripted environments."""

    def __init__(self, exponents, terminal=False):
        self._exponents = [list(row) for row in exponents]
        self._terminal = bool(terminal)
        self.afterstate_id = None

    def to_exponents(self):
        return [row[:] for row in self._exponents]

    def copy(self):
        clone = MockBoard(self._exponents, self._terminal)
        clone.afterstate_id = self.afterstate_id
        return clone

    def is_terminal(self):
        return self._terminal

    def max_tile(self):
        best = max(value for row in self._exponents for value in row)
        return 0 if best == 0 else (1 << best)

    def __repr__(self):
        return f"MockBoard({self._exponents!r}, terminal={self._terminal})"


class ScriptedEnv:
    """Deterministic transition system over named 4x4 exponent boards.

    ``transitions[(state_id, action)] = (reward, afterstate_id, next_state_id)``;
    states without outgoing transitions are terminal.  ``afterstate_next`` maps an
    afterstate id to the ``(probability, next_state_id)`` pairs returned by
    :meth:`possible_next_states` (only needed for TD-state evaluation).
    """

    def __init__(self, states, afterstates, transitions, afterstate_next=None, start="s0", win_states=()):
        self.states = {sid: [list(row) for row in exps] for sid, exps in states.items()}
        self.afterstates = {aid: [list(row) for row in exps] for aid, exps in afterstates.items()}
        self.transitions = {
            (sid, int(action)): (int(reward), aid, nid)
            for (sid, action), (reward, aid, nid) in transitions.items()
        }
        self.afterstate_next = {
            aid: [(float(prob), nid) for prob, nid in pairs]
            for aid, pairs in (afterstate_next or {}).items()
        }
        self.start = start
        self.win_states = set(win_states)
        self._current = start
        self._score = 0
        self._moves = 0
        self._won = False
        self._validate()
        self.reset()

    def _validate(self):
        assert self.start in self.states
        for (sid, action), (_, aid, nid) in self.transitions.items():
            assert sid in self.states, sid
            assert aid in self.afterstates, aid
            assert nid in self.states, nid
            assert 0 <= action <= 3, action
        for aid, pairs in self.afterstate_next.items():
            assert aid in self.afterstates, aid
            assert abs(sum(prob for prob, _ in pairs) - 1.0) < 1e-12
            for _, nid in pairs:
                assert nid in self.states, nid

    def _legal(self, sid):
        return sorted(action for (state, action) in self.transitions if state == sid)

    def _board(self, sid):
        return MockBoard(self.states[sid], terminal=not self._legal(sid))

    # -- Environment protocol ---------------------------------------------
    def reset(self, seed=None):
        self._current = self.start
        self._score = 0
        self._moves = 0
        self._won = self.start in self.win_states
        self.seed = seed
        return self.state()

    def state(self):
        return np.asarray(self.states[self._current], dtype=np.int8)

    def board_exponents(self):
        return self.state()

    def legal_actions(self):
        return self._legal(self._current)

    def afterstate(self, action):
        key = (self._current, int(action))
        if key not in self.transitions:
            raise ValueError(f"illegal action {action!r} in state {self._current!r}")
        reward, aid, _ = self.transitions[key]
        board = MockBoard(self.afterstates[aid], terminal=False)
        board.afterstate_id = aid
        return board, reward

    def possible_next_states(self, afterstate):
        aid = getattr(afterstate, "afterstate_id", None)
        if aid is None or aid not in self.afterstate_next:
            raise AssertionError(f"possible_next_states not scripted for afterstate {aid!r}")
        return [(prob, self._board(nid)) for prob, nid in self.afterstate_next[aid]]

    def step(self, action):
        key = (self._current, int(action))
        if key not in self.transitions:
            raise ValueError(f"illegal action {action!r} in state {self._current!r}")
        reward, _, nid = self.transitions[key]
        self._current = nid
        self._score += reward
        self._moves += 1
        self._won = self._won or (nid in self.win_states)
        board = self._board(nid)
        return StepOutcome(
            moved=True,
            reward=reward,
            score=self._score,
            win=self._won,
            over=board.is_terminal(),
            board=board,
            max_tile=board.max_tile(),
            moves=self._moves,
            action=int(action),
        )

    def is_terminal(self):
        return not self._legal(self._current)

    def max_tile(self):
        best = max(value for row in self.states[self._current] for value in row)
        return 0 if best == 0 else (1 << best)

    @property
    def score(self):
        return self._score

    @property
    def moves(self):
        return self._moves


# Distinct 4x4 boards used by the scripted scenes (row-major exponents).
S0 = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]  # max tile 2
S1 = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]  # max tile 4
TERM = [[1, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]  # max tile 4
TERM_HI = [[3, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]  # max tile 8
TERM_LO = [[4, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]  # max tile 16
A0 = [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
A1 = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
B2 = [[3, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
B3 = [[0, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]


def make_scene(*, transitions=None, afterstate_next=None, states=None, afterstates=None, start="s0", win_states=()):
    """Build the standard two-step scene (s0 -> s1 -> terminal) or a custom one."""
    default_states = {"s0": S0, "s1": S1, "term": TERM, "term_hi": TERM_HI, "term_lo": TERM_LO}
    default_afterstates = {"a0": A0, "a1": A1, "b2": B2, "b3": B3}
    default_transitions = {
        ("s0", 0): (4, "a0", "s1"),
        ("s0", 1): (0, "a1", "s1"),
        ("s1", 2): (8, "b2", "term"),
        ("s1", 3): (1, "b3", "term"),
    }
    default_next = {
        "a0": [(1.0, "s1")],
        "a1": [(1.0, "s1")],
        "b2": [(1.0, "term")],
        "b3": [(1.0, "term")],
    }
    return ScriptedEnv(
        states=states if states is not None else default_states,
        afterstates=afterstates if afterstates is not None else default_afterstates,
        transitions=transitions if transitions is not None else default_transitions,
        afterstate_next=afterstate_next if afterstate_next is not None else default_next,
        start=start,
        win_states=win_states,
    )


class SpyValue:
    """Duck-typed single-network value function keyed by full board exponents.

    ``value_and_update`` changes only the updated state's value (not the shared
    tuple weights), which makes exact target/delta assertions straightforward.
    """

    def __init__(self, values=None):
        self.values = {_key(key): float(value) for key, value in (values or {}).items()}
        self.evaluate_calls = []
        self.updates = []

    def evaluate(self, exponents):
        key = _key(exponents)
        self.evaluate_calls.append(key)
        return self.values.get(key, 0.0)

    def value_and_update(self, exponents, target, alpha):
        key = _key(exponents)
        old = self.values.get(key, 0.0)
        target_f = float(target)
        alpha_f = float(alpha)
        delta = alpha_f * (target_f - old)
        self.updates.append({"key": key, "old": old, "target": target_f, "alpha": alpha_f, "delta": delta})
        self.values[key] = old + delta
        return old, delta

    def update(self, exponents, target, alpha):
        return self.value_and_update(exponents, target, alpha)[1]


class SpyQValue:
    """Duck-typed four-network Q value function keyed by board exponents."""

    def __init__(self, table=None):
        self.values = {_key(key): [float(x) for x in values] for key, values in (table or {}).items()}
        self.evaluate_calls = []
        self.updates = []

    def _row(self, exponents):
        key = _key(exponents)
        return key, self.values.setdefault(key, [0.0, 0.0, 0.0, 0.0])

    def evaluate(self, exponents):
        key, row = self._row(exponents)
        self.evaluate_calls.append(key)
        return np.asarray(row, dtype=float)

    def evaluate_action(self, action, exponents):
        _, row = self._row(exponents)
        return float(row[int(action)])

    def value_and_update(self, action, exponents, target, alpha):
        index = int(action)
        key, row = self._row(exponents)
        old = float(row[index])
        target_f = float(target)
        alpha_f = float(alpha)
        delta = alpha_f * (target_f - old)
        self.updates.append(
            {"key": key, "action": index, "old": old, "target": target_f, "alpha": alpha_f, "delta": delta}
        )
        row[index] = old + delta
        return old, delta

    def update(self, action, exponents, target, alpha):
        return self.value_and_update(action, exponents, target, alpha)[1]


class _DummyAgent(Agent):
    """Concrete agent used to test the base class."""

    def __init__(self, name="dummy"):
        super().__init__(name=name)

    def choose_action(self, env):
        return env.legal_actions()[0]


# --------------------------------------------------------------------------- #
# Base helpers, EpisodeOutcome and RandomAgent
# --------------------------------------------------------------------------- #


class TestGreedyAndOutcomes(unittest.TestCase):
    """Tie-break rule, episode outcome, base agent and random baseline."""

    def test_greedy_action_strict_tie_break(self):
        # Canonical order: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT.
        self.assertEqual(greedy_action({0: 1.0, 1: 2.0, 2: 2.0, 3: 0.0}), 1)
        self.assertEqual(greedy_action({3: 5.0, 1: 5.0}), 1)  # later tie loses
        self.assertEqual(greedy_action({2: 3.0, 0: 3.0, 3: 3.0}), 0)
        self.assertEqual(greedy_action({3: 9.0, 2: 4.0}), 3)
        self.assertEqual(greedy_action({0: -1.0, 1: -2.0}), 0)
        with self.assertRaises(ValueError):
            greedy_action({})
        # Non-integer actions keep insertion order for tie-breaks.
        self.assertEqual(greedy_action({"first": 1.0, "second": 1.0}), "first")
        self.assertEqual(greedy_action({"first": 1.0, "second": 2.0}), "second")

    def test_action_sort_key_and_tile_exponent(self):
        self.assertEqual(sorted([3, 0, 2, 1], key=action_sort_key), [0, 1, 2, 3])
        self.assertEqual(action_sort_key("x")[0], 1)
        self.assertEqual(tile_exponent(0), 0)
        self.assertEqual(tile_exponent(2), 1)
        self.assertEqual(tile_exponent(2048), 11)
        self.assertEqual(tile_exponent(16384), 14)

    def test_episode_outcome_fields_and_aliases(self):
        outcome = EpisodeOutcome(score=12, max_tile=2048, moves=3, won=True, max_exponent=11, agent_name="a")
        self.assertTrue(outcome.win)
        self.assertTrue(outcome.won)
        self.assertIsNone(outcome.episode)
        self.assertEqual(outcome.to_dict()["score"], 12)
        self.assertTrue(outcome.to_dict()["won"])
        self.assertNotIn("steps", outcome.to_dict())
        recorded = EpisodeOutcome(score=0, max_tile=2, moves=1, won=False, max_exponent=1, steps=[{"a": 1}])
        self.assertEqual(recorded.episode, [{"a": 1}])
        self.assertEqual(recorded.to_dict()["steps"], [{"a": 1}])

    def test_agent_base_and_custom_rollout(self):
        with self.assertRaises(TypeError):
            Agent("abstract")  # type: ignore[abstract]
        agent = _DummyAgent()
        env = make_scene()
        outcome = agent.play_episode(env, record=True, seed=7)
        self.assertEqual(outcome.moves, 2)
        self.assertEqual(outcome.score, 12)  # 4 + 8
        self.assertEqual(outcome.max_tile, 4)
        self.assertEqual(outcome.max_exponent, 2)
        self.assertFalse(outcome.won)
        self.assertEqual(outcome.agent_name, "dummy")
        self.assertEqual([step["action"] for step in outcome.steps], [0, 2])
        self.assertEqual(env.seed, 7)
        with self.assertRaises(NotImplementedError):
            agent.action_values(env)
        with self.assertRaises(NotImplementedError):
            agent.play_episode(env, learn=True)
        with self.assertRaises(ValueError):
            _DummyAgent(name="")

    def test_episode_record_structure(self):
        env = make_scene()
        outcome = run_episode(_DummyAgent(), env, record=True, seed=3)
        self.assertEqual(len(outcome.steps), 2)
        for step in outcome.steps:
            self.assertEqual(tuple(step.keys()), STEP_RECORD_KEYS)
        first, second = outcome.steps
        self.assertEqual(first["state"], S0)
        self.assertEqual(first["action"], 0)
        self.assertEqual(first["action_name"], "0")
        self.assertEqual(first["action_index"], 0)
        self.assertEqual(first["reward"], 4)
        self.assertEqual(first["score"], 4)
        self.assertTrue(first["moved"])
        self.assertEqual(first["afterstate"], A0)
        self.assertEqual(first["next_state"], S1)
        self.assertEqual(second["state"], S1)
        self.assertEqual(second["action"], 2)
        self.assertEqual(second["reward"], 8)
        self.assertEqual(second["score"], 12)
        self.assertEqual(second["afterstate"], B2)
        self.assertEqual(second["next_state"], TERM)
        self.assertIsNone(run_episode(_DummyAgent(), env, record=False, seed=3).steps)

    def test_run_episode_won_latch_and_terminal_start(self):
        # Win flag set by the environment outcome at s1 (latched).
        env = make_scene(win_states=("s1",))
        outcome = run_episode(_DummyAgent(), env, seed=1)
        self.assertTrue(outcome.won)
        self.assertTrue(outcome.win)
        self.assertEqual(outcome.moves, 2)
        # Win detected from max_tile >= 2048 even without an outcome flag.
        win_board = [[11, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        states = {"s0": S0, "s1": win_board, "term": TERM}
        transitions = {("s0", 0): (4, "a0", "s1"), ("s1", 2): (8, "b2", "term")}
        env2 = ScriptedEnv(states, {"a0": A0, "b2": B2}, transitions, afterstate_next={})
        outcome2 = run_episode(_DummyAgent(), env2, seed=1)
        self.assertTrue(outcome2.won)
        self.assertEqual(outcome2.max_tile, 2048)
        self.assertEqual(outcome2.max_exponent, 11)
        # Starting from a terminal state yields a zero-length episode.
        env3 = make_scene(start="term")
        outcome3 = run_episode(_DummyAgent(), env3, record=True, seed=1)
        self.assertEqual(outcome3.moves, 0)
        self.assertEqual(outcome3.score, 0)
        self.assertEqual(outcome3.max_tile, 4)
        self.assertEqual(outcome3.steps, [])
        self.assertFalse(outcome3.won)

    def test_random_agent(self):
        agent = RandomAgent(seed=5)
        self.assertEqual(agent.name, "random")
        self.assertEqual(agent.seed, 5)
        env = make_scene()
        # Two agents with the same seed make the same choices.
        first = RandomAgent(seed=9)
        second = RandomAgent(seed=9)
        for _ in range(10):
            self.assertEqual(first.choose_action(env), second.choose_action(env))
        # On two legal actions a seeded sequence should eventually differ from a
        # constant first-action choice.
        choices = [RandomAgent(seed=100 + i).choose_action(env) for i in range(20)]
        self.assertTrue(set(choices).issubset({0, 1}))
        self.assertEqual(set(choices), {0, 1})
        outcome = agent.play_episode(env, seed=1, record=True)
        self.assertEqual(outcome.moves, 2)
        self.assertEqual(outcome.score, sum(step["reward"] for step in outcome.steps))
        self.assertEqual(outcome.agent_name, "random")
        self.assertEqual(len(outcome.steps), 2)
        replay = RandomAgent(seed=5).play_episode(env, seed=1, record=True)
        self.assertEqual(replay.steps, outcome.steps)
        with self.assertRaises(NotImplementedError):
            agent.action_values(env)
        with self.assertRaises(NotImplementedError):
            agent.play_episode(env, learn=True)
        terminal_env = make_scene(start="term")
        with self.assertRaises(ValueError):
            agent.choose_action(terminal_env)


# --------------------------------------------------------------------------- #
# NtupleAgent: EVALUATE functions of paper Figs 4-6
# --------------------------------------------------------------------------- #


class TestNtupleAgentModes(unittest.TestCase):
    """Action selection for the afterstate, state and Q evaluation modes."""

    def test_afterstate_mode_matches_fig6(self):
        env = make_scene()
        value_fn = SpyValue(_map(A0, 10.0, A1, 20.0))
        agent = NtupleAgent(value_fn, mode="afterstate")
        self.assertEqual(agent.mode, MODE_AFTERSTATE)
        self.assertEqual(agent.name, "ntuple-afterstate")
        self.assertEqual(agent.algorithm, "td-afterstate")
        # EVALUATE(s,a) = r + V(T(s,a)): {0: 4+10=14, 1: 0+20=20}
        values = agent.action_values(env)
        self.assertEqual(list(values.keys()), [0, 1])
        self.assertEqual(values, {0: 14.0, 1: 20.0})
        self.assertEqual(agent.choose_action(env), 1)
        # Tie at 20: first action in canonical order wins (strict >).
        tie_agent = NtupleAgent(SpyValue(_map(A0, 16.0, A1, 20.0)), mode="afterstate")
        self.assertEqual(tie_agent.action_values(env), {0: 20.0, 1: 20.0})
        self.assertEqual(tie_agent.choose_action(env), 0)
        # Reward participates in EVALUATE.
        reward_agent = NtupleAgent(SpyValue(_map(A0, 15.0, A1, 20.0)), mode="afterstate")
        self.assertEqual(reward_agent.action_values(env), {0: 19.0, 1: 20.0})
        self.assertEqual(reward_agent.choose_action(env), 1)

    def test_state_mode_matches_fig5_with_terminal_v_zero(self):
        # Afterstate a0 leads to 0.9*terminal + 0.1*s1; a1 leads to
        # 0.4*terminal + 0.6*s1.  Terminal values (999, 555) must be ignored.
        env = make_scene(
            afterstate_next={
                "a0": [(0.9, "term_hi"), (0.1, "s1")],
                "a1": [(0.4, "term_lo"), (0.6, "s1")],
            }
        )
        value_fn = SpyValue(_map(S1, 10.0, TERM_HI, 999.0, TERM_LO, 555.0, S0, 123.0))
        agent = NtupleAgent(value_fn, mode="state")
        self.assertEqual(agent.mode, MODE_STATE)
        self.assertEqual(agent.name, "ntuple-state")
        # action 0: 4 + 0.9*0 + 0.1*10 = 5.0
        # action 1: 0 + 0.4*0 + 0.6*10 = 6.0
        values = agent.action_values(env)
        self.assertEqual(values, {0: 5.0, 1: 6.0})
        self.assertEqual(agent.choose_action(env), 1)
        # Terminal states and the current state are never evaluated.
        evaluated = set(value_fn.evaluate_calls)
        self.assertNotIn(_key(TERM_HI), evaluated)
        self.assertNotIn(_key(TERM_LO), evaluated)
        self.assertNotIn(_key(S0), evaluated)
        self.assertEqual(evaluated, {_key(S1)})
        # Same expectation with different rewards flips the choice.
        env_reward = make_scene(
            transitions={
                ("s0", 0): (8, "a0", "s1"),
                ("s0", 1): (0, "a1", "s1"),
                ("s1", 2): (8, "b2", "term"),
                ("s1", 3): (1, "b3", "term"),
            },
            afterstate_next={
                "a0": [(0.9, "term_hi"), (0.1, "s1")],
                "a1": [(0.4, "term_lo"), (0.6, "s1")],
                "b2": [(1.0, "term")],
                "b3": [(1.0, "term")],
            },
        )
        self.assertEqual(agent.action_values(env_reward), {0: 9.0, 1: 6.0})
        self.assertEqual(agent.choose_action(env_reward), 0)

    def test_state_mode_tie_break(self):
        transitions = {
            ("s0", 0): (0, "a0", "s1"),
            ("s0", 1): (0, "a1", "s1"),
            ("s1", 2): (1, "b2", "term"),
        }
        next_states = {
            "a0": [(0.5, "s1"), (0.5, "term")],
            "a1": [(0.5, "s1"), (0.5, "term")],
            "b2": [(1.0, "term")],
        }
        env = make_scene(transitions=transitions, afterstate_next=next_states)
        value_fn = SpyValue(_map(S1, 10.0, TERM, 999.0))
        agent = NtupleAgent(value_fn, mode="state")
        values = agent.action_values(env)
        self.assertEqual(values, {0: 5.0, 1: 5.0})
        self.assertEqual(agent.choose_action(env), 0)

    def test_q_mode_matches_fig4_current_state(self):
        env = make_scene()
        # Actions 2,3 are illegal at S0 and have huge values: they must be ignored.
        value_fn = SpyQValue(_map(S0, [5.0, 9.0, 100.0, 100.0], A0, [999.0, 999.0, 999.0, 999.0]))
        agent = NtupleAgent(value_fn, mode="q")
        self.assertEqual(agent.mode, MODE_Q)
        self.assertEqual(agent.name, "ntuple-q")
        self.assertEqual(agent.algorithm, "q-learning")
        values = agent.action_values(env)
        self.assertEqual(values, {0: 5.0, 1: 9.0})
        self.assertEqual(value_fn.evaluate_calls, [_key(S0)])
        self.assertEqual(agent.choose_action(env), 1)
        # Only the current state s is ever evaluated, never the afterstates.
        self.assertEqual(set(value_fn.evaluate_calls), {_key(S0)})
        # Tie: first legal action in canonical order wins.
        tie_agent = NtupleAgent(SpyQValue(_map(S0, [7.0, 7.0, 100.0, 100.0])), mode="q")
        self.assertEqual(tie_agent.action_values(env), {0: 7.0, 1: 7.0})
        self.assertEqual(tie_agent.choose_action(env), 0)
        # evaluate_q_action helper agrees with the per-action evaluate.
        self.assertEqual(evaluate_q_action(env, 1, value_fn), 9.0)
        self.assertEqual(evaluate_q_action(env, 0, value_fn), 5.0)

    def test_evaluate_helpers_with_real_networks(self):
        env = make_scene()
        net = NTupleNetwork()
        addresses_a0 = net.addresses(A0)
        addresses_a1 = net.addresses(A1)
        net.weights[0, addresses_a0[0]] = 2.0  # V(A0) = 2
        net.weights[0, addresses_a1[0]] = 5.0  # V(A1) = 5
        self.assertAlmostEqual(evaluate_afterstate_action(env, 0, net), 6.0)
        self.assertAlmostEqual(evaluate_afterstate_action(env, 1, net), 5.0)
        agent = NtupleAgent(net, mode="afterstate")
        self.assertEqual(agent.choose_action(env), 0)
        q = QValueFunctions()
        addr_s0 = q.addresses(S0)
        q.weights[1, 0, addr_s0[0]] = 3.0
        q.weights[0, 0, addr_s0[0]] = 1.0
        q_agent = NtupleAgent(q, mode="q")
        self.assertEqual(q_agent.action_values(env), {0: 1.0, 1: 3.0})
        self.assertEqual(q_agent.choose_action(env), 1)
        self.assertAlmostEqual(evaluate_q_action(env, 1, q), 3.0)

    def test_state_mode_real_network_skips_terminal_values(self):
        # a0 only leads to terminal states; a1 leads to non-terminal s1.
        transitions = {
            ("s0", 0): (0, "a0", "term_hi"),
            ("s0", 1): (0, "a1", "s1"),
            ("s1", 2): (0, "b2", "term"),
        }
        next_states = {
            "a0": [(0.9, "term_hi"), (0.1, "term_lo")],
            "a1": [(1.0, "s1")],
            "b2": [(1.0, "term")],
        }
        env = make_scene(transitions=transitions, afterstate_next=next_states)
        net = NTupleNetwork()
        net.weights[:] = 100.0  # V(board) = 17*100 = 1700 for every board
        self.assertAlmostEqual(net.evaluate(TERM_HI), 1700.0)
        self.assertAlmostEqual(net.evaluate(S1), 1700.0)
        agent = NtupleAgent(net, mode="state")
        values = agent.action_values(env)
        # Terminal successors contribute 0 even though their network value is 1700.
        self.assertAlmostEqual(values[0], 0.0)
        self.assertAlmostEqual(values[1], 1700.0)
        self.assertEqual(agent.choose_action(env), 1)

    def test_mode_and_algorithm_aliases(self):
        for alias, expected in [
            ("afterstate", MODE_AFTERSTATE),
            ("state", MODE_STATE),
            ("q", MODE_Q),
            ("td-afterstate", MODE_AFTERSTATE),
            ("TD-State", MODE_STATE),
            ("q_learning", MODE_Q),
        ]:
            self.assertEqual(normalize_mode(alias), expected)
        for algorithm, mode in MODE_BY_ALGORITHM.items():
            self.assertEqual(mode_for_algorithm(algorithm), mode)
            self.assertEqual(algorithm_for_mode(mode), algorithm)
        self.assertEqual(ALGORITHM_BY_MODE[MODE_Q], "q-learning")
        self.assertEqual(set(MODES), {MODE_AFTERSTATE, MODE_STATE, MODE_Q})
        with self.assertRaises(ValueError):
            normalize_mode("greedy")
        with self.assertRaises(TypeError):
            normalize_mode(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mode_for_algorithm("ppo")
        env = make_scene()
        # Algorithm names are accepted directly as the mode.
        net = NTupleNetwork()
        for alias in ("td-afterstate", "afterstate"):
            agent = NtupleAgent(net, mode=alias)
            self.assertEqual(agent.mode, MODE_AFTERSTATE)
            self.assertEqual(agent.choose_action(env), 0)
        q_agent = NtupleAgent(QValueFunctions(), mode="q-learning")
        self.assertEqual(q_agent.mode, MODE_Q)
        self.assertEqual(q_agent.choose_action(env), 0)

    def test_validation_errors(self):
        env = make_scene()
        with self.assertRaises(ValueError):
            NtupleAgent(NTupleNetwork(), mode="bogus")
        with self.assertRaises(TypeError):
            NtupleAgent(NTupleNetwork(), mode="q")  # single network cannot be Q
        with self.assertRaises(TypeError):
            NtupleAgent(QValueFunctions(), mode="afterstate")
        with self.assertRaises(TypeError):
            NtupleAgent(QValueFunctions(), mode="state")
        with self.assertRaises(TypeError):
            NtupleAgent(object(), mode="afterstate")  # no evaluate()
        with self.assertRaises(ValueError):
            NtupleAgent(NTupleNetwork(), alpha=-0.1)
        with self.assertRaises(ValueError):
            NtupleAgent(NTupleNetwork(), epsilon=1.5)
        # Demo default mode is afterstate.
        self.assertEqual(NtupleAgent(NTupleNetwork()).mode, MODE_AFTERSTATE)
        # A terminal environment has no legal actions to choose from.
        terminal_env = make_scene(start="term")
        agent = NtupleAgent(SpyValue(_map()), mode="afterstate")
        self.assertEqual(agent.action_values(terminal_env), {})
        with self.assertRaises(ValueError):
            agent.choose_action(terminal_env)
        self.assertEqual(action_values_for_mode(terminal_env, SpyValue(), "state"), {})

    def test_action_values_preserve_canonical_order(self):
        env = make_scene()
        for mode, value_fn in [
            ("afterstate", SpyValue()),
            ("state", SpyValue()),
            ("q", SpyQValue()),
        ]:
            values = NtupleAgent(value_fn, mode=mode).action_values(env)
            self.assertEqual(list(values.keys()), [0, 1])


# --------------------------------------------------------------------------- #
# NtupleAgent rollouts and checkpoint loading
# --------------------------------------------------------------------------- #


class TestNtupleAgentRolloutsAndCheckpoints(unittest.TestCase):
    """play_episode (greedy / learning) and from_checkpoint."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_greedy_episode_record_and_outcome(self):
        env = make_scene()
        value_fn = SpyValue()
        agent = NtupleAgent(value_fn, mode="afterstate", name="my-agent")
        outcome = agent.play_episode(env, learn=False, record=True, seed=11)
        self.assertIsInstance(outcome, EpisodeOutcome)
        self.assertEqual(outcome.agent_name, "my-agent")
        self.assertEqual(outcome.score, 12)
        self.assertEqual(outcome.moves, 2)
        self.assertEqual(outcome.max_tile, 4)
        self.assertEqual(outcome.max_exponent, 2)
        self.assertFalse(outcome.won)
        self.assertEqual(env.seed, 11)
        self.assertEqual([step["action"] for step in outcome.steps], [0, 2])
        self.assertEqual([step["reward"] for step in outcome.steps], [4, 8])
        self.assertEqual([step["score"] for step in outcome.steps], [4, 12])
        self.assertEqual([step["afterstate"] for step in outcome.steps], [A0, B2])
        self.assertEqual(value_fn.updates, [])  # learn=False must not update
        self.assertIsNone(agent.play_episode(env, learn=False, record=False, seed=11).steps)

    def test_play_episode_learn_delegates_to_matching_learner(self):
        # Afterstate mode delegates to TDAfterstateLearner with the shared value_fn.
        env = make_scene()
        value_fn = SpyValue()
        agent = NtupleAgent(value_fn, mode="afterstate", alpha=0.5, name="delegated")
        outcome = agent.play_episode(env, learn=True, seed=3)
        self.assertEqual(outcome.agent_name, "delegated")
        self.assertEqual(outcome.score, 12)
        self.assertEqual(outcome.moves, 2)
        self.assertEqual(len(value_fn.updates), 2)
        first, second = value_fn.updates
        # Move 1: afterstate A0, greedy next action 2 (reward 8, V(B2)=0) -> target 8.
        self.assertEqual(first["key"], _key(A0))
        self.assertEqual(first["target"], 8.0)
        self.assertAlmostEqual(first["delta"], 0.5 * 8.0)
        # Move 2: afterstate B2, next state terminal -> target 0.
        self.assertEqual(second["key"], _key(B2))
        self.assertEqual(second["target"], 0.0)
        # Reusing the agent reuses one learner/RNG (deterministic with epsilon=0).
        again = agent.play_episode(env, learn=True, seed=3)
        self.assertEqual((again.score, again.moves), (12, 2))
        self.assertEqual(len(value_fn.updates), 4)
        # State mode delegates to TDStateLearner.
        state_fn = SpyValue(_map(S0, 0.0, S1, 10.0))
        state_agent = NtupleAgent(state_fn, mode="state", alpha=0.5)
        state_outcome = state_agent.play_episode(env, learn=True, seed=3)
        self.assertEqual((state_outcome.score, state_outcome.moves), (12, 2))
        self.assertEqual([u["target"] for u in state_fn.updates], [14.0, 8.0])
        # Q mode delegates to QLearner.
        q_fn = SpyQValue(_map(S0, [10.0, 5.0, 0.0, 0.0], S1, [0.0, 0.0, 7.0, 2.0]))
        q_agent = NtupleAgent(q_fn, mode="q", alpha=0.5)
        q_outcome = q_agent.play_episode(env, learn=True, seed=3)
        self.assertEqual((q_outcome.score, q_outcome.moves), (12, 2))
        self.assertEqual([(u["key"], u["target"]) for u in q_fn.updates], [(_key(S0), 11.0), (_key(S1), 8.0)])

    def test_play_episode_real_network_learns_and_wins(self):
        env = make_scene()
        net = NTupleNetwork()
        agent = NtupleAgent(net, mode="afterstate", alpha=0.5)
        outcome = agent.play_episode(env, learn=True, seed=1)
        self.assertEqual((outcome.score, outcome.moves), (12, 2))
        self.assertTrue(np.any(net.weights != 0.0))
        # Move 1 updates V(A0) with target 8 (delta 4); move 2 updates V(B2)
        # with target 0 (delta -0.5 * V(B2) after move 1).  A0 and B2 share
        # tuple patterns, so verify the exact resulting weights.
        a0_addrs = net.addresses(A0)
        b2_addrs = net.addresses(B2)
        shared = int(np.sum(a0_addrs == b2_addrs))
        delta1 = 0.5 * 8.0
        delta2 = 0.5 * (0.0 - delta1 * shared)
        expected = np.zeros_like(net.weights)
        expected[np.arange(17), a0_addrs] += delta1
        expected[np.arange(17), b2_addrs] += delta2
        np.testing.assert_allclose(net.weights, expected, atol=1e-15)
        # Win flag latches from a 2048 board reached mid-episode.
        win_state = [[11, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        states = {"s0": S0, "s1": win_state, "term": TERM}
        transitions = {("s0", 0): (4, "a0", "s1"), ("s1", 2): (8, "b2", "term")}
        env2 = ScriptedEnv(states, {"a0": A0, "b2": B2}, transitions, afterstate_next={})
        outcome2 = NtupleAgent(SpyValue(), mode="afterstate").play_episode(env2, seed=4)
        self.assertTrue(outcome2.won)
        self.assertEqual(outcome2.max_tile, 2048)
        self.assertEqual(outcome2.max_exponent, 11)
        self.assertEqual(outcome2.score, 12)

    def test_from_checkpoint_all_algorithms(self):
        env = make_scene()
        net = NTupleNetwork()
        net.weights[0, net.addresses(A0)[0]] = 2.0
        net.weights[0, net.addresses(A1)[0]] = 5.0
        meta = {"algorithm": "td-afterstate", "alpha": 0.0025, "run": 2}
        afterstate_path = save_checkpoint(net, self.tmp / "td-afterstate", meta)
        agent = NtupleAgent.from_checkpoint(afterstate_path)
        self.assertIsInstance(agent, NtupleAgent)
        self.assertEqual(agent.mode, MODE_AFTERSTATE)
        self.assertEqual(agent.name, "td-afterstate")
        self.assertEqual(agent.metadata["run"], 2)
        self.assertEqual(agent.choose_action(env), 0)  # 4+2=6 > 0+5=5
        self.assertAlmostEqual(agent.action_values(env)[0], 6.0)
        # td-state checkpoint -> state mode
        state_path = save_checkpoint(net, self.tmp / "td-state", {"algorithm": "td-state"})
        state_agent = NtupleAgent.from_checkpoint(state_path)
        self.assertEqual(state_agent.mode, MODE_STATE)
        self.assertEqual(state_agent.name, "td-state")
        # q-learning checkpoint -> q mode
        q = QValueFunctions()
        q.weights[1, 0, q.addresses(S0)[0]] = 4.0
        q_path = save_checkpoint(q, self.tmp / "q-learning", {"algorithm": "q-learning"})
        q_agent = NtupleAgent.from_checkpoint(q_path)
        self.assertEqual(q_agent.mode, MODE_Q)
        self.assertEqual(q_agent.name, "q-learning")
        self.assertEqual(q_agent.choose_action(env), 1)
        self.assertEqual(q_agent.action_values(env)[1], 4.0)

    def test_from_checkpoint_inference_and_overrides(self):
        env = make_scene()
        net = NTupleNetwork()
        # No metadata, filename says td-state -> mode inferred from the stem.
        path = save_checkpoint(net, self.tmp / "td-state", None)
        agent = NtupleAgent.from_checkpoint(path)
        self.assertEqual(agent.mode, MODE_STATE)
        self.assertEqual(agent.name, "td-state")
        # No metadata and an unrecognised stem: single network -> afterstate.
        plain = save_checkpoint(net, self.tmp / "mystery-model", None)
        plain_agent = NtupleAgent.from_checkpoint(plain)
        self.assertEqual(plain_agent.mode, MODE_AFTERSTATE)
        self.assertEqual(plain_agent.name, "td-afterstate")
        # Q network without metadata -> q mode by type.
        q = QValueFunctions()
        q_plain = save_checkpoint(q, self.tmp / "mystery-q", None)
        q_agent = NtupleAgent.from_checkpoint(q_plain)
        self.assertEqual(q_agent.mode, MODE_Q)
        self.assertEqual(q_agent.name, "q-learning")
        # Explicit mode and name override metadata; extra kwargs are forwarded.
        override = NtupleAgent.from_checkpoint(
            path, mode="afterstate", name="custom", alpha=0.5, epsilon=0.25, seed=9,
        )
        self.assertEqual(override.mode, MODE_AFTERSTATE)
        self.assertEqual(override.name, "custom")
        self.assertEqual((override.alpha, override.epsilon, override.seed), (0.5, 0.25, 9))
        # Incompatible explicit mode is rejected.
        with self.assertRaises(TypeError):
            NtupleAgent.from_checkpoint(path, mode="q")
        with self.assertRaises(TypeError):
            NtupleAgent.from_checkpoint(q_plain, mode="state")
        with self.assertRaises(FileNotFoundError):
            NtupleAgent.from_checkpoint(self.tmp / "does-not-exist.npz")
        # Unrecognised metadata algorithm falls back to the stem/type.
        weird = save_checkpoint(net, self.tmp / "td-afterstate", {"algorithm": "mystery"})
        weird_agent = NtupleAgent.from_checkpoint(weird)
        self.assertEqual(weird_agent.mode, MODE_AFTERSTATE)


# --------------------------------------------------------------------------- #
# Reference TD learners: single-step equations and episodes
# --------------------------------------------------------------------------- #


class TestQLearner(unittest.TestCase):
    """Q-learning (paper Fig. 4)."""

    def test_single_step_target_formula(self):
        q_fn = SpyQValue(_map(S0, [10.0, 5.0, 999.0, 999.0], S1, [100.0, 100.0, 7.0, 2.0]))
        learner = QLearner(q_fn, alpha=0.1, epsilon=0.0)
        self.assertEqual(learner.name, "q-learning")
        self.assertEqual(learner.algorithm, "q-learning")
        # target = r + max_{a' in A(s'')} V_{a'}(s'') with A(s'') = {2, 3}: 4 + 7 = 11.
        old, delta = learner.learn_transition(S0, 0, 4.0, S1, [2, 3])
        self.assertEqual(old, 10.0)
        self.assertAlmostEqual(delta, 0.1 * (11.0 - 10.0))
        update = q_fn.updates[-1]
        self.assertEqual(update["key"], _key(S0))
        self.assertEqual(update["action"], 0)
        self.assertEqual(update["target"], 11.0)
        self.assertAlmostEqual(update["delta"], 0.1)
        self.assertAlmostEqual(q_fn.values[_key(S0)][0], 10.1)
        # Illegal next actions 0 and 1 (values 100) are excluded from the max.
        # Terminal next state: target = r exactly; no next state is consulted.
        old2, delta2 = learner.learn_transition(S1, 2, 4.0, None, (), next_terminal=True)
        self.assertEqual(old2, 7.0)
        self.assertAlmostEqual(delta2, 0.1 * (4.0 - 7.0))
        self.assertEqual(q_fn.updates[-1]["target"], 4.0)
        self.assertAlmostEqual(q_fn.values[_key(S1)][2], 7.0 - 0.3)
        # Next actions may be given as names (normalised to indices).
        q_fn2 = SpyQValue(_map(S0, [0.0, 0.0, 0.0, 0.0], S1, [100.0, 100.0, 7.0, 2.0]))
        learner2 = QLearner(q_fn2, alpha=0.5)
        learner2.learn_transition(S0, 0, 0.0, S1, ["DOWN", "LEFT"])
        self.assertEqual(q_fn2.updates[-1]["target"], 7.0)
        self.assertAlmostEqual(q_fn2.updates[-1]["delta"], 3.5)

    def test_single_step_errors(self):
        learner = QLearner(SpyQValue(), alpha=0.1)
        with self.assertRaises(ValueError):
            learner.learn_transition(S0, 0, 1.0, None, [2], next_terminal=False)
        with self.assertRaises(ValueError):
            learner.learn_transition(S0, 0, 1.0, S1, [], next_terminal=False)
        with self.assertRaises(ValueError):
            learner.learn_transition(S0, 9, 1.0, S1, [2])

    def test_episode_with_spy_value_function(self):
        env = make_scene()
        q_fn = SpyQValue(_map(S0, [10.0, 5.0, 0.0, 0.0], S1, [100.0, 100.0, 7.0, 2.0]))
        learner = QLearner(q_fn, alpha=0.5, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, record=True, seed=5)
        self.assertEqual(outcome.agent_name, "q-learning")
        self.assertEqual(outcome.score, 12)
        self.assertEqual(outcome.moves, 2)
        self.assertEqual(outcome.max_tile, 4)
        self.assertEqual(outcome.max_exponent, 2)
        self.assertFalse(outcome.won)
        self.assertEqual([step["action"] for step in outcome.steps], [0, 2])
        self.assertEqual(len(q_fn.updates), 2)
        first, second = q_fn.updates
        # Move 1 from S0 with action 0: target = 4 + max(Q_2(S1)=7, Q_3(S1)=2) = 11.
        self.assertEqual((first["key"], first["action"]), (_key(S0), 0))
        self.assertEqual(first["old"], 10.0)
        self.assertEqual(first["target"], 11.0)
        self.assertAlmostEqual(first["delta"], 0.5)
        # Move 2 from S1 with action 2 reaches the terminal state: target = 8.
        self.assertEqual((second["key"], second["action"]), (_key(S1), 2))
        self.assertEqual(second["old"], 7.0)
        self.assertEqual(second["target"], 8.0)
        self.assertAlmostEqual(second["delta"], 0.5)
        self.assertAlmostEqual(q_fn.values[_key(S0)][0], 10.5)
        self.assertAlmostEqual(q_fn.values[_key(S1)][2], 7.5)
        # learn=False must not change the value function.
        before = len(q_fn.updates)
        greedy = learner.play_episode(env, learn=False, record=True, seed=5)
        self.assertEqual(len(q_fn.updates), before)
        self.assertEqual([step["action"] for step in greedy.steps], [0, 2])
        self.assertEqual((greedy.score, greedy.moves), (12, 2))

    def test_real_network_weight_deltas(self):
        env = make_scene()
        q = QValueFunctions()
        learner = QLearner(q, alpha=0.5, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, seed=1)
        self.assertEqual((outcome.score, outcome.moves), (12, 2))
        addresses_s0 = q.addresses(S0)
        addresses_s1 = q.addresses(S1)
        # Move 1: action 0 at S0, old Q_0(S0)=0, target = 4 + max(Q_2(S1), Q_3(S1)) = 4
        # -> delta 2.0 added to all 17 addressed weights of action 0 at S0.
        # Move 2: action 2 at S1, old Q_2(S1)=0, terminal target = 8 -> delta 4.0.
        expected = np.zeros_like(q.weights)
        expected[0, np.arange(17), addresses_s0] += 2.0
        expected[2, np.arange(17), addresses_s1] += 4.0
        np.testing.assert_allclose(q.weights, expected, atol=1e-15)
        self.assertEqual(float(q.weights[1].sum()), 0.0)
        self.assertEqual(float(q.weights[3].sum()), 0.0)
        self.assertAlmostEqual(q.evaluate_action(0, S0), 17 * 2.0)
        self.assertAlmostEqual(q.evaluate_action(2, S1), 17 * 4.0)

    def test_epsilon_greedy_exploration(self):
        transitions = {("s0", 0): (0, "a0", "term"), ("s0", 1): (0, "a1", "term")}
        env = ScriptedEnv(
            {"s0": S0, "term": TERM},
            {"a0": A0, "a1": A1},
            transitions,
            afterstate_next={},
        )
        # epsilon = 0: pure greedy, RNG untouched.
        greedy_fn = SpyQValue(_map(S0, [10.0, 0.0, 0.0, 0.0]))
        greedy = QLearner(greedy_fn, alpha=0.5, epsilon=0.0, seed=7)
        rng_before = greedy._rng.getstate()
        greedy.play_episode(env, learn=True, seed=1)
        self.assertEqual(greedy_fn.updates[-1]["action"], 0)
        self.assertEqual(greedy._rng.getstate(), rng_before)
        # epsilon = 1: uniformly random over legal actions; deterministic given seed.
        expected_rng = random.Random(7)
        expected_rng.random()  # the epsilon-greedy check consumes one draw
        expected_action = expected_rng.choice([0, 1])
        random_fn = SpyQValue(_map(S0, [10.0, 0.0, 0.0, 0.0]))
        explore = QLearner(random_fn, alpha=0.5, epsilon=1.0, seed=7)
        explore.play_episode(env, learn=True, seed=1)
        self.assertEqual(random_fn.updates[-1]["action"], expected_action)
        self.assertEqual(random_fn.updates[-1]["target"], 0.0)
        self.assertEqual(random_fn.evaluate_calls, [])  # never needed greedy values


class TestTDStateLearner(unittest.TestCase):
    """TD(0) on state values (paper Fig. 5)."""

    def test_single_step_target_formula(self):
        value_fn = SpyValue(_map(S0, 2.0, S1, 10.0, TERM, 999.0))
        learner = TDStateLearner(value_fn, alpha=0.1, epsilon=0.0)
        self.assertEqual(learner.name, "td-state")
        self.assertEqual(learner.algorithm, "td-state")
        old, delta = learner.learn_transition(S0, 4.0, S1)
        self.assertEqual(old, 2.0)
        self.assertAlmostEqual(delta, 0.1 * (14.0 - 2.0))
        update = value_fn.updates[-1]
        self.assertEqual(update["key"], _key(S0))
        self.assertEqual(update["target"], 14.0)
        self.assertAlmostEqual(update["delta"], 1.2)
        self.assertAlmostEqual(value_fn.values[_key(S0)], 3.2)
        # Terminal next state: V(s'') = 0, so target = reward exactly.
        calls_before = len(value_fn.evaluate_calls)
        old2, delta2 = learner.learn_transition(S1, 5.0, None, next_terminal=True)
        self.assertEqual(old2, 10.0)
        self.assertEqual(value_fn.updates[-1]["target"], 5.0)
        self.assertAlmostEqual(delta2, 0.1 * (5.0 - 10.0))
        self.assertEqual(len(value_fn.evaluate_calls), calls_before)
        with self.assertRaises(ValueError):
            learner.learn_transition(S0, 1.0, None, next_terminal=False)

    def test_episode_with_spy_value_function(self):
        env = make_scene()
        value_fn = SpyValue(_map(S0, 0.0, S1, 10.0, TERM, 999.0))
        learner = TDStateLearner(value_fn, alpha=0.5, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, record=True, seed=2)
        self.assertEqual(outcome.agent_name, "td-state")
        self.assertEqual((outcome.score, outcome.moves), (12, 2))
        self.assertEqual([step["action"] for step in outcome.steps], [0, 2])
        self.assertEqual(len(value_fn.updates), 2)
        first, second = value_fn.updates
        # Move 1 at S0 (EVALUATE 0: 4+10=14 vs 1: 0+10=10): target = 4 + V(S1) = 14.
        self.assertEqual(first["key"], _key(S0))
        self.assertEqual(first["old"], 0.0)
        self.assertEqual(first["target"], 14.0)
        self.assertAlmostEqual(first["delta"], 7.0)
        # Move 2 at S1 (EVALUATE 2: 8+0=8, EVALUATE 3: 1+0=1; term ignored) -> target 8.
        self.assertEqual(second["key"], _key(S1))
        self.assertEqual(second["old"], 10.0)
        self.assertEqual(second["target"], 8.0)
        self.assertAlmostEqual(second["delta"], -1.0)
        self.assertNotIn(_key(TERM), value_fn.evaluate_calls)
        # learn=False does not update.
        before = len(value_fn.updates)
        greedy = learner.play_episode(env, learn=False, record=True, seed=2)
        self.assertEqual(len(value_fn.updates), before)
        self.assertEqual([step["action"] for step in greedy.steps], [0, 2])

    def test_state_mode_skips_terminal_successors_in_episode(self):
        # a0 -> 0.9 terminal_hi + 0.1 s1; a1 -> 0.4 terminal_lo + 0.6 s1.
        transitions = {
            ("s0", 0): (8, "a0", "s1"),
            ("s0", 1): (0, "a1", "s1"),
            ("s1", 2): (0, "b2", "term"),
        }
        next_states = {
            "a0": [(0.9, "term_hi"), (0.1, "s1")],
            "a1": [(0.4, "term_lo"), (0.6, "s1")],
            "b2": [(1.0, "term")],
        }
        env = make_scene(transitions=transitions, afterstate_next=next_states)
        value_fn = SpyValue(_map(S0, 0.0, S1, 10.0, TERM_HI, 999.0, TERM_LO, 555.0, TERM, 999.0))
        learner = TDStateLearner(value_fn, alpha=0.5, epsilon=0.0)
        values_at_s0 = {action: None for action in (0, 1)}
        # EVALUATE(0) = 8 + 0.1*10 = 9; EVALUATE(1) = 0 + 0.6*10 = 6 -> action 0.
        outcome = learner.play_episode(env, learn=True, seed=1)
        self.assertEqual(outcome.score, 8)  # 8 from s0 + 0 from s1
        self.assertEqual(outcome.moves, 2)
        self.assertEqual(len(value_fn.updates), 2)
        first, second = value_fn.updates
        # Move 1 target = r + V(S1) = 8 + 10 = 18; old V(S0) = 0 -> delta 9.
        self.assertEqual(first["key"], _key(S0))
        self.assertEqual(first["target"], 18.0)
        self.assertAlmostEqual(first["delta"], 9.0)
        # Move 2 from S1 (only action 2, terminal target 0): target = 0; old 10 -> -5.
        self.assertEqual(second["key"], _key(S1))
        self.assertEqual(second["target"], 0.0)
        self.assertAlmostEqual(second["delta"], -5.0)
        evaluated = set(value_fn.evaluate_calls)
        self.assertNotIn(_key(TERM_HI), evaluated)
        self.assertNotIn(_key(TERM_LO), evaluated)
        self.assertNotIn(_key(TERM), evaluated)
        self.assertEqual(evaluated, {_key(S1)})
        del values_at_s0

    def test_real_network_weight_deltas(self):
        env = make_scene()
        net = NTupleNetwork()
        learner = TDStateLearner(net, alpha=0.25, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, seed=1)
        self.assertEqual((outcome.score, outcome.moves), (12, 2))
        addresses_s0 = net.addresses(S0)
        addresses_s1 = net.addresses(S1)
        shared = int(np.sum(addresses_s0 == addresses_s1))
        self.assertEqual(shared, 14)  # 3 rows + 3 columns + 8 squares read all-zero
        # Move 1: target = 4 + V(S1) = 4 (initial V=0); delta = 0.25*4 = 1.0.
        delta1 = 0.25 * 4.0
        # Move 2: old V(S1) = delta1 * shared = 14; target = 8 (terminal) -> delta -1.5.
        old_s1 = delta1 * shared
        delta2 = 0.25 * (8.0 - old_s1)
        expected = np.zeros_like(net.weights)
        expected[np.arange(17), addresses_s0] += delta1
        expected[np.arange(17), addresses_s1] += delta2
        np.testing.assert_allclose(net.weights, expected, atol=1e-15)
        self.assertAlmostEqual(net.evaluate(S0), 17 * delta1 + shared * delta2)


class TestTDAfterstateLearner(unittest.TestCase):
    """TD(0) on afterstate values (paper Fig. 6)."""

    def test_single_step_target_formula(self):
        value_fn = SpyValue(_map(A0, 2.0, B2, 10.0, TERM, 999.0))
        learner = TDAfterstateLearner(value_fn, alpha=0.1, epsilon=0.0)
        self.assertEqual(learner.name, "td-afterstate")
        self.assertEqual(learner.algorithm, "td-afterstate")
        # target = r_next + V(s'_next) = 3 + 10 = 13.
        old, delta = learner.learn_transition(A0, B2, 3.0)
        self.assertEqual(old, 2.0)
        self.assertAlmostEqual(delta, 0.1 * (13.0 - 2.0))
        update = value_fn.updates[-1]
        self.assertEqual(update["key"], _key(A0))
        self.assertEqual(update["target"], 13.0)
        self.assertAlmostEqual(update["delta"], 1.1)
        self.assertAlmostEqual(value_fn.values[_key(A0)], 3.1)
        # Terminal next state: target is exactly 0 (no next afterstate needed).
        calls_before = len(value_fn.evaluate_calls)
        old2, delta2 = learner.learn_transition(A0, next_terminal=True)
        self.assertAlmostEqual(old2, 3.1)
        self.assertEqual(value_fn.updates[-1]["target"], 0.0)
        self.assertAlmostEqual(delta2, 0.1 * (0.0 - 3.1))
        self.assertEqual(len(value_fn.evaluate_calls), calls_before)  # no V() for terminal
        with self.assertRaises(ValueError):
            learner.learn_transition(A0)

    def test_episode_target_uses_greedy_next_action(self):
        env = make_scene()
        value_fn = SpyValue(_map(A0, 2.0, A1, 5.0, B2, 10.0, B3, 10.5))
        learner = TDAfterstateLearner(value_fn, alpha=0.5, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, record=True, seed=4)
        self.assertEqual(outcome.agent_name, "td-afterstate")
        self.assertEqual((outcome.score, outcome.moves), (12, 2))
        # S0: EVALUATE 0 = 4 + 2 = 6 vs EVALUATE 1 = 0 + 5 = 5 -> action 0.
        # S1: EVALUATE 2 = 8 + 10 = 18 vs EVALUATE 3 = 1 + 10.5 = 11.5 -> action 2.
        self.assertEqual([step["action"] for step in outcome.steps], [0, 2])
        self.assertEqual(len(value_fn.updates), 2)
        first, second = value_fn.updates
        # Move 1: afterstate A0 (old 2); greedy next transition is action 2 with
        # r_next = 8 and V(B2) = 10 -> target 18, delta = 0.5*(18-2) = 8.
        self.assertEqual(first["key"], _key(A0))
        self.assertEqual(first["old"], 2.0)
        self.assertEqual(first["target"], 18.0)
        self.assertAlmostEqual(first["delta"], 8.0)
        # Move 2: afterstate B2 (old 10); next state terminal -> target 0, delta -5.
        self.assertEqual(second["key"], _key(B2))
        self.assertEqual(second["old"], 10.0)
        self.assertEqual(second["target"], 0.0)
        self.assertAlmostEqual(second["delta"], -5.0)
        self.assertAlmostEqual(value_fn.values[_key(A0)], 10.0)
        self.assertAlmostEqual(value_fn.values[_key(B2)], 5.0)
        # learn=False does not update and keeps the greedy trajectory.
        before = len(value_fn.updates)
        greedy = learner.play_episode(env, learn=False, record=True, seed=4)
        self.assertEqual(len(value_fn.updates), before)
        self.assertEqual([step["action"] for step in greedy.steps], [0, 2])

    def test_greedy_next_action_tie_break(self):
        transitions = {
            ("s0", 0): (0, "a0", "s1"),
            ("s0", 1): (0, "a1", "s1"),
            ("s1", 2): (2, "b2", "term"),
            ("s1", 3): (2, "b3", "term"),
        }
        env = make_scene(transitions=transitions)
        value_fn = SpyValue()  # all values zero
        learner = TDAfterstateLearner(value_fn, alpha=0.5, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, record=True, seed=1)
        # At both states all EVALUATE values tie -> first legal action: 0, then 2.
        self.assertEqual([step["action"] for step in outcome.steps], [0, 2])
        first, second = value_fn.updates
        # Target for A0 uses the first tied next action (2): target = 2 + V(B2) = 2.
        self.assertEqual(first["key"], _key(A0))
        self.assertEqual(first["target"], 2.0)
        self.assertAlmostEqual(first["delta"], 1.0)
        # Move 2: B2 with terminal next state -> target 0; old 0 -> delta 0.
        self.assertEqual(second["key"], _key(B2))
        self.assertEqual(second["target"], 0.0)
        self.assertAlmostEqual(second["delta"], 0.0)

    def test_real_network_weight_deltas(self):
        env = make_scene()
        net = NTupleNetwork()
        learner = TDAfterstateLearner(net, alpha=0.25, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, seed=1)
        self.assertEqual((outcome.score, outcome.moves), (12, 2))
        addresses_a0 = net.addresses(A0)
        addresses_b2 = net.addresses(B2)
        shared = int(np.sum(addresses_a0 == addresses_b2))
        # Move 1: V(A0)=0, target = r_next(8) + V(B2)=0 -> delta1 = 2.0.
        delta1 = 0.25 * 8.0
        # Move 2: old V(B2) = delta1 * shared; terminal target 0 -> delta2 = -0.25*old.
        old_b2 = delta1 * shared
        delta2 = 0.25 * (0.0 - old_b2)
        expected = np.zeros_like(net.weights)
        expected[np.arange(17), addresses_a0] += delta1
        expected[np.arange(17), addresses_b2] += delta2
        np.testing.assert_allclose(net.weights, expected, atol=1e-15)
        self.assertAlmostEqual(net.evaluate(A0), 17 * delta1 + shared * delta2)
        self.assertAlmostEqual(net.evaluate(B2), 17 * delta2 + shared * delta1)

    def test_epsilon_greedy_exploration(self):
        transitions = {("s0", 0): (0, "a0", "term"), ("s0", 1): (0, "a1", "term")}
        env = ScriptedEnv(
            {"s0": S0, "term": TERM},
            {"a0": A0, "a1": A1},
            transitions,
            afterstate_next={},
        )
        expected_rng = random.Random(11)
        expected_rng.random()  # the epsilon-greedy check consumes one draw
        expected_action = expected_rng.choice([0, 1])
        expected_afterstate = A0 if expected_action == 0 else A1
        value_fn = SpyValue()
        learner = TDAfterstateLearner(value_fn, alpha=0.5, epsilon=1.0, seed=11)
        outcome = learner.play_episode(env, learn=True, record=True, seed=1)
        self.assertEqual(outcome.steps[0]["action"], expected_action)
        self.assertEqual(len(value_fn.updates), 1)
        self.assertEqual(value_fn.updates[0]["key"], _key(expected_afterstate))
        self.assertEqual(value_fn.updates[0]["target"], 0.0)  # next state terminal

    def test_learner_construction_validation(self):
        with self.assertRaises(TypeError):
            TDAfterstateLearner(object())  # no update()
        with self.assertRaises(TypeError):
            QLearner(NTupleNetwork())  # Q learner needs four networks
        with self.assertRaises(TypeError):
            TDStateLearner(QValueFunctions())
        with self.assertRaises(ValueError):
            TDStateLearner(NTupleNetwork(), alpha=-1.0)
        with self.assertRaises(ValueError):
            TDStateLearner(NTupleNetwork(), epsilon=2.0)
        # Positional alpha/epsilon and explicit name work.
        learner = TDAfterstateLearner(SpyValue(), 0.01, 0.2, 3, "custom")
        self.assertEqual((learner.alpha, learner.epsilon, learner.seed, learner.name), (0.01, 0.2, 3, "custom"))
        self.assertIsInstance(learner, NtupleAgent)
        self.assertIsInstance(learner, TDLearner)


# --------------------------------------------------------------------------- #
# Evaluation metrics and rollout evaluation
# --------------------------------------------------------------------------- #


class TestEvalResult(unittest.TestCase):
    """EvalResult construction, summaries and (de)serialisation."""

    def test_from_outcomes(self):
        outcomes = [
            SimpleNamespace(score=10, moves=100, won=False, max_tile=512, win=False),
            SimpleNamespace(score=20, moves=200, won=True, max_tile=2048, win=True),
            SimpleNamespace(score=30, moves=300, won=False, max_tile=1024, win=False),
        ]
        result = EvalResult.from_outcomes(outcomes, agent_name="agent-x", elapsed=1.25, seed=7)
        self.assertEqual(result.num_games, 3)
        self.assertAlmostEqual(result.win_rate, 1.0 / 3.0)
        self.assertAlmostEqual(result.mean_score, 20.0)
        self.assertAlmostEqual(result.std_score, 10.0)  # sample stdev of 10, 20, 30
        self.assertEqual(result.max_tile, 2048)
        self.assertAlmostEqual(result.mean_moves, 200.0)
        self.assertEqual(result.agent_name, "agent-x")
        self.assertEqual(result.elapsed, 1.25)
        self.assertEqual(result.seed, 7)
        self.assertAlmostEqual(result.total_score, 20.0)
        self.assertAlmostEqual(result.win_rate_percent, 100.0 / 3.0)
        summary = result.summary()
        self.assertIn("agent-x", summary)
        self.assertIn("games=3", summary)
        self.assertIn("win_rate=0.3333", summary)
        self.assertIn("mean_score=20.00", summary)
        self.assertIn("max_tile=2048", summary)
        self.assertIn("mean_moves=200.0", summary)
        self.assertEqual(str(result), summary)

    def test_single_game_and_win_aliases(self):
        # A single game has sample standard deviation 0; `win` is accepted as alias.
        outcome = SimpleNamespace(score=100, moves=50, max_tile=2048, win=True)
        result = EvalResult.from_outcomes([outcome], agent_name="a")
        self.assertEqual(result.num_games, 1)
        self.assertEqual(result.std_score, 0.0)
        self.assertEqual(result.win_rate, 1.0)
        self.assertEqual(result.max_tile, 2048)
        outcome_lost = SimpleNamespace(score=50, moves=20, max_tile=1024, won=False)
        lost = EvalResult.from_outcomes([outcome_lost, outcome])
        self.assertEqual(lost.win_rate, 0.5)
        self.assertAlmostEqual(lost.mean_score, 75.0)
        self.assertAlmostEqual(lost.std_score, statistics.stdev([100.0, 50.0]))
        with self.assertRaises(ValueError):
            EvalResult.from_outcomes([])

    def test_to_dict_from_dict_roundtrip(self):
        result = EvalResult(
            win_rate=0.25,
            mean_score=1234.5,
            std_score=56.25,
            max_tile=1024,
            num_games=20,
            mean_moves=120.5,
            agent_name="td-state",
            elapsed=3.5,
            seed=123456,
        )
        data = result.to_dict()
        self.assertEqual(
            set(data),
            {"win_rate", "mean_score", "std_score", "max_tile", "num_games", "mean_moves", "agent_name", "elapsed", "seed"},
        )
        self.assertEqual(EvalResult.from_dict(data), result)
        self.assertEqual(EvalResult.from_dict(json.loads(json.dumps(data))), result)

    def test_from_dict_is_tolerant(self):
        empty = EvalResult.from_dict({})
        self.assertEqual((empty.win_rate, empty.mean_score, empty.std_score, empty.max_tile, empty.num_games), (0.0, 0.0, 0.0, 0, 0))
        self.assertEqual(empty.agent_name, "")
        self.assertIsNone(empty.seed)
        aliased = EvalResult.from_dict(
            {
                "win_rate": 0.5,
                "eval_games": 100,
                "total_score": 5.5,
                "max_tile": 512,
                "agent": "hello",
                "unknown_key": "ignored",
            }
        )
        self.assertEqual(aliased.num_games, 100)
        self.assertEqual(aliased.mean_score, 5.5)
        self.assertEqual(aliased.agent_name, "hello")
        self.assertEqual(aliased.std_score, 0.0)
        self.assertIsNone(aliased.seed)
        nulls = EvalResult.from_dict({"win_rate": 0.1, "mean_score": None, "std_score": None, "max_tile": None})
        self.assertEqual((nulls.mean_score, nulls.std_score, nulls.max_tile), (0.0, 0.0, 0))
        with self.assertRaises(TypeError):
            EvalResult.from_dict([("win_rate", 1.0)])  # type: ignore[arg-type]

    def test_save_json(self):
        result = EvalResult(win_rate=0.5, mean_score=10.0, std_score=2.0, max_tile=2048, num_games=4, agent_name="x")
        with tempfile.TemporaryDirectory() as tmp:
            path = result.save_json(Path(tmp) / "nested" / "eval.json")
            self.assertEqual(path, Path(tmp) / "nested" / "eval.json")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result.to_dict())


@unittest.skipUnless(GAME_AVAILABLE, GAME_SKIP_REASON)
class TestEvaluation(unittest.TestCase):
    """evaluate_agent / play_one_game reproducibility on the real GAME env."""

    def test_derive_game_seed(self):
        seeds = [derive_game_seed(123, index) for index in range(50)]
        self.assertEqual(len(set(seeds)), 50)
        self.assertTrue(all(isinstance(value, int) and 0 <= value < 2**31 for value in seeds))
        self.assertEqual(seeds, [derive_game_seed(123, index) for index in range(50)])
        self.assertNotEqual(derive_game_seed(123, 0), derive_game_seed(124, 0))
        self.assertNotEqual(derive_game_seed(123, 0), derive_game_seed(123, 1))
        self.assertNotEqual(derive_game_seed(0, 0), derive_game_seed(0, 1))

    def test_play_one_game(self):
        env = Game2048Env()
        outcome = play_one_game(RandomAgent(seed=11), env, seed=42, record=True)
        self.assertEqual(outcome.agent_name, "random")
        self.assertEqual(outcome.score, env.score)
        self.assertEqual(outcome.moves, env.moves)
        self.assertEqual(outcome.max_tile, env.max_tile())
        self.assertEqual(outcome.max_exponent, outcome.max_tile.bit_length() - 1)
        self.assertTrue(env.is_terminal())
        self.assertEqual(len(outcome.steps), outcome.moves)
        self.assertEqual(outcome.score, sum(step["reward"] for step in outcome.steps))
        self.assertEqual(tuple(outcome.steps[0].keys()), STEP_RECORD_KEYS)
        self.assertEqual(outcome.won, outcome.max_tile >= config.WIN_TILE)
        # A fresh seeded agent and env replay the exact same game.
        replay = play_one_game(RandomAgent(seed=11), Game2048Env(), seed=42, record=True)
        self.assertEqual(replay.score, outcome.score)
        self.assertEqual(replay.moves, outcome.moves)
        self.assertEqual(replay.steps, outcome.steps)
        # Different seed -> different game; record=False -> no steps.
        other = play_one_game(RandomAgent(seed=11), Game2048Env(), seed=43)
        self.assertNotEqual((other.score, other.moves), (outcome.score, outcome.moves))
        self.assertIsNone(other.steps)

    def test_evaluate_agent_reproducible_and_seed_derivation(self):
        env = Game2048Env()
        result = evaluate_agent(RandomAgent(seed=11), env, 3, seed=123)
        again = evaluate_agent(RandomAgent(seed=11), env, 3, seed=123)
        for attribute in ("win_rate", "mean_score", "std_score", "max_tile", "num_games", "mean_moves", "agent_name", "seed"):
            self.assertEqual(getattr(result, attribute), getattr(again, attribute), attribute)
        self.assertEqual(result.seed, 123)
        self.assertEqual(result.agent_name, "random")
        self.assertEqual(result.num_games, 3)
        self.assertGreaterEqual(result.elapsed, 0.0)
        self.assertGreater(result.mean_moves, 0.0)
        self.assertGreaterEqual(result.win_rate, 0.0)
        self.assertLessEqual(result.win_rate, 1.0)
        # Replay the derived per-game seeds with one continuous RandomAgent stream.
        replay_agent = RandomAgent(seed=11)
        replay_env = Game2048Env()
        outcomes = [
            play_one_game(replay_agent, replay_env, seed=derive_game_seed(123, index))
            for index in range(3)
        ]
        scores = [outcome.score for outcome in outcomes]
        self.assertAlmostEqual(result.mean_score, sum(scores) / 3.0)
        self.assertAlmostEqual(result.std_score, statistics.stdev(scores))
        self.assertEqual(result.max_tile, max(outcome.max_tile for outcome in outcomes))
        self.assertAlmostEqual(result.mean_moves, sum(outcome.moves for outcome in outcomes) / 3.0)
        self.assertAlmostEqual(result.win_rate, sum(1 for outcome in outcomes if outcome.won) / 3.0)
        # Another base seed gives another game stream.
        other = evaluate_agent(RandomAgent(seed=11), env, 3, seed=124)
        self.assertEqual(other.seed, 124)
        self.assertNotEqual(
            (other.win_rate, other.mean_score, other.max_tile, other.mean_moves),
            (result.win_rate, result.mean_score, result.max_tile, result.mean_moves),
        )

    def test_evaluate_agent_with_deterministic_agent(self):
        agent = NtupleAgent(NTupleNetwork(), mode="afterstate", name="zero-afterstate")
        env = Game2048Env()
        first = evaluate_agent(agent, env, 2, seed=77)
        second = evaluate_agent(agent, env, 2, seed=77)
        self.assertEqual(first.agent_name, "zero-afterstate")
        self.assertEqual(first.num_games, 2)
        self.assertGreater(first.mean_moves, 0.0)
        for attribute in ("win_rate", "mean_score", "std_score", "max_tile", "mean_moves", "seed"):
            self.assertEqual(getattr(first, attribute), getattr(second, attribute), attribute)

    def test_evaluate_agent_progress_output(self):
        env = Game2048Env()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            result = evaluate_agent(RandomAgent(seed=1), env, 10, seed=5, progress=True)
        output = buffer.getvalue()
        self.assertIn("[evaluate]", output)
        self.assertIn("10/10", output)
        self.assertEqual(result.num_games, 10)
        self.assertEqual(result.seed, 5)

    def test_evaluate_agent_validation_and_duck_typed_agent(self):
        with self.assertRaises(ValueError):
            evaluate_agent(RandomAgent(seed=1), Game2048Env(), 0, seed=1)
        with self.assertRaises(ValueError):
            evaluate_agent(RandomAgent(seed=1), Game2048Env(), -2, seed=1)

        class FirstLegalAgent:
            """Duck-typed agent without a ``name`` attribute."""

            def choose_action(self, env):
                return env.legal_actions()[0]

        env = Game2048Env()
        outcome = play_one_game(FirstLegalAgent(), env, seed=5)
        self.assertEqual(outcome.agent_name, "FirstLegalAgent")
        self.assertGreater(outcome.moves, 0)
        result = evaluate_agent(FirstLegalAgent(), env, 1, seed=5)
        self.assertEqual(result.agent_name, "FirstLegalAgent")
        self.assertEqual(result.num_games, 1)
        self.assertEqual(result.win_rate, 1.0 if outcome.won else 0.0)


# --------------------------------------------------------------------------- #
# Logging helpers and TrainLogger
# --------------------------------------------------------------------------- #


class TestLoggingHelpers(unittest.TestCase):
    """timestamp / safe_name / format_duration / JSON helpers."""

    def test_timestamp_is_iso_with_timezone(self):
        stamp = timestamp()
        parsed = datetime.fromisoformat(stamp)
        self.assertIsNotNone(parsed.tzinfo)
        delta = abs((datetime.now().astimezone() - parsed).total_seconds())
        self.assertLess(delta, 10.0)

    def test_safe_name(self):
        self.assertEqual(safe_name("td-afterstate"), "td-afterstate")
        self.assertEqual(safe_name("  Q Learning / run 0 "), "Q_Learning_run_0")
        self.assertEqual(safe_name("a\\b:c*d?e"), "a_b_c_d_e")
        self.assertEqual(safe_name(""), "unnamed")
        self.assertEqual(safe_name("..."), "unnamed")

    def test_format_duration(self):
        self.assertEqual(format_duration(0), "0.00s")
        self.assertEqual(format_duration(12.3), "12.30s")
        self.assertEqual(format_duration(59.999), "60.00s")
        self.assertEqual(format_duration(60), "1m 00s")
        self.assertEqual(format_duration(65), "1m 05s")
        self.assertEqual(format_duration(3600), "1h 00m 00s")
        self.assertEqual(format_duration(3661), "1h 01m 01s")
        with self.assertRaises(ValueError):
            format_duration(-1.0)

    def test_save_load_json_with_numpy_paths_and_dataclasses(self):
        class Colour(IntEnum):
            RED = 1

        @dataclass
        class Point:
            x: int
            y: float

        result = EvalResult(win_rate=0.5, mean_score=10.0, std_score=1.0, max_tile=2048, num_games=2)
        payload = {
            "int": np.int64(7),
            "float": np.float64(1.5),
            "bool": np.bool_(True),
            "array": np.asarray([[1, 2], [3, 4]]),
            "path": Path("outputs") / "x.npz",
            "enum": Colour.RED,
            "point": Point(x=1, y=2.5),
            "result": result,
            "nested": {"values": [np.int32(1), np.float64(2.5)]},
            "none": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = save_json(payload, Path(tmp) / "deep" / "dir" / "data.json")
            self.assertTrue(path.exists())
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["data.json"])  # atomic, no tmp left
            loaded = load_json(path)
        self.assertEqual(loaded["int"], 7)
        self.assertEqual(loaded["float"], 1.5)
        self.assertIs(loaded["bool"], True)
        self.assertEqual(loaded["array"], [[1, 2], [3, 4]])
        self.assertEqual(loaded["path"], str(Path("outputs") / "x.npz"))
        self.assertEqual(loaded["enum"], 1)
        self.assertEqual(loaded["point"], {"x": 1, "y": 2.5})
        self.assertEqual(loaded["result"], result.to_dict())
        self.assertEqual(loaded["nested"]["values"], [1, 2.5])
        self.assertIsNone(loaded["none"])
        # load_json on a missing file surfaces FileNotFoundError.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_json(Path(tmp) / "missing.json")
            with tempfile.TemporaryDirectory() as inner:
                path = save_json({"x": 1}, Path(inner) / "compact.json", indent=None)
                self.assertEqual(load_json(path), {"x": 1})


class TestTrainLogger(unittest.TestCase):
    """Append-safe CSV + JSON training logs."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    @staticmethod
    def _result(win_rate=0.5, mean_score=100.0, std_score=10.0, max_tile=2048, num_games=10, agent_name="td-afterstate"):
        return EvalResult(
            win_rate=win_rate,
            mean_score=mean_score,
            std_score=std_score,
            max_tile=max_tile,
            num_games=num_games,
            mean_moves=120.5,
            agent_name=agent_name,
            elapsed=1.0,
            seed=7,
        )

    def test_init_layout_and_metadata(self):
        logger = TrainLogger("td-afterstate", run=2, log_dir=self.tmp, metadata={"alpha": 0.0025, "seed": 42})
        self.assertEqual(logger.algorithm, "td-afterstate")
        self.assertEqual(logger.run, 2)
        self.assertEqual(logger.run_tag, "run02")
        self.assertEqual(logger.csv_path, self.tmp / "td-afterstate_run02.csv")
        self.assertEqual(logger.json_path, self.tmp / "td-afterstate_run02.json")
        self.assertEqual(logger.csv_path.read_text(encoding="utf-8"), ",".join(TRAIN_CSV_HEADER) + "\n")
        self.assertEqual(len(logger), 0)
        self.assertIsNone(logger.last_row)
        self.assertEqual(logger.evaluations, [])
        metadata = json.loads(logger.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["algorithm"], "td-afterstate")
        self.assertEqual(metadata["run"], 2)
        self.assertEqual(metadata["status"], "running")
        self.assertIn("created_at", metadata)
        self.assertIn("updated_at", metadata)
        self.assertEqual(metadata["csv_path"], str(logger.csv_path))
        self.assertEqual(metadata["json_path"], str(logger.json_path))
        self.assertEqual(metadata["config"], {"alpha": 0.0025, "seed": 42})
        self.assertEqual(metadata["evaluations"], [])
        self.assertIsNone(metadata["final"])
        self.assertEqual(metadata["num_evaluations"], 0)
        self.assertNotIn("win_rate", metadata)

    def test_log_eval_appends_csv_and_updates_json(self):
        logger = TrainLogger("q-learning", run=0, log_dir=self.tmp, metadata={"alpha": 0.0025, "run_label": "pilot"})
        first = self._result(win_rate=0.25, mean_score=1234.5, std_score=56.25, max_tile=1024, num_games=20, agent_name="q-learning")
        row = logger.log_eval(25000, first, 12.5)
        expected_row = {
            "trained_games": 25000,
            "win_rate": 0.25,
            "mean_score": 1234.5,
            "std_score": 56.25,
            "max_tile": 1024,
            "eval_games": 20,
            "cpu_time_seconds": 12.5,
        }
        self.assertEqual(row, expected_row)
        self.assertEqual(logger.last_row, expected_row)
        self.assertEqual(logger.evaluations, [expected_row])
        self.assertEqual(len(logger), 1)
        lines = logger.csv_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "trained_games,win_rate,mean_score,std_score,max_tile,eval_games,cpu_time_seconds")
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1].split(","), ["25000", "0.25", "1234.5", "56.25", "1024", "20", "12.5"])
        parsed = read_training_csv(logger.csv_path)
        self.assertEqual(parsed, [expected_row])
        self.assertIsInstance(parsed[0]["trained_games"], int)
        self.assertIsInstance(parsed[0]["max_tile"], int)
        self.assertIsInstance(parsed[0]["eval_games"], int)
        self.assertIsInstance(parsed[0]["win_rate"], float)
        metadata = json.loads(logger.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["final"], expected_row)
        self.assertEqual(metadata["evaluations"], [expected_row])
        self.assertEqual(metadata["num_evaluations"], 1)
        self.assertEqual(metadata["status"], "running")
        for key, value in expected_row.items():
            self.assertEqual(metadata[key], value)
        # Second row as a dictionary, third via EvalResult.from_dict aliases.
        second = logger.log_eval(50000, {"win_rate": 0.5, "mean_score": 10.0, "std_score": 1.0, "max_tile": 2048, "num_games": 5}, 20.0)
        third = logger.log_eval(75000, EvalResult.from_dict({"win_rate": 0.75, "mean_score": 99.0, "std_score": 2.0, "max_tile": 4096, "eval_games": 40}), 30.0)
        self.assertEqual(second["eval_games"], 5)
        self.assertEqual(third["eval_games"], 40)
        self.assertEqual(len(logger), 3)
        self.assertEqual(len(read_training_csv(logger.csv_path)), 3)
        metadata = json.loads(logger.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["final"]["trained_games"], 75000)
        self.assertEqual(metadata["win_rate"], 0.75)
        self.assertEqual(metadata["mean_score"], 99.0)
        self.assertEqual(len(metadata["evaluations"]), 3)
        self.assertEqual(metadata["config"]["run_label"], "pilot")

    def test_finalize_with_and_without_result(self):
        logger = TrainLogger("td-state", run=3, log_dir=self.tmp, metadata={"alpha": 0.0025})
        logger.log_eval(1000, self._result(win_rate=0.1, mean_score=5.0, num_games=4), 5.0)
        # finalize(result=...) logs the result using the last row's game/cpu counters.
        path = logger.finalize(result=self._result(win_rate=0.9, mean_score=50.0, max_tile=4096, num_games=8), note="done", promoted=True)
        self.assertEqual(path, logger.json_path)
        metadata = json.loads(logger.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["status"], "completed")
        self.assertIn("finished_at", metadata)
        self.assertEqual(metadata["extra"], {"note": "done", "promoted": True})
        self.assertEqual(len(metadata["evaluations"]), 2)
        self.assertEqual(metadata["final"]["trained_games"], 1000)
        self.assertEqual(metadata["final"]["cpu_time_seconds"], 5.0)
        self.assertEqual(metadata["final"]["win_rate"], 0.9)
        self.assertEqual(metadata["max_tile"], 4096)
        self.assertEqual(len(read_training_csv(logger.csv_path)), 2)
        # finalize() with an explicit trained_games/cpu_time logs a new final row.
        logger.finalize(result=self._result(win_rate=1.0, mean_score=60.0, num_games=8), trained_games=2000, cpu_time_seconds=9.5)
        metadata = json.loads(logger.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["final"]["trained_games"], 2000)
        self.assertEqual(metadata["final"]["cpu_time_seconds"], 9.5)
        self.assertEqual(len(metadata["evaluations"]), 3)
        # A second finalize() without a result only rewrites metadata.
        logger.finalize(extra_flag="ok")
        metadata = json.loads(logger.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["extra"]["extra_flag"], "ok")
        self.assertEqual(len(metadata["evaluations"]), 3)

    def test_resume_appends_and_merges_metadata(self):
        logger = TrainLogger("td-state", run=1, log_dir=self.tmp, metadata={"alpha": 0.0025, "seed": 1, "note": "first"})
        r1 = self._result(win_rate=0.1, mean_score=5.0, num_games=4)
        r2 = self._result(win_rate=0.2, mean_score=10.0, num_games=4)
        r3 = self._result(win_rate=0.3, mean_score=15.0, num_games=4)
        logger.log_eval(1000, r1, 5.0)
        logger.log_eval(2000, r2, 10.0)
        logger.finalize(note="done")
        created_at = logger.created_at
        finished_at = json.loads(logger.json_path.read_text(encoding="utf-8"))["finished_at"]
        resumed = TrainLogger("td-state", run=1, log_dir=self.tmp, metadata={"alpha": 0.01, "extra_key": "x"})
        self.assertEqual(len(resumed), 2)
        self.assertEqual(resumed.evaluations, logger.evaluations)
        self.assertEqual(resumed.created_at, created_at)
        self.assertEqual(resumed.config["alpha"], 0.01)  # new metadata overrides
        self.assertEqual(resumed.config["seed"], 1)  # existing keys preserved
        self.assertEqual(resumed.config["note"], "first")
        self.assertEqual(resumed.config["extra_key"], "x")
        old_meta = json.loads(resumed.json_path.read_text(encoding="utf-8"))
        self.assertEqual(old_meta["status"], "completed")
        self.assertEqual(old_meta["finished_at"], finished_at)
        # Appending after resume continues the same CSV without duplicating the header.
        row = resumed.log_eval(3000, r3, 15.0)
        self.assertEqual(row["trained_games"], 3000)
        lines = resumed.csv_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0], ",".join(TRAIN_CSV_HEADER))
        self.assertEqual(len(read_training_csv(resumed.csv_path)), 3)
        metadata = json.loads(resumed.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["status"], "running")
        self.assertNotIn("finished_at", metadata)
        self.assertEqual(metadata["final"]["trained_games"], 3000)
        self.assertEqual(metadata["config"]["alpha"], 0.01)
        self.assertEqual(len(metadata["evaluations"]), 3)
        resumed.finalize(note="resumed")
        self.assertEqual(json.loads(resumed.json_path.read_text(encoding="utf-8"))["status"], "completed")

    def test_resume_rebuilds_missing_or_corrupt_json(self):
        logger = TrainLogger("td-afterstate", run=4, log_dir=self.tmp, metadata={"alpha": 0.0025})
        result = self._result(win_rate=0.5, mean_score=100.0, num_games=10)
        logger.log_eval(100, result, 1.0)
        # Corrupt JSON: the CSV remains the source of truth and JSON is rebuilt.
        logger.json_path.write_text("{broken json", encoding="utf-8")
        rebuilt = TrainLogger("td-afterstate", run=4, log_dir=self.tmp, metadata={"alpha": 0.0025})
        self.assertEqual(len(rebuilt), 1)
        self.assertEqual(rebuilt.last_row["trained_games"], 100)
        metadata = json.loads(rebuilt.json_path.read_text(encoding="utf-8"))
        self.assertEqual(len(metadata["evaluations"]), 1)
        self.assertEqual(metadata["final"]["trained_games"], 100)
        self.assertEqual(metadata["config"], {"alpha": 0.0025})
        # Missing JSON: rebuilt from CSV as well.
        rebuilt.json_path.unlink()
        rebuilt_again = TrainLogger("td-afterstate", run=4, log_dir=self.tmp)
        self.assertEqual(len(rebuilt_again), 1)
        self.assertTrue(rebuilt_again.json_path.exists())
        self.assertEqual(json.loads(rebuilt_again.json_path.read_text(encoding="utf-8"))["final"]["trained_games"], 100)

    def test_fresh_logger_overwrites_existing_run(self):
        logger = TrainLogger("td-afterstate", run=5, log_dir=self.tmp, metadata={"alpha": 0.0025})
        logger.log_eval(100, self._result(), 1.0)
        logger.finalize(note="old")
        fresh = TrainLogger("td-afterstate", run=5, log_dir=self.tmp, metadata={"alpha": 0.005}, resume=False)
        self.assertEqual(len(fresh), 0)
        self.assertEqual(fresh.csv_path.read_text(encoding="utf-8"), ",".join(TRAIN_CSV_HEADER) + "\n")
        metadata = json.loads(fresh.json_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["evaluations"], [])
        self.assertIsNone(metadata["final"])
        self.assertEqual(metadata["status"], "running")
        self.assertEqual(metadata["config"], {"alpha": 0.005})
        self.assertNotIn("extra", metadata)
        fresh.log_eval(50, self._result(num_games=2), 0.5)
        self.assertEqual(len(read_training_csv(fresh.csv_path)), 1)

    def test_validation_and_malformed_logs(self):
        with self.assertRaises(ValueError):
            TrainLogger("nope", log_dir=self.tmp)
        with self.assertRaises(ValueError):
            TrainLogger("td-state", run=-1, log_dir=self.tmp)
        logger = TrainLogger("td-state", run=0, log_dir=self.tmp)
        good = {"win_rate": 0.5, "mean_score": 1.0, "std_score": 0.5, "max_tile": 1024, "num_games": 2}
        with self.assertRaises(ValueError):
            logger.log_eval(-1, good, 1.0)
        with self.assertRaises(ValueError):
            logger.log_eval(1, good, -0.5)
        with self.assertRaises(ValueError):
            logger.log_eval(1, {**good, "win_rate": 1.5}, 1.0)
        with self.assertRaises(ValueError):
            logger.log_eval(1, {**good, "win_rate": -0.1}, 1.0)
        with self.assertRaises(ValueError):
            logger.log_eval(1, {"mean_score": 1.0, "std_score": 0.5, "max_tile": 1024}, 1.0)
        with self.assertRaises(ValueError):
            logger.log_eval(1, {**good, "num_games": -3}, 1.0)
        with self.assertRaises(ValueError):
            logger.log_eval(1, object(), 1.0)
        # Malformed existing logs are rejected with clear errors.
        bad_header = self.tmp / "q-learning_run00.csv"
        bad_header.write_text("wrong,header\n1,2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            TrainLogger("q-learning", run=0, log_dir=self.tmp)
        bad_row = self.tmp / "q-learning_run01.csv"
        bad_row.write_text(",".join(TRAIN_CSV_HEADER) + "\n1,2,3\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            TrainLogger("q-learning", run=1, log_dir=self.tmp)
        bad_value = self.tmp / "manual-bad.csv"
        bad_value.write_text(",".join(TRAIN_CSV_HEADER) + "\nnotanint,0.5,1.0,0.5,1024,2,1.0\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            read_training_csv(bad_value)
        with self.assertRaises(FileNotFoundError):
            read_training_csv(self.tmp / "missing.csv")
        header_only = self.tmp / "header-only.csv"
        header_only.write_text(",".join(TRAIN_CSV_HEADER) + "\n", encoding="utf-8")
        self.assertEqual(read_training_csv(header_only), [])
        # A UTF-8 BOM (e.g. from a spreadsheet re-save) is tolerated.
        bom_csv = self.tmp / "bom.csv"
        bom_csv.write_text(",".join(TRAIN_CSV_HEADER) + "\n100,0.5,10.0,2.0,2048,4,1.5\n", encoding="utf-8-sig")
        self.assertEqual(read_training_csv(bom_csv)[0]["trained_games"], 100)
        # The failed log_eval calls above left the logger empty.
        self.assertEqual(len(logger), 0)


# --------------------------------------------------------------------------- #
# Integration with the real GAME environment
# --------------------------------------------------------------------------- #


@unittest.skipUnless(GAME_AVAILABLE, GAME_SKIP_REASON)
class TestGameIntegration(unittest.TestCase):
    """NtupleAgent / learners on the real GAME game core."""

    def test_afterstate_mode_on_real_board(self):
        exps = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        view = Game2048Env.from_board(Board.from_exponents(exps))
        legal = view.legal_actions()
        self.assertEqual(legal, [Action.RIGHT, Action.DOWN])
        net = NTupleNetwork()
        for action in legal:
            address = net.addresses(view.afterstate(action)[0])[0]
            net.weights[0, address] = 10.0 if action == Action.DOWN else 1.0
        agent = NtupleAgent(net, mode="afterstate")
        values = agent.action_values(view)
        self.assertEqual(values, {Action.RIGHT: 1.0, Action.DOWN: 10.0})
        self.assertEqual(agent.choose_action(view), Action.DOWN)

    def test_q_mode_on_real_board(self):
        exps = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        view = Game2048Env.from_board(Board.from_exponents(exps))
        q = QValueFunctions()
        address = q.addresses(exps)[0]
        q.weights[int(Action.DOWN), 0, address] = 5.0
        agent = NtupleAgent(q, mode="q")
        values = agent.action_values(view)
        self.assertEqual(values, {Action.RIGHT: 0.0, Action.DOWN: 5.0})
        self.assertEqual(agent.choose_action(view), Action.DOWN)

    def test_state_mode_on_real_board(self):
        # Two 2-tiles at the top and bottom of column 0: UP and DOWN merge (reward 4),
        # RIGHT slides them (reward 0).  With all weights = 1 every board has V = 17,
        # and every successor here is non-terminal, so EVALUATE = reward + 17.
        exps = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
        view = Game2048Env.from_board(Board.from_exponents(exps))
        legal = view.legal_actions()
        self.assertEqual(legal, [Action.UP, Action.RIGHT, Action.DOWN])
        net = NTupleNetwork()
        net.weights[:] = 1.0
        agent = NtupleAgent(net, mode="state")
        values = agent.action_values(view)
        for action in legal:
            afterstate, reward = view.afterstate(action)
            next_states = view.possible_next_states(afterstate)
            self.assertTrue(all(not board.is_terminal() for _, board in next_states))
            self.assertAlmostEqual(values[action], float(reward) + 17.0)
        self.assertAlmostEqual(values[Action.UP], 21.0, places=9)
        self.assertAlmostEqual(values[Action.RIGHT], 17.0, places=9)
        self.assertAlmostEqual(values[Action.DOWN], 21.0, places=9)
        self.assertEqual(agent.choose_action(view), Action.UP)  # tie -> first canonical

    def test_state_mode_skips_terminal_successors_on_real_board(self):
        # LEFT gives an afterstate with one empty cell whose 2-tile branch is terminal
        # (0.9 probability); that branch must contribute V = 0.
        exps = [[1, 2, 3, 4], [2, 3, 4, 1], [3, 4, 1, 3], [0, 4, 1, 3]]
        view = Game2048Env.from_board(Board.from_exponents(exps))
        afterstate, reward = view.afterstate(Action.LEFT)
        next_states = view.possible_next_states(afterstate)
        self.assertEqual(len(next_states), 2)
        self.assertTrue(all(board.is_terminal() for _, board in next_states))
        net = NTupleNetwork()
        net.weights[:] = 100.0  # V(board) = 1700 for every board
        self.assertAlmostEqual(net.evaluate(TERM_HI), 1700.0)
        agent = NtupleAgent(net, mode="state")
        values = agent.action_values(view)
        # LEFT: reward 0 + 0 (both terminal) = 0; other actions have non-terminal successors.
        self.assertAlmostEqual(values[Action.LEFT], float(reward))
        self.assertEqual(reward, 0)
        self.assertEqual(agent.choose_action(view), Action.UP)
        self.assertGreater(values[Action.UP], values[Action.LEFT])

    def test_reference_learners_on_real_env(self):
        env = Game2048Env(seed=0)
        outcome = RandomAgent(seed=3).play_episode(env, seed=0, record=True)
        self.assertEqual(outcome.score, env.score)
        self.assertEqual(outcome.moves, env.moves)
        self.assertEqual(len(outcome.steps), outcome.moves)
        self.assertTrue(env.is_terminal())
        for learner_cls, value_fn in [
            (TDAfterstateLearner, NTupleNetwork()),
            (TDStateLearner, NTupleNetwork()),
            (QLearner, QValueFunctions()),
        ]:
            env = Game2048Env()
            learner = learner_cls(value_fn, alpha=config.ALPHA)
            out = learner.play_episode(env, learn=True, record=True, seed=0)
            self.assertEqual(out.agent_name, learner.name)
            self.assertEqual(out.score, env.score)
            self.assertEqual(out.moves, env.moves)
            self.assertEqual(out.max_tile, env.max_tile())
            self.assertEqual(len(out.steps), out.moves)
            self.assertTrue(env.is_terminal())
            self.assertGreater(float(np.abs(value_fn.weights).sum()), 0.0)
            self.assertIsNotNone(out.steps[0]["afterstate"])
            self.assertIsInstance(out.steps[0]["state"], list)
            self.assertIsInstance(out.steps[0]["next_state"], list)


# --------------------------------------------------------------------------- #
# Cross-check: pure-Python reference vs Lead's fast Numba kernels
# --------------------------------------------------------------------------- #

_MASK64 = (1 << 64) - 1
_Q_STRIDE = 17 * 50_625


def _splitmix64(state):
    """Pure-Python SplitMix64 matching ``kernels._next_rand``."""
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return state, z


def _add_random_tile_exps(exponents, state):
    """Place one random tile exactly like ``kernels.add_random_tile_nb``."""
    flat = [int(value) for row in exponents for value in row]
    empty_cells = [index for index, value in enumerate(flat) if value == 0]
    state, draw = _splitmix64(state)
    cell = empty_cells[draw % len(empty_cells)]
    state, draw2 = _splitmix64(state)
    flat[cell] = 2 if (draw2 % 10) == 0 else 1
    return [flat[row * 4 : (row + 1) * 4] for row in range(4)], state


def _encode_board(exponents):
    """Pack a 4x4 exponent grid into a 64-bit integer (4-bit nibbles, row-major)."""
    bits = 0
    for row in range(4):
        for col in range(4):
            bits |= (int(exponents[row][col]) & 0xF) << (4 * (4 * row + col))
    return bits


def _decode_board(bits):
    """Unpack a 64-bit nibble board into a 4x4 exponent grid."""
    return [[(int(bits) >> (4 * (4 * row + col))) & 0xF for col in range(4)] for row in range(4)]


class KernelRngEnv:
    """GAME-rules env whose random tiles follow the kernels' SplitMix64 stream.

    Used only to drive the pure-Python reference learners through exactly the
    same game as ``train_*_batch`` so final weights can be compared bit-for-bit
    (up to floating-point rounding).
    """

    def __init__(self):
        self._rng_state = 0
        self._board = Board()
        self._score = 0
        self._moves = 0
        self._won = False

    def reset(self, seed=None):
        state = 0 if seed is None else int(seed) & _MASK64
        exponents = [[0] * 4 for _ in range(4)]
        exponents, state = _add_random_tile_exps(exponents, state)
        exponents, state = _add_random_tile_exps(exponents, state)
        self._rng_state = state
        self._board = Board.from_exponents(exponents)
        self._score = 0
        self._moves = 0
        self._won = self._board.max_tile() >= config.WIN_TILE
        return self.state()

    def state(self):
        return np.asarray(self._board.to_exponents(), dtype=np.int8)

    def board_exponents(self):
        return self.state()

    def legal_actions(self):
        board = self._board
        return [action for action in range(4) if board.afterstate(action)[0].grid != board.grid]

    def afterstate(self, action):
        board, reward = self._board.afterstate(int(action))
        return board, int(reward)

    def possible_next_states(self, afterstate):
        return game_possible_next_states(afterstate)

    def step(self, action):
        afterstate, reward = self.afterstate(action)
        exponents, self._rng_state = _add_random_tile_exps(afterstate.to_exponents(), self._rng_state)
        self._board = Board.from_exponents(exponents)
        self._score += reward
        self._moves += 1
        self._won = self._won or self._board.max_tile() >= config.WIN_TILE
        return StepOutcome(
            moved=True,
            reward=reward,
            score=self._score,
            win=self._won,
            over=self._board.is_terminal(),
            board=self._board,
            max_tile=self._board.max_tile(),
            moves=self._moves,
            action=int(action),
        )

    def is_terminal(self):
        return self._board.is_terminal()

    def max_tile(self):
        return self._board.max_tile()

    @property
    def score(self):
        return self._score

    @property
    def moves(self):
        return self._moves


@unittest.skipUnless(GAME_AVAILABLE and KERNELS_AVAILABLE, KERNEL_SKIP_REASON)
class TestReferenceKernelParity(unittest.TestCase):
    """Reference NTupleNetwork / NtupleAgent / TD learners vs fast kernels."""

    @classmethod
    def setUpClass(cls):
        cls.tables = get_tables()
        cls.kwargs = table_kwargs()
        cls.rule_boards = [
            [[1, 2, 3, 4], [0, 0, 0, 0], [5, 6, 7, 8], [9, 10, 11, 12]],
            [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 2, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]],
            [[1, 2, 3, 4], [2, 3, 4, 1], [3, 4, 1, 3], [0, 4, 1, 3]],
            [[1, 4, 8, 4], [3, 5, 6, 3], [1, 4, 5, 2], [1, 5, 3, 1]],
            [[0] * 4 for _ in range(4)],
        ]
        # Add real boards reached by seeded GAME games.
        for seed in (1, 2, 3):
            game = Game2048(seed=seed)
            for _ in range(8):
                cls.rule_boards.append(game.board.to_exponents())
                actions = game.legal_actions()
                if not actions:
                    break
                game.move(actions[seed % len(actions)])
        cls.addresses_boards = cls.rule_boards + [
            [[15, 14, 13, 12], [11, 10, 9, 8], [7, 6, 5, 4], [3, 2, 1, 0]],  # exponents 15 clamp to 14
            [[14, 14, 14, 14], [14, 14, 14, 14], [14, 14, 14, 14], [14, 14, 14, 14]],
        ]

    # -- helpers -----------------------------------------------------------
    def _kernel_addresses(self, exponents):
        addrs = np.empty(17, dtype=np.int64)
        kernels._fill_addrs(
            np.uint64(_encode_board(exponents)),
            self.tables["row_index"],
            self.tables["square_index"],
            addrs,
        )
        return addrs

    def _kernel_afterstate_candidates(self, flat, exponents):
        cand_b = np.empty(4, dtype=np.uint64)
        cand_rw = np.empty(4, dtype=np.int64)
        cand_val = np.empty(4, dtype=np.float64)
        cand_ok = np.empty(4, dtype=np.bool_)
        cand_addrs = np.empty((4, 17), dtype=np.int64)
        best = kernels._fill_after_candidates(
            flat,
            np.uint64(_encode_board(exponents)),
            self.kwargs["row_left"],
            self.kwargs["row_right"],
            self.kwargs["row_index"],
            self.kwargs["square_index"],
            cand_b,
            cand_rw,
            cand_val,
            cand_ok,
            cand_addrs,
        )
        return int(best), cand_ok.copy(), cand_rw.copy(), cand_val.copy()

    def _kernel_q_values(self, flat, exponents):
        addrs = self._kernel_addresses(exponents)
        return np.asarray(
            [float(kernels._eval_addrs_net(flat, action * _Q_STRIDE, addrs)) for action in range(4)],
            dtype=float,
        )

    def _kernel_tdstate_candidates(self, flat, exponents):
        q_val = np.empty(4, dtype=np.float64)
        q_ok = np.empty(4, dtype=np.bool_)
        q_after = np.empty(4, dtype=np.uint64)
        q_after_rw = np.empty(4, dtype=np.int64)
        best = kernels._td_fill_candidates(
            flat,
            np.uint64(_encode_board(exponents)),
            self.kwargs["row_left"],
            self.kwargs["row_right"],
            self.kwargs["empty_count"],
            self.kwargs["row_index"],
            self.kwargs["square_index"],
            self.kwargs["tuple_cells"],
            self.kwargs["tuple_powers"],
            q_val,
            q_ok,
            q_after,
            q_after_rw,
        )
        return int(best), q_ok.copy(), q_val.copy(), q_after_rw.copy()

    # -- fixed-board parity ------------------------------------------------
    def test_tuple_addresses_and_values_match_kernel(self):
        rng = np.random.default_rng(2024)
        net_weights = rng.normal(scale=0.05, size=(17, 50_625))
        q_weights = rng.normal(scale=0.05, size=(4, 17, 50_625))
        net = NTupleNetwork(weights=net_weights)
        q = QValueFunctions(weights=q_weights)
        net_flat = flat_from_weights(net_weights)
        q_flat = flat_from_weights(q_weights)
        for exponents in self.addresses_boards:
            expected_addrs = net.addresses(exponents)
            kernel_addrs = self._kernel_addresses(exponents)
            np.testing.assert_array_equal(kernel_addrs, expected_addrs)
            kernel_net_value = float(kernels._eval_addrs(net_flat, kernel_addrs))
            self.assertAlmostEqual(net.evaluate(exponents), kernel_net_value, places=10)
            q_values = q.evaluate(exponents)
            for action in range(4):
                kernel_q = float(kernels._eval_addrs_net(q_flat, action * _Q_STRIDE, kernel_addrs))
                self.assertAlmostEqual(q_values[action], kernel_q, places=10)

    def test_apply_move_matches_game_afterstate(self):
        for exponents in self.rule_boards:
            board = Board.from_exponents(exponents)
            bits = np.uint64(_encode_board(exponents))
            for action in range(4):
                kernel_board, kernel_reward = kernels.apply_move_nb(
                    bits, action, self.kwargs["row_left"], self.kwargs["row_right"]
                )
                game_board, game_reward = board.afterstate(action)
                self.assertEqual(_decode_board(kernel_board), game_board.to_exponents())
                self.assertEqual(int(kernel_reward), game_reward)

    def test_afterstate_action_selection_matches_kernel(self):
        rng = np.random.default_rng(7)
        weights = rng.normal(scale=0.05, size=(17, 50_625))
        net = NTupleNetwork(weights=weights)
        flat = flat_from_weights(weights)
        agent = NtupleAgent(net, mode="afterstate")
        for exponents in self.rule_boards:
            view = Game2048Env.from_board(Board.from_exponents(exponents))
            best, ok, rewards, values = self._kernel_afterstate_candidates(flat, exponents)
            agent_values = agent.action_values(view)
            legal = view.legal_actions()
            if not legal:
                self.assertEqual(agent_values, {})
                self.assertEqual(best, -1)
                continue
            self.assertEqual(len(agent_values), len(legal))
            for action in legal:
                self.assertTrue(ok[int(action)])
                expected = float(rewards[int(action)]) + float(values[int(action)] - rewards[int(action)])
                self.assertAlmostEqual(agent_values[action], expected, places=9)
            self.assertEqual(agent.choose_action(view), best)
        # Zero weights: ties resolve to the first action in canonical order.
        zero_flat = np.zeros(17 * 50_625, dtype=np.float64)
        zero_agent = NtupleAgent(NTupleNetwork(), mode="afterstate")
        for exponents in (self.rule_boards[1], self.rule_boards[2], self.rule_boards[3]):
            view = Game2048Env.from_board(Board.from_exponents(exponents))
            best, _, _, _ = self._kernel_afterstate_candidates(zero_flat, exponents)
            self.assertEqual(zero_agent.choose_action(view), best)

    def test_q_action_selection_matches_kernel(self):
        rng = np.random.default_rng(11)
        weights = rng.normal(scale=0.05, size=(4, 17, 50_625))
        q = QValueFunctions(weights=weights)
        flat = flat_from_weights(weights)
        agent = NtupleAgent(q, mode="q")
        for exponents in self.rule_boards:
            view = Game2048Env.from_board(Board.from_exponents(exponents))
            legal = view.legal_actions()
            kernel_q = self._kernel_q_values(flat, exponents)
            agent_values = agent.action_values(view)
            for action in legal:
                self.assertAlmostEqual(agent_values[action], float(kernel_q[int(action)]), places=9)
            # Kernel tie-break: first legal action with a strict maximum in order 0..3.
            expected_action = -1
            best_value = float("-inf")
            for action in sorted(int(a) for a in legal):
                if kernel_q[action] > best_value:
                    best_value = kernel_q[action]
                    expected_action = action
            if expected_action >= 0:
                self.assertEqual(agent.choose_action(view), expected_action)
            else:
                with self.assertRaises(ValueError):
                    agent.choose_action(view)
        # Zero Q values tie -> first legal action.
        zero_agent = NtupleAgent(QValueFunctions(), mode="q")
        for exponents in self.rule_boards:
            view = Game2048Env.from_board(Board.from_exponents(exponents))
            legal = view.legal_actions()
            if legal:
                self.assertEqual(zero_agent.choose_action(view), int(legal[0]))

    def test_tdstate_evaluate_and_terminal_successors_match_kernel(self):
        rng = np.random.default_rng(13)
        weights = rng.normal(scale=0.05, size=(17, 50_625))
        net = NTupleNetwork(weights=weights)
        flat = flat_from_weights(weights)
        agent = NtupleAgent(net, mode="state")
        # Include boards whose afterstates have exactly one empty cell and terminal
        # successors (the last two crafted/late-game boards), so V(terminal)=0 is
        # exercised against the kernel.
        boards = list(self.rule_boards) + [
            [[1, 2, 3, 4], [2, 3, 4, 1], [3, 4, 1, 3], [4, 1, 3, 0]],
        ]
        terminal_cases = 0
        for exponents in boards:
            view = Game2048Env.from_board(Board.from_exponents(exponents))
            legal = view.legal_actions()
            best, ok, kernel_values, kernel_rewards = self._kernel_tdstate_candidates(flat, exponents)
            agent_values = agent.action_values(view)
            if not legal:
                self.assertEqual(agent_values, {})
                self.assertEqual(best, -1)
                continue
            for action in legal:
                self.assertTrue(ok[int(action)])
                self.assertAlmostEqual(agent_values[action], float(kernel_values[int(action)]), places=8)
                afterstate, _ = view.afterstate(action)
                empty_count = sum(1 for row in afterstate.to_exponents() for value in row if value == 0)
                if empty_count == 1:
                    branches = view.possible_next_states(afterstate)
                    if any(board.is_terminal() for _, board in branches):
                        terminal_cases += 1
            self.assertEqual(agent.choose_action(view), best)
        self.assertGreater(terminal_cases, 0, "test must exercise terminal-successor cases")

    # -- full-game weight parity -------------------------------------------
    def _compare_one_game(self, algorithm, learner_cls, value_fn, kernel_fn, seed):
        alpha = config.ALPHA
        flat = zero_weights(algorithm)
        rng = np.array([seed], dtype=np.uint64)
        scores = np.empty(1, dtype=np.int64)
        max_exponents = np.empty(1, dtype=np.int64)
        moves = np.empty(1, dtype=np.int64)
        kernel_fn(flat, alpha, rng, 1, scores, max_exponents, moves, **self.kwargs)
        env = KernelRngEnv()
        learner = learner_cls(value_fn, alpha=alpha, epsilon=0.0)
        outcome = learner.play_episode(env, learn=True, seed=seed, reset=True)
        self.assertEqual(outcome.score, int(scores[0]), f"{algorithm} seed {seed}: score")
        self.assertEqual(outcome.moves, int(moves[0]), f"{algorithm} seed {seed}: moves")
        self.assertEqual(outcome.max_tile, 1 << int(max_exponents[0]), f"{algorithm} seed {seed}: max_tile")
        self.assertEqual(env._rng_state, int(rng[0]), f"{algorithm} seed {seed}: rng state")
        reference = flat_from_weights(value_fn.weights)
        np.testing.assert_allclose(
            reference, flat, rtol=1e-12, atol=1e-12, err_msg=f"{algorithm} seed {seed}: weights"
        )

    def test_full_game_parity_td_afterstate(self):
        for seed in (1, 12345):
            self._compare_one_game(
                "td-afterstate",
                TDAfterstateLearner,
                NTupleNetwork(),
                kernels.train_afterstate_batch,
                seed,
            )

    def test_full_game_parity_q_learning(self):
        for seed in (1, 12345):
            self._compare_one_game(
                "q-learning",
                QLearner,
                QValueFunctions(),
                kernels.train_q_batch,
                seed,
            )

    def test_full_game_parity_td_state(self):
        # Includes seeds whose games hit afterstates with terminal successors.
        for seed in (1, 3, 7, 42, 12345, 777, 20240614):
            self._compare_one_game(
                "td-state",
                TDStateLearner,
                NTupleNetwork(),
                kernels.train_tdstate_batch,
                seed,
            )


if __name__ == "__main__":
    unittest.main()
