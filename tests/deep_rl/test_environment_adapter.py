"""Tests for the fast adapter around the existing 2014 game kernels.

``FastGameEnv`` must reproduce the exact rules of the standalone
``GAME.game2048`` engine (and of ``src.common.envs.Game2048Env``) while using the
completed 2014 Numba primitives (``apply_move_nb``, ``add_random_tile_nb``,
``is_terminal_nb``, ``max_exponent``) and the SplitMix64 spawn stream.

Covered here:

* ``legal_actions`` / ``get_afterstate`` / reward / terminal / max tile match
  GAME for thousands of random boards and all four actions;
* ``score == sum(rewards)``, ``moves``, ``max_tile``, win latch at 2048 and
  continuing after 2048, illegal actions consume no RNG / do not spawn;
* seed determinism (initial board, reset(seed), continuing stream);
* spawn protocol: 2 with p=0.9 / 4 with p=0.1, uniform empty cell, matching the
  pure-Python SplitMix64 reference in ``src.deep_rl.rng``;
* the inherited 4-bit board limit (max tile 32768): an attempted
  32768+32768 merge raises ``TileOverflowError`` instead of corrupting;
* batched rollout kernels (``src.deep_rl.rollout``): encoding, candidate
  enumeration, masked selection, executed transitions and the lock-step
  greedy evaluation functions against sequential ``FastGameEnv`` references.
"""

from __future__ import annotations

import random
import sys
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from GAME.game2048 import Board as GameBoard
from GAME.game2048 import Game2048
from src.deep_rl.agents.common import select_best_action
from src.deep_rl.encoding import encode_exponents_batch
from src.deep_rl.env_adapter import (
    FastGameEnv,
    TileOverflowError,
    action_to_name,
    afterstate_nb,
    board_exponents_flat,
    board_from_exponents_nb,
    board_is_terminal,
    board_max_tile,
    board_to_exponents_nb,
    board_to_observation,
    initial_board_nb,
    legal_action_mask_from_board,
    legal_actions_from_board,
    legal_mask_nb,
    observation_to_board,
)
from src.deep_rl.interfaces import (
    BoardObservation,
    GameEnvPort,
    IllegalActionError,
    StepResult,
)
from src.deep_rl.rng import splitmix64_next, u64, uniform_unit_float
from src.deep_rl.targets import epsilon_for_env_steps
from src.common.envs import Game2048Env
from src.common.game_rules import _next_rand as splitmix64_next_nb
from src.common.game_rules import (
    add_random_tile_nb,
    apply_move_nb,
    get_game_tables as get_tables,
    is_terminal_nb,
    max_exponent,
)

try:  # batched rollout module (being finished by the lead in parallel)
    from src.deep_rl import rollout as rollout_module

    ROLLOUT_AVAILABLE = True
    ROLLOUT_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only when rollout.py is absent/broken
    rollout_module = None
    ROLLOUT_AVAILABLE = False
    ROLLOUT_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

ROLLOUT_SKIP_REASON = f"src.deep_rl.rollout is unavailable ({ROLLOUT_IMPORT_ERROR})"

_TABLES = None


def _tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = get_tables()
    return _TABLES


def _obs(exps):
    return BoardObservation(tuple(tuple(int(v) for v in row) for row in exps))


def _flat(exps):
    return [int(v) for row in exps for v in row]


def _pack_flat(flat):
    board = 0
    for i, exponent in enumerate(flat):
        exponent = int(exponent)
        if exponent < 0 or exponent > 15:
            raise ValueError(f"exponent out of packed range: {exponent}")
        board |= exponent << (4 * i)
    return np.uint64(board)


def _pack(exps):
    return _pack_flat(_flat(exps))


def _unpack(board):
    value = int(board)
    return [[(value >> (4 * (4 * r + c))) & 15 for c in range(4)] for r in range(4)]


_TERMINAL_EXPS = ((1, 2, 1, 2), (2, 1, 2, 1), (1, 2, 1, 2), (2, 1, 2, 1))

_FIXED_RULE_BOARDS = (
    ((0, 0, 0, 0),) * 4,
    ((1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
    ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1)),
    _TERMINAL_EXPS,
    ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 1, 2)),
    ((1, 1, 2, 2), (3, 3, 4, 4), (5, 5, 6, 6), (7, 7, 8, 8)),
    ((10, 10, 0, 0), (1, 2, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),  # LEFT -> 2048
    ((14, 14, 0, 0), (13, 13, 13, 13), (0, 0, 0, 0), (0, 0, 0, 0)),  # -> 32768
    ((14, 14, 14, 14), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
    ((15, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),  # single 32768
    ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 15)),
    ((0, 15, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
    ((4, 0, 0, 4), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
    ((1, 0, 1, 0), (0, 1, 0, 1), (1, 0, 1, 0), (0, 1, 0, 1)),
    ((2, 2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2)),
    ((11, 11, 11, 11), (11, 11, 11, 11), (11, 11, 11, 11), (11, 11, 11, 11)),
)


@lru_cache(maxsize=None)
def _rule_boards() -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Deterministic random boards (exponents <= 14) plus GAME-played states.

    Exponents are capped at 14 so that one merge (14+14 -> 15 == 32768) never
    overflows the inherited 4-bit packing in a single move.  Boards containing
    a single 32768 tile are covered by the fixed edge cases.
    """
    rng = random.Random(20480)
    boards = list(_FIXED_RULE_BOARDS)
    for i in range(1200):
        mode = i % 4
        if mode == 0:  # sparse mixture, lots of empties
            exps = [
                [rng.choice([0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]) for _ in range(4)]
                for _ in range(4)
            ]
        elif mode == 1:  # mostly full, varied exponents
            exps = [
                [rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]) if rng.random() < 0.9 else 0 for _ in range(4)]
                for _ in range(4)
            ]
        elif mode == 2:  # full grid of mid-range values (many terminals/merges)
            exps = [
                [rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) for _ in range(4)]
                for _ in range(4)
            ]
        else:  # dense small values (frequent merges)
            exps = [
                [rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 5]) for _ in range(4)]
                for _ in range(4)
            ]
        boards.append(tuple(tuple(int(v) for v in row) for row in exps))
    # states reached by random play in the reference GAME engine
    prng = random.Random(99)
    for seed in range(12):
        game = Game2048(seed=seed)
        for step in range(50):
            legal = [int(a) for a in game.legal_actions()]
            if not legal:
                break
            game.move(prng.choice(legal))
            if step % 5 == 4:
                boards.append(tuple(tuple(int(v) for v in row) for row in game.board.to_exponents()))
    seen = set()
    unique = []
    for board in boards:
        if board not in seen:
            seen.add(board)
            unique.append(board)
    return tuple(unique)


def _reference_spawn(board_value: int, state: int):
    """Pure-Python reference of ``add_random_tile_nb`` using ``src.deep_rl.rng``."""
    empties = [i for i in range(16) if ((board_value >> (4 * i)) & 15) == 0]
    if not empties:
        raise ValueError("no empty cell")
    st1, rnd1 = splitmix64_next(state)
    cell = empties[rnd1 % len(empties)]
    st2, rnd2 = splitmix64_next(st1)
    exponent = 2 if (rnd2 % 10 == 0) else 1
    new_board = board_value | (exponent << (4 * cell))
    return new_board, st2, cell, exponent


_U64_MASK = (1 << 64) - 1

# Row-independent deterministic value/Q functions used by the rollout tests.
# Weights are small integers so every dot product is exact in float32 and
# independent of batch layout / reduction order; Q values are often tied,
# which exercises the seeded tie-breaking of the rollout kernels.
_VALUE_WEIGHTS = np.repeat(
    np.array([((ch * 7) % 9) - 4 for ch in range(16)], dtype=np.float32), 16
)
_Q_WEIGHTS = np.array(
    [
        [
            float(((action * 5 + ch * 3 + cell) % 9) - 4)
            for ch in range(16)
            for cell in range(16)
        ]
        for action in range(4)
    ],
    dtype=np.float32,
)


def _forward_values_int(value_buf, n):
    buf = np.asarray(value_buf[: int(n)], dtype=np.float32).reshape(int(n), 256)
    return (buf @ _VALUE_WEIGHTS).astype(np.float32)


def _forward_q_int(value_buf, n):
    buf = np.asarray(value_buf[: int(n)], dtype=np.float32).reshape(int(n), 256)
    return (buf @ _Q_WEIGHTS.T).astype(np.float32)


def _reference_initial(seed):
    board = 0
    state = int(seed) & _U64_MASK
    for _ in range(2):
        board, state, _, _ = _reference_spawn(board, state)
    return board, state


def _reference_initial_obs(seed):
    board, state = _reference_initial(seed)
    return board_to_observation(np.uint64(board)), int(state)


def _reference_step(obs, rng_state, action):
    """GAME rules + pure-Python SplitMix64 spawn (independent of FastGameEnv).

    Returns ``(next_obs, reward, terminal, next_rng_state)``.
    """
    gb = obs.to_game_board()
    g_after, reward = gb.afterstate(int(action))
    after_flat = _flat(g_after.to_exponents())
    next_board, next_state, _, _ = _reference_spawn(
        int(_pack_flat(after_flat)), int(rng_state)
    )
    next_obs = _obs(_unpack(next_board))
    terminal = bool(next_obs.to_game_board().is_terminal())
    return next_obs, int(reward), terminal, int(next_state)


def _sequential_td_reference(eval_seeds):
    """Sequential greedy evaluation of ``evaluate_td_afterstate`` (pure Python)."""
    results = []
    for seed in eval_seeds:
        obs, state = _reference_initial_obs(seed)
        _, tie_seed = splitmix64_next(u64(int(seed)) ^ 0xA5A5A5A5A5A5A5A5)
        tie_state = int(tie_seed)
        total = 0
        n_steps = 0
        while True:
            gb = obs.to_game_board()
            legal = [int(a) for a in gb.legal_actions()]
            if not legal:
                break
            afters, rewards = [], []
            for action in legal:
                g_after, g_reward = gb.afterstate(action)
                afters.append(g_after.to_exponents())
                rewards.append(float(g_reward))
            value_buf = encode_exponents_batch(np.asarray(afters, dtype=np.int64))[0]
            values = np.asarray(
                _forward_values_int(value_buf, len(legal)), dtype=np.float32
            ).reshape(-1)
            scores = [rewards[i] + float(values[i]) for i in range(len(legal))]
            action, tie_state = select_best_action(scores, legal, tie_state=tie_state)
            obs, reward, terminal, state = _reference_step(obs, state, action)
            total += reward
            n_steps += 1
        max_tile = obs.to_game_board().max_tile()
        results.append((total, n_steps, max_tile, max_tile >= 2048))
    return results


def _sequential_ddqn_reference(eval_seeds):
    """Sequential greedy evaluation of ``evaluate_double_dqn`` (pure Python)."""
    results = []
    for seed in eval_seeds:
        obs, state = _reference_initial_obs(seed)
        st, tie_seed = splitmix64_next(u64(int(seed)) ^ 0x5A5A5A5A5A5A5A5A)
        _st2, _policy_seed = splitmix64_next(st)
        tie_state = int(tie_seed)
        total = 0
        n_steps = 0
        while True:
            gb = obs.to_game_board()
            legal = [int(a) for a in gb.legal_actions()]
            if not legal:
                break
            exps = np.asarray(obs.exponents, dtype=np.int64)[None, :, :]
            value_buf = encode_exponents_batch(exps)[0]
            q = np.asarray(_forward_q_int(value_buf, 1), dtype=np.float32).reshape(4)
            scores = [float(q[a]) for a in legal]
            action, tie_state = select_best_action(scores, legal, tie_state=tie_state)
            obs, reward, terminal, state = _reference_step(obs, state, action)
            total += reward
            n_steps += 1
        max_tile = obs.to_game_board().max_tile()
        results.append((total, n_steps, max_tile, max_tile >= 2048))
    return results


def _enumerate_packed(boards, active):
    """Call ``td_enumerate_batch`` on packed boards; return all candidate arrays."""
    tables = _tables()
    n = int(boards.shape[0])
    active = np.asarray(active, dtype=np.bool_)
    cand_boards = np.zeros((n, 4), dtype=np.uint64)
    cand_rewards = np.zeros((n, 4), dtype=np.int64)
    cand_mask = np.zeros((n, 4), dtype=np.bool_)
    flat_boards = np.zeros(n * 4, dtype=np.uint64)
    flat_slot = np.zeros(n * 4, dtype=np.int64)
    flat_action = np.zeros(n * 4, dtype=np.int64)
    n_flat = int(
        rollout_module.td_enumerate_batch(
            boards,
            active,
            tables["row_left"],
            tables["row_right"],
            cand_boards,
            cand_rewards,
            cand_mask,
            flat_boards,
            flat_slot,
            flat_action,
        )
    )
    return {
        "active": active,
        "cand_boards": cand_boards,
        "cand_rewards": cand_rewards,
        "cand_mask": cand_mask,
        "flat_boards": flat_boards,
        "flat_slot": flat_slot,
        "flat_action": flat_action,
        "n_flat": n_flat,
    }


def _enumerate_rollout_candidates(exps_list, active=None):
    boards = np.array([int(_pack(e)) for e in exps_list], dtype=np.uint64)
    if active is None:
        active = np.ones(len(exps_list), dtype=np.bool_)
    data = _enumerate_packed(boards, active)
    data["boards"] = boards
    return data


@lru_cache(maxsize=None)
def _kernel_boards() -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Non-terminal random boards without exponent 15, for rollout kernel tests."""
    out = []
    for exps in _rule_boards()[::4]:
        flat = _flat(exps)
        if any(v == 15 for v in flat):
            continue
        gb = GameBoard.from_exponents([list(row) for row in exps])
        # skip boards without any legal action (terminal boards and the empty
        # board, for which GAME's is_terminal() is False but legal_actions()==[])
        if not gb.legal_actions():
            continue
        out.append(exps)
    return tuple(out)


def _reference_ddqn_choose(q, legal, epsilon, policy_state, tie_state):
    """Pure-Python reference of ``ddqn_choose_actions`` for one row."""
    legal = [int(a) for a in legal]
    policy_state = int(policy_state)
    tie_state = int(tie_state)
    if epsilon > 0.0:
        ns, rnd = splitmix64_next(policy_state)
        policy_state = ns
        if uniform_unit_float(rnd) < float(epsilon):
            ns2, rnd2 = splitmix64_next(policy_state)
            return legal[rnd2 % len(legal)], ns2, tie_state
    action, new_tie = select_best_action(
        [float(q[a]) for a in legal], legal, tie_state=tie_state
    )
    return int(action), policy_state, new_tie


class TestBoardPackingAndHelpers(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        for exps in (
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
            [[15, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        ):
            with self.subTest(exps=exps[0]):
                obs = _obs(exps)
                packed = observation_to_board(obs)
                self.assertEqual(int(packed), int(_pack(exps)))
                self.assertEqual(board_to_observation(packed), obs)
                flat = board_exponents_flat(packed)
                self.assertEqual(flat.dtype, np.uint8)
                self.assertEqual(flat.tolist(), _flat(exps))
                out = np.empty(16, dtype=np.uint8)
                board_to_exponents_nb(np.uint64(packed), out)
                self.assertEqual(out.tolist(), _flat(exps))
                self.assertEqual(_unpack(packed), [list(row) for row in exps])
        # numpy inputs of various integer dtypes produce the same packed board
        flat = np.array(_flat(_FIXED_RULE_BOARDS[6]), dtype=np.int64)
        expected = int(_pack(_FIXED_RULE_BOARDS[6]))
        for dtype in (np.int8, np.uint8, np.int32, np.int64):
            self.assertEqual(int(board_from_exponents_nb(flat.astype(dtype))), expected)

    def test_pack_rejects_exponents_above_15(self):
        for bad in (16, 20, 100, -1):
            arr = np.zeros(16, dtype=np.int64)
            arr[3] = bad
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    board_from_exponents_nb(arr)
        with self.assertRaises(ValueError):
            FastGameEnv.from_board_observation(
                BoardObservation(tuple(tuple(16 if (r == 0 and c == 0) else 0 for c in range(4)) for r in range(4)))
            )

    def test_action_to_name(self):
        self.assertEqual([action_to_name(a) for a in range(4)], ["UP", "RIGHT", "DOWN", "LEFT"])
        for bad in (-1, 4, 99, "UP", None):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    action_to_name(bad)

    def test_legal_helpers_match_game(self):
        tables = _tables()
        boards = _rule_boards()[::4]
        for exps in boards:
            packed = _pack(exps)
            gb = GameBoard.from_exponents([list(row) for row in exps])
            expected_legal = [int(a) for a in gb.legal_actions()]
            self.assertEqual(legal_actions_from_board(packed), expected_legal, msg=exps)
            mask = legal_mask_nb(packed, tables["row_left"], tables["row_right"])
            self.assertEqual(mask.tolist(), [a in expected_legal for a in range(4)], msg=exps)
            self.assertEqual(
                legal_action_mask_from_board(int(packed)),
                [a in expected_legal for a in range(4)],
                msg=exps,
            )
            self.assertEqual(board_is_terminal(packed), gb.is_terminal(), msg=exps)
            if any(_flat(exps)):
                self.assertEqual(gb.is_terminal(), len(expected_legal) == 0, msg=exps)
            self.assertEqual(board_max_tile(int(packed)), gb.max_tile(), msg=exps)
            expected_exp = gb.max_tile().bit_length() - 1 if gb.max_tile() else 0
            self.assertEqual(int(max_exponent(packed)), expected_exp, msg=exps)

    def test_single_32768_tile_is_representable(self):
        exps = ((15, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
        packed = _pack(exps)
        self.assertEqual(board_max_tile(packed), 32768)
        self.assertEqual(int(max_exponent(packed)), 15)
        gb = GameBoard.from_exponents([list(row) for row in exps])
        self.assertEqual(gb.max_tile(), 32768)
        env = FastGameEnv.from_board_observation(_obs(exps), rng_state=1)
        self.assertEqual(env.max_tile, 32768)
        self.assertEqual(env.legal_actions(), [int(a) for a in gb.legal_actions()])
        for action in range(4):
            g_after, g_reward = gb.afterstate(action)
            f_after, f_reward = env.get_afterstate(action)
            self.assertEqual([list(r) for r in f_after.exponents], g_after.to_exponents())
            self.assertEqual(f_reward, float(g_reward))

    def test_merge_to_32768_is_representable(self):
        exps = ((14, 14, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
        packed = _pack(exps)
        new_board, reward = apply_move_nb(
            packed, 3, _tables()["row_left"], _tables()["row_right"]
        )
        self.assertEqual(_unpack(new_board)[0], [15, 0, 0, 0])
        self.assertEqual(int(reward), 32768)
        gb = GameBoard.from_exponents([list(row) for row in exps])
        g_after, g_reward = gb.afterstate(3)
        self.assertEqual(g_after.to_exponents()[0], [15, 0, 0, 0])
        self.assertEqual(g_reward, 32768)
        env = FastGameEnv.from_board_observation(_obs(exps), rng_state=5)
        after, reward = env.get_afterstate(3)
        self.assertEqual(after.exponents[0], (15, 0, 0, 0))
        self.assertEqual(reward, 32768.0)
        self.assertEqual(after.max_tile(), 32768)


class TestOverflowProtection(unittest.TestCase):
    """Inherited 4-bit packing: merging two 32768 tiles raises, never corrupts."""

    _OVERFLOW_EXPS = ((15, 15, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))

    def test_tile_overflow_error_type(self):
        self.assertTrue(issubclass(TileOverflowError, RuntimeError))
        for base in (ValueError, IllegalActionError):
            self.assertFalse(issubclass(TileOverflowError, base))
        if ROLLOUT_AVAILABLE:
            self.assertIs(getattr(rollout_module, "TileOverflowError", None), TileOverflowError)

    def test_get_afterstate_and_step_raise_on_32768_merge(self):
        exps = self._OVERFLOW_EXPS
        gb = GameBoard.from_exponents([list(row) for row in exps])
        # GAME (arbitrary precision) can merge; the packed adapter must refuse.
        g_after, g_reward = gb.afterstate(3)
        self.assertEqual(g_after.to_exponents()[0], [16, 0, 0, 0])
        self.assertEqual(g_reward, 65536)
        obs = _obs(exps)
        env = FastGameEnv.from_board_observation(obs, rng_state=12345)
        self.assertEqual(env.legal_actions(), [1, 2, 3])  # UP is a no-op, not a merge
        snapshot = (
            env.board,
            env.packed_board,
            env.rng_state,
            env.score,
            env.moves,
            env.won,
            env.over,
            env.last_spawn,
        )
        for action in (1, 3):  # RIGHT / LEFT merge the two 32768 tiles
            with self.subTest(action=action):
                with self.assertRaises(TileOverflowError):
                    env.get_afterstate(action)
                with self.assertRaises(TileOverflowError) as ctx:
                    env.step(action)
                self.assertIn("32768", str(ctx.exception))
                self.assertEqual(
                    (
                        env.board,
                        env.packed_board,
                        env.rng_state,
                        env.score,
                        env.moves,
                        env.won,
                        env.over,
                        env.last_spawn,
                    ),
                    snapshot,
                )
        # UP is a plain illegal no-op: unchanged board/0 reward, not an overflow
        after, reward = env.get_afterstate(0)
        self.assertEqual(after, obs)
        self.assertEqual(reward, 0.0)
        with self.assertRaises(IllegalActionError):
            env.step(0)
        # DOWN slides both tiles to the bottom row without merging: legal & safe
        down_after, down_reward = env.get_afterstate(2)
        expected_down = ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (15, 15, 0, 0))
        self.assertEqual(down_after, _obs(expected_down))
        self.assertEqual(down_reward, 0.0)
        g_down, g_down_reward = gb.afterstate(2)
        self.assertEqual([list(r) for r in down_after.exponents], g_down.to_exponents())
        self.assertEqual(g_down_reward, 0)
        result = env.step(2)
        self.assertEqual(result.reward, 0.0)
        self.assertEqual(env.moves, 1)
        self.assertNotEqual(env.rng_state, snapshot[2])
        self.assertFalse(result.terminated)
        self.assertEqual(env.board.to_game_board().max_tile(), 32768)

    def test_rollout_overflow_signalling(self):
        if not ROLLOUT_AVAILABLE:
            self.skipTest(ROLLOUT_SKIP_REASON)
        tables = _tables()
        overflow_board = int(_pack(self._OVERFLOW_EXPS))
        normal_board = int(_pack(((1, 2, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))))

        # td_enumerate_batch returns -1 as soon as an active slot would overflow
        boards = np.array([normal_board, overflow_board], dtype=np.uint64)
        active = np.array([True, True], dtype=np.bool_)
        cand_boards = np.zeros((2, 4), dtype=np.uint64)
        cand_rewards = np.zeros((2, 4), dtype=np.int64)
        cand_mask = np.zeros((2, 4), dtype=np.bool_)
        flat_boards = np.zeros(8, dtype=np.uint64)
        flat_slot = np.zeros(8, dtype=np.int64)
        flat_action = np.zeros(8, dtype=np.int64)
        n_flat = int(
            rollout_module.td_enumerate_batch(
                boards,
                active,
                tables["row_left"],
                tables["row_right"],
                cand_boards,
                cand_rewards,
                cand_mask,
                flat_boards,
                flat_slot,
                flat_action,
            )
        )
        self.assertEqual(n_flat, -1)
        # only the overflow slot causes -1; a normal-only batch is fine
        boards_ok = np.array([normal_board], dtype=np.uint64)
        active_ok = np.array([True], dtype=np.bool_)
        cb = np.zeros((1, 4), dtype=np.uint64)
        cr = np.zeros((1, 4), dtype=np.int64)
        cm = np.zeros((1, 4), dtype=np.bool_)
        fb = np.zeros(4, dtype=np.uint64)
        fs = np.zeros(4, dtype=np.int64)
        fa = np.zeros(4, dtype=np.int64)
        self.assertEqual(
            int(
                rollout_module.td_enumerate_batch(
                    boards_ok,
                    active_ok,
                    tables["row_left"],
                    tables["row_right"],
                    cb,
                    cr,
                    cm,
                    fb,
                    fs,
                    fa,
                )
            ),
            len(GameBoard.from_exponents([list(r) for r in ((1, 2, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))]).legal_actions()),
        )

        # ddqn_execute_round: error_flag[0] set, slot state left untouched
        n = 1
        active1 = np.array([True], dtype=np.bool_)
        boards1 = np.array([overflow_board], dtype=np.uint64)
        rng_state1 = np.array([777], dtype=np.uint64)
        score1 = np.zeros(1, dtype=np.int64)
        moves1 = np.zeros(1, dtype=np.int64)
        chosen1 = np.array([3], dtype=np.int64)  # LEFT merges the two 32768 tiles
        legal_mask1 = np.ones((1, 4), dtype=np.bool_)
        tr_state = np.zeros((1, 16), dtype=np.uint8)
        tr_action = np.zeros(1, dtype=np.uint8)
        tr_reward = np.zeros(1, dtype=np.float32)
        tr_next_state = np.zeros((1, 16), dtype=np.uint8)
        tr_done = np.zeros(1, dtype=np.bool_)
        tr_next_mask = np.zeros((1, 4), dtype=np.bool_)
        fin_mask = np.zeros(1, dtype=np.bool_)
        fin_score = np.zeros(1, dtype=np.int64)
        fin_max_tile = np.zeros(1, dtype=np.int64)
        fin_steps = np.zeros(1, dtype=np.int64)
        fin_won = np.zeros(1, dtype=np.bool_)
        error_flag = np.zeros(1, dtype=np.int64)
        n_fin = int(
            rollout_module.ddqn_execute_round(
                active1,
                boards1,
                rng_state1,
                score1,
                moves1,
                chosen1,
                legal_mask1,
                tables["row_left"],
                tables["row_right"],
                tables["empty_count"],
                tables["row_adjacent_equal"],
                tr_state,
                tr_action,
                tr_reward,
                tr_next_state,
                tr_done,
                tr_next_mask,
                fin_mask,
                fin_score,
                fin_max_tile,
                fin_steps,
                fin_won,
                error_flag,
            )
        )
        self.assertEqual(int(error_flag[0]), 1)
        self.assertEqual(n_fin, 0)
        self.assertEqual(int(boards1[0]), overflow_board)
        self.assertEqual(int(rng_state1[0]), 777)
        self.assertEqual(int(score1[0]), 0)
        self.assertEqual(int(moves1[0]), 0)
        self.assertFalse(bool(fin_mask[0]))

        # ddqn_eval_execute: same error_flag signalling
        active_ev = np.array([True], dtype=np.bool_)
        boards_ev = np.array([overflow_board], dtype=np.uint64)
        rng_ev = np.array([777], dtype=np.uint64)
        score_ev = np.zeros(1, dtype=np.int64)
        moves_ev = np.zeros(1, dtype=np.int64)
        chosen_ev = np.array([3], dtype=np.int64)
        mask_ev = np.ones((1, 4), dtype=np.bool_)
        error_ev = np.zeros(1, dtype=np.int64)
        rollout_module.ddqn_eval_execute(
            active_ev,
            boards_ev,
            rng_ev,
            score_ev,
            moves_ev,
            chosen_ev,
            mask_ev,
            tables["row_left"],
            tables["row_right"],
            tables["empty_count"],
            tables["row_adjacent_equal"],
            error_ev,
        )
        self.assertEqual(int(error_ev[0]), 1)
        self.assertEqual(int(boards_ev[0]), overflow_board)
        self.assertEqual(int(rng_ev[0]), 777)
        self.assertEqual(int(score_ev[0]), 0)
        self.assertEqual(int(moves_ev[0]), 0)
        self.assertTrue(bool(active_ev[0]))


class TestFastGameEnvLifecycle(unittest.TestCase):
    def test_initial_state_and_seed_determinism(self):
        env = FastGameEnv(seed=12345)
        self.assertIsInstance(env, GameEnvPort)
        initial = env.board
        self.assertIsInstance(initial, BoardObservation)
        self.assertEqual(
            initial.exponents,
            tuple(tuple(int(v) for v in row) for row in _unpack(env.packed_board)),
        )
        flat = _flat(initial.exponents)
        self.assertEqual(sum(1 for v in flat if v != 0), 2)
        self.assertTrue(all(v in (1, 2) for v in flat if v != 0))
        self.assertEqual(env.score, 0)
        self.assertEqual(env.moves, 0)
        self.assertFalse(env.won)
        self.assertFalse(env.over)
        self.assertFalse(env.is_terminal())
        self.assertIsNone(env.last_spawn)
        self.assertIn(env.max_tile, (2, 4))
        self.assertEqual(env.legal_actions(), [int(a) for a in initial.to_game_board().legal_actions()])
        self.assertIsInstance(env.rng_state, int)
        self.assertEqual(env.close(), None)

        # initial board and stream state are exactly initial_board_nb(seed)
        expected_board, expected_state = initial_board_nb(
            np.uint64(12345), _tables()["empty_count"]
        )
        self.assertEqual(initial, board_to_observation(expected_board))
        self.assertEqual(env.packed_board, int(expected_board))
        self.assertEqual(env.rng_state, int(expected_state))

        other = FastGameEnv(seed=12345)
        self.assertEqual(other.board, initial)
        self.assertEqual(other.packed_board, env.packed_board)
        self.assertEqual(other.rng_state, env.rng_state)
        different = FastGameEnv(seed=12346)
        self.assertNotEqual(different.packed_board, env.packed_board)

        # unseeded constructor uses the documented default stream 0x2048
        self.assertEqual(FastGameEnv().board, FastGameEnv(seed=0x2048).board)
        self.assertEqual(FastGameEnv().rng_state, FastGameEnv(seed=0x2048).rng_state)

    def test_reset_seed_and_continue_stream(self):
        env = FastGameEnv(seed=12345)
        initial = env.board
        state0 = env.rng_state
        while env.moves < 5 and not env.is_terminal():
            env.step(env.legal_actions()[0])
        self.assertGreater(env.moves, 0)
        self.assertNotEqual(env.rng_state, state0)

        reset_board = env.reset(seed=12345)
        self.assertEqual(reset_board, initial)
        self.assertEqual(env.board, initial)
        self.assertEqual(env.rng_state, state0)
        self.assertEqual(env.score, 0)
        self.assertEqual(env.moves, 0)
        self.assertFalse(env.won)
        self.assertFalse(env.over)
        self.assertIsNone(env.last_spawn)

        # reset() without seed continues the SplitMix64 stream from the current state
        expected_board, expected_state = initial_board_nb(
            np.uint64(env.rng_state), _tables()["empty_count"]
        )
        next_board = env.reset()
        self.assertEqual(next_board, board_to_observation(expected_board))
        self.assertEqual(env.rng_state, int(expected_state))
        self.assertNotEqual(env.rng_state, state0)
        self.assertEqual(env.moves, 0)
        self.assertFalse(env.won)

        # identical reset sequences on two envs are identical
        env2 = FastGameEnv(seed=999)
        env2.reset(seed=12345)
        board2 = env2.reset()
        self.assertEqual(board2, next_board)
        self.assertEqual(env2.rng_state, env.rng_state)

    def test_from_board_observation_view(self):
        exps = [[4, 0, 0, 0], [0, 0, 0, 2], [0, 0, 0, 0], [0, 0, 1, 0]]
        obs = _obs(exps)
        gb = obs.to_game_board()
        env = FastGameEnv.from_board_observation(obs, rng_state=777)
        self.assertEqual(env.board, obs)
        self.assertEqual(env.packed_board, int(_pack(exps)))
        self.assertEqual(env.rng_state, 777)
        self.assertEqual(env.score, 0)
        self.assertEqual(env.moves, 0)
        self.assertIsNone(env.last_spawn)
        self.assertFalse(env.won)
        self.assertEqual(env.over, gb.is_terminal())
        self.assertEqual(env.is_terminal(), gb.is_terminal())
        self.assertEqual(env.max_tile, gb.max_tile())
        self.assertEqual(env.legal_actions(), [int(a) for a in gb.legal_actions()])
        self.assertEqual(env.rng_state, 777)  # queries consume nothing
        for action in range(4):
            after, reward = env.get_afterstate(action)
            g_after, g_reward = gb.afterstate(action)
            self.assertEqual([list(r) for r in after.exponents], g_after.to_exponents())
            self.assertEqual(reward, float(g_reward))
        self.assertEqual(env.rng_state, 777)

        # a view over a board that already contains 2048 latches won
        wobs = _obs([[11, 0, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        wenv = FastGameEnv.from_board_observation(wobs)
        self.assertTrue(wenv.won)
        self.assertFalse(wenv.over)

    def test_copy_is_independent(self):
        env = FastGameEnv(seed=321)
        for _ in range(3):
            env.step(env.legal_actions()[0])
        clone = env.copy()
        self.assertIsNot(clone, env)
        self.assertEqual(clone.packed_board, env.packed_board)
        self.assertEqual(clone.rng_state, env.rng_state)
        self.assertEqual(clone.score, env.score)
        self.assertEqual(clone.moves, env.moves)
        self.assertEqual(clone.over, env.over)
        self.assertEqual(clone.last_spawn, env.last_spawn)
        clone.step(clone.legal_actions()[0])
        self.assertNotEqual(clone.packed_board, env.packed_board)
        self.assertNotEqual(clone.rng_state, env.rng_state)
        self.assertEqual(env.moves, 3)
        # clone can be reset without touching the original
        original_board = env.board
        clone.reset(seed=5)
        self.assertEqual(env.board, original_board)
        self.assertEqual(env.moves, 3)


class TestFastGameEnvRules(unittest.TestCase):
    def test_matches_game_on_random_boards(self):
        boards = _rule_boards()
        self.assertGreater(len(boards), 1000)
        action_checked = 0
        for exps in boards:
            obs = _obs(exps)
            gb = GameBoard.from_exponents([list(row) for row in exps])
            env = FastGameEnv.from_board_observation(obs, rng_state=123)
            expected_legal = [int(a) for a in gb.legal_actions()]
            self.assertEqual(env.legal_actions(), expected_legal, msg=exps)
            self.assertEqual(
                env.legal_action_mask(), [a in expected_legal for a in range(4)], msg=exps
            )
            self.assertEqual(env.over, gb.is_terminal(), msg=exps)
            self.assertEqual(env.is_terminal(), gb.is_terminal(), msg=exps)
            if any(_flat(exps)):
                self.assertEqual(gb.is_terminal(), len(expected_legal) == 0, msg=exps)
            self.assertEqual(env.max_tile, gb.max_tile(), msg=exps)
            for action in range(4):
                g_after, g_reward = gb.afterstate(action)
                f_after, f_reward = env.get_afterstate(action)
                self.assertIsInstance(f_after, BoardObservation)
                self.assertEqual(
                    [list(row) for row in f_after.exponents],
                    g_after.to_exponents(),
                    msg=(exps, action),
                )
                self.assertEqual(f_reward, float(g_reward), msg=(exps, action))
                self.assertIsInstance(f_reward, float)
                action_checked += 1
            self.assertEqual(env.rng_state, 123)
            self.assertEqual(env.packed_board, int(_pack(exps)))
        self.assertGreater(action_checked, 4000)

    def test_matches_legacy_game2048_env_on_random_boards(self):
        boards = _rule_boards()[::5]
        for exps in boards:
            gb = GameBoard.from_exponents([list(row) for row in exps])
            legacy = Game2048Env(game=Game2048.from_board(gb, seed=0))
            fast = FastGameEnv.from_board_observation(_obs(exps), rng_state=0)
            self.assertEqual(
                [int(a) for a in legacy.legal_actions()], fast.legal_actions(), msg=exps
            )
            self.assertEqual(legacy.is_terminal(), fast.is_terminal(), msg=exps)
            self.assertEqual(legacy.is_terminal(), fast.over, msg=exps)
            self.assertEqual(legacy.max_tile(), fast.max_tile, msg=exps)
            self.assertEqual(
                [list(row) for row in legacy.state().tolist()],
                [list(row) for row in fast.board.exponents],
                msg=exps,
            )
            for action in range(4):
                legacy_after, legacy_reward = legacy.afterstate(action)
                fast_after, fast_reward = fast.get_afterstate(action)
                self.assertEqual(
                    legacy_after.to_exponents(),
                    [list(row) for row in fast_after.exponents],
                    msg=(exps, action),
                )
                self.assertEqual(int(legacy_reward), int(fast_reward), msg=(exps, action))
            # read-only view path yields the same answers as the live env
            view = Game2048Env.from_board(gb)
            self.assertEqual(
                [int(a) for a in view.legal_actions()], fast.legal_actions(), msg=exps
            )
            self.assertEqual(view.is_terminal(), fast.is_terminal(), msg=exps)
            for action in range(4):
                v_after, v_reward = view.afterstate(action)
                f_after, f_reward = fast.get_afterstate(action)
                self.assertEqual(
                    v_after.to_exponents(), [list(row) for row in f_after.exponents]
                )
                self.assertEqual(int(v_reward), int(f_reward))


class TestFastGameEnvStep(unittest.TestCase):
    def test_random_playouts_accounting_and_spawn(self):
        prng = random.Random(2026)
        for seed in range(5):
            with self.subTest(seed=seed):
                env = FastGameEnv(seed=seed)
                initial = env.board
                self.assertEqual(sum(1 for v in _flat(initial.exponents) if v), 2)
                self.assertEqual(env.score, 0)
                self.assertEqual(env.moves, 0)
                self.assertFalse(env.won)
                self.assertFalse(env.over)
                total_reward = 0
                step_count = 0
                while not env.is_terminal():
                    step_count += 1
                    self.assertLess(step_count, 5000)
                    legal = env.legal_actions()
                    self.assertTrue(legal)
                    gb = env.board.to_game_board()
                    self.assertEqual(legal, [int(a) for a in gb.legal_actions()])
                    action = prng.choice(legal)
                    after_board, after_reward = gb.afterstate(action)
                    expected_after = BoardObservation.from_game_board(after_board)
                    before_score, before_moves, before_rng = env.score, env.moves, env.rng_state

                    result = env.step(action)
                    self.assertIsInstance(result, StepResult)
                    self.assertEqual(result.reward, float(after_reward))
                    total_reward += int(after_reward)
                    self.assertEqual(env.score, total_reward)
                    self.assertEqual(env.score, before_score + int(after_reward))
                    self.assertEqual(env.moves, before_moves + 1)
                    self.assertNotEqual(env.rng_state, before_rng)
                    self.assertEqual(result.next_board, env.board)

                    info = result.info
                    self.assertEqual(info["afterstate"], expected_after)
                    self.assertEqual(info["afterstate_reward"], int(after_reward))
                    self.assertEqual(info["score"], env.score)
                    self.assertEqual(info["moves"], env.moves)
                    self.assertEqual(info["max_tile"], env.max_tile)
                    self.assertEqual(info["won"], env.won)
                    self.assertTrue(info["moved"])

                    next_board = env.board
                    next_gb = next_board.to_game_board()
                    self.assertEqual(result.terminated, next_gb.is_terminal())
                    self.assertEqual(result.terminated, env.is_terminal())
                    self.assertEqual(result.terminated, len(env.legal_actions()) == 0)
                    self.assertEqual(env.max_tile, next_gb.max_tile())
                    self.assertEqual(env.won, env.max_tile >= 2048)

                    # exactly one random tile is added on an empty afterstate cell
                    after_exps = [list(row) for row in expected_after.exponents]
                    next_exps = [list(row) for row in next_board.exponents]
                    diff = [
                        (r, c)
                        for r in range(4)
                        for c in range(4)
                        if after_exps[r][c] != next_exps[r][c]
                    ]
                    self.assertEqual(len(diff), 1, msg=(seed, step_count))
                    r, c = diff[0]
                    self.assertEqual(after_exps[r][c], 0)
                    self.assertIn(next_exps[r][c], (1, 2))
                    # spawn_value is the spawned tile value (2 or 4)
                    self.assertEqual(2 ** next_exps[r][c], info["spawn_value"])
                    self.assertEqual(tuple(info["spawn_position"]), (r, c))
                    self.assertEqual(env.last_spawn, (r, c, 2 ** next_exps[r][c]))
                    self.assertIn(info["spawn_value"], (2, 4))

                # the episode ended because the board is terminal, not by a step cap
                self.assertTrue(env.is_terminal())
                self.assertTrue(env.over)
                self.assertEqual(env.legal_actions(), [])
                self.assertGreater(env.moves, 10)
                self.assertGreater(env.score, 0)
                self.assertEqual(env.moves, step_count)
                snapshot = (
                    env.board,
                    env.packed_board,
                    env.rng_state,
                    env.score,
                    env.moves,
                    env.won,
                    env.over,
                    env.last_spawn,
                )
                for action in range(4):
                    with self.assertRaises(IllegalActionError):
                        env.step(action)
                    with self.assertRaises(IllegalActionError):
                        env.step(action)
                self.assertEqual(
                    (
                        env.board,
                        env.packed_board,
                        env.rng_state,
                        env.score,
                        env.moves,
                        env.won,
                        env.over,
                        env.last_spawn,
                    ),
                    snapshot,
                )

    def test_seed_determinism_and_replay(self):
        def run(env, prng, max_steps):
            trajectory = []
            for _ in range(max_steps):
                if env.is_terminal():
                    break
                action = prng.choice(env.legal_actions())
                result = env.step(action)
                trajectory.append(
                    (
                        action,
                        env.packed_board,
                        env.rng_state,
                        env.score,
                        env.moves,
                        env.won,
                        env.over,
                        result.reward,
                        result.next_board.exponents,
                        result.terminated,
                    )
                )
            return trajectory

        env1 = FastGameEnv(seed=77)
        env2 = FastGameEnv(seed=77)
        traj1 = run(env1, random.Random(5), 60)
        traj2 = run(env2, random.Random(5), 60)
        self.assertEqual(traj1, traj2)
        self.assertGreater(len(traj1), 5)
        # reset(seed=77) reproduces the whole trajectory from scratch
        env1.reset(seed=77)
        self.assertEqual(run(env1, random.Random(5), 60), traj1)
        # a different seed gives a different trajectory
        other = run(FastGameEnv(seed=78), random.Random(5), 60)
        self.assertNotEqual(traj1, other)

        # the chosen action sequence can be replayed deterministically on a fresh env
        actions = [entry[0] for entry in traj1]
        replay = FastGameEnv(seed=77)
        for action in actions:
            self.assertIn(action, replay.legal_actions())
            replay.step(action)
        self.assertEqual(replay.packed_board, traj1[-1][1])
        self.assertEqual(replay.rng_state, traj1[-1][2])
        self.assertEqual(replay.score, traj1[-1][3])
        self.assertEqual(replay.moves, traj1[-1][4])

    def test_illegal_action_does_not_consume_rng_and_state(self):
        exps = [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        obs = _obs(exps)
        env = FastGameEnv.from_board_observation(obs, rng_state=555)
        legal = env.legal_actions()
        self.assertEqual(legal, [2, 3])  # DOWN, LEFT
        illegal = [0, 1]  # UP, RIGHT
        clone = env.copy()
        snapshot = (
            env.board,
            env.packed_board,
            env.rng_state,
            env.score,
            env.moves,
            env.won,
            env.over,
            env.last_spawn,
        )
        for action in illegal:
            with self.subTest(action=action):
                with self.assertRaises(IllegalActionError):
                    env.step(action)
                self.assertEqual(
                    (
                        env.board,
                        env.packed_board,
                        env.rng_state,
                        env.score,
                        env.moves,
                        env.won,
                        env.over,
                        env.last_spawn,
                    ),
                    snapshot,
                )
                after, reward = env.get_afterstate(action)
                self.assertEqual(after, obs)
                self.assertEqual(reward, 0.0)
                self.assertEqual(env.rng_state, snapshot[2])
        # invalid action ids are rejected without any state change
        for bad in (-1, 4, 99, "up", 1.5, None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    env.step(bad)
                with self.assertRaises(ValueError):
                    env.get_afterstate(bad)
                self.assertEqual(env.rng_state, snapshot[2])
                self.assertEqual(env.board, snapshot[0])

        # the env that saw illegal attempts follows the same trajectory as its clone
        steps = 0
        while not env.is_terminal() and steps < 40:
            action = env.legal_actions()[0]
            r1 = env.step(action)
            r2 = clone.step(action)
            steps += 1
            self.assertEqual(r1.next_board, r2.next_board)
            self.assertEqual(r1.reward, r2.reward)
            self.assertEqual(r1.terminated, r2.terminated)
            self.assertEqual(env.packed_board, clone.packed_board)
            self.assertEqual(env.rng_state, clone.rng_state)
            self.assertEqual(env.score, clone.score)
            self.assertEqual(env.moves, clone.moves)
        self.assertGreater(steps, 0)
        self.assertEqual(env.board, clone.board)

    def test_queries_and_get_afterstate_do_not_consume_rng(self):
        env = FastGameEnv(seed=3)
        for _ in range(4):
            if env.is_terminal():
                break
            env.step(env.legal_actions()[0])
        snapshot = (
            env.board,
            env.packed_board,
            env.rng_state,
            env.score,
            env.moves,
            env.won,
            env.over,
            env.last_spawn,
        )
        _ = env.board
        _ = env.max_tile
        _ = env.legal_actions()
        _ = env.legal_action_mask()
        _ = env.is_terminal()
        for action in range(4):
            env.get_afterstate(action)
        self.assertEqual(
            (
                env.board,
                env.packed_board,
                env.rng_state,
                env.score,
                env.moves,
                env.won,
                env.over,
                env.last_spawn,
            ),
            snapshot,
        )

    def test_terminal_board_rejects_all_actions(self):
        exps = [list(row) for row in _TERMINAL_EXPS]
        gb = GameBoard.from_exponents(exps)
        self.assertTrue(gb.is_terminal())
        self.assertEqual([int(a) for a in gb.legal_actions()], [])
        obs = _obs(exps)
        env = FastGameEnv.from_board_observation(obs, rng_state=77)
        self.assertTrue(env.is_terminal())
        self.assertTrue(env.over)
        self.assertEqual(env.legal_actions(), [])
        self.assertEqual(env.legal_action_mask(), [False, False, False, False])
        self.assertEqual(env.max_tile, gb.max_tile())
        snapshot = (
            env.board,
            env.packed_board,
            env.rng_state,
            env.score,
            env.moves,
            env.won,
            env.over,
            env.last_spawn,
        )
        for action in range(4):
            with self.assertRaises(IllegalActionError):
                env.step(action)
            after, reward = env.get_afterstate(action)
            self.assertEqual(after, obs)
            self.assertEqual(reward, 0.0)
            self.assertEqual(
                (
                    env.board,
                    env.packed_board,
                    env.rng_state,
                    env.score,
                    env.moves,
                    env.won,
                    env.over,
                    env.last_spawn,
                ),
                snapshot,
            )

    def test_win_latch_at_2048_and_game_continues(self):
        exps = [[10, 10, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        obs = _obs(exps)
        gb = GameBoard.from_exponents(exps)
        g_after, g_reward = gb.afterstate(3)  # LEFT merges 1024+1024 -> 2048
        self.assertEqual(g_reward, 2048)
        self.assertEqual(g_after.max_tile(), 2048)
        env = FastGameEnv.from_board_observation(obs, rng_state=12345)
        self.assertFalse(env.won)
        self.assertFalse(env.is_terminal())
        self.assertIn(3, env.legal_actions())

        result = env.step(3)
        self.assertEqual(result.reward, 2048.0)
        self.assertEqual(result.info["max_tile"], 2048)
        self.assertEqual(result.info["afterstate"], BoardObservation.from_game_board(g_after))
        self.assertEqual(result.info["afterstate_reward"], 2048)
        self.assertTrue(env.won)
        self.assertTrue(result.info["won"])
        self.assertFalse(result.terminated)
        self.assertFalse(env.is_terminal())
        self.assertGreater(len(env.legal_actions()), 0)
        self.assertEqual(env.max_tile, 2048)
        self.assertEqual(env.score, 2048)

        moves_after = 0
        while moves_after < 8 and not env.is_terminal():
            action = env.legal_actions()[0]
            before_score = env.score
            r = env.step(action)
            self.assertEqual(env.score, before_score + int(r.reward))
            self.assertTrue(env.won)
            self.assertGreaterEqual(env.max_tile, 2048)
            moves_after += 1
        self.assertEqual(env.moves, 1 + moves_after)
        self.assertGreater(moves_after, 0)
        self.assertGreaterEqual(env.score, 2048)


class TestSpawnProtocol(unittest.TestCase):
    def test_initial_board_matches_splitmix_reference(self):
        tables = _tables()
        for seed in list(range(40)) + [2**63, 2**64 - 1]:
            with self.subTest(seed=seed):
                board, state = initial_board_nb(np.uint64(seed), tables["empty_count"])
                # pure Python reference: two sequential add_random_tile calls
                ref_board = 0
                ref_state = int(seed)
                for _ in range(2):
                    ref_board, ref_state, _, _ = _reference_spawn(ref_board, ref_state)
                self.assertEqual(int(board), ref_board)
                self.assertEqual(int(state), ref_state)
                exps = _unpack(board)
                flat = _flat(exps)
                self.assertEqual(sum(1 for v in flat if v), 2)
                self.assertTrue(all(v in (1, 2) for v in flat if v))
                # FastGameEnv(seed) starts exactly from initial_board_nb(seed)
                env = FastGameEnv(seed=int(seed))
                self.assertEqual(env.packed_board, int(board))
                self.assertEqual(env.rng_state, int(state))
                self.assertEqual(env.board, board_to_observation(board))

    def test_add_random_tile_matches_python_reference(self):
        tables = _tables()
        boards = [b for b in _rule_boards() if 0 < sum(1 for v in _flat(b) if v == 0) < 16]
        self.assertGreater(len(boards), 100)
        rng = random.Random(7)
        for i, exps in enumerate(boards[:150]):
            packed = int(_pack(exps))
            state = rng.getrandbits(64)
            with self.subTest(i=i):
                # Numba returns Python ints for scalar uint64 outputs when called
                # directly from Python; re-wrap so every call uses the uint64
                # specialization (the adapter does the same at its boundary).
                new_board, next_state = add_random_tile_nb(
                    np.uint64(packed), np.uint64(state), tables["empty_count"]
                )
                new_state = np.uint64(next_state)
                ref_board, ref_state, cell, exponent = _reference_spawn(packed, state)
                self.assertEqual(int(new_board), ref_board)
                self.assertEqual(int(new_state), ref_state)
                self.assertEqual(int(new_state), splitmix64_next(splitmix64_next(state)[0])[0])
                # exactly one empty cell becomes a 2 or 4 tile; board is otherwise intact
                self.assertEqual(((packed >> (4 * cell)) & 15), 0)
                self.assertEqual((ref_board >> (4 * cell)) & 15, exponent)
                self.assertIn(exponent, (1, 2))
                diff = [
                    c
                    for c in range(16)
                    if ((packed >> (4 * c)) & 15) != ((ref_board >> (4 * c)) & 15)
                ]
                self.assertEqual(diff, [cell])
                self.assertNotEqual(state, ref_state)
                # deterministic: same inputs -> same outputs
                again_board, again_state_raw = add_random_tile_nb(
                    np.uint64(packed), np.uint64(state), tables["empty_count"]
                )
                again_state = np.uint64(again_state_raw)
                self.assertEqual(int(again_board), int(new_board))
                self.assertEqual(int(again_state), int(new_state))

    def test_spawn_value_and_empty_cell_distribution(self):
        tables = _tables()
        empty_count = tables["empty_count"]
        # 8 empty cells: columns 2 and 3 of every row
        base_exps = ((1, 2, 0, 0), (3, 4, 0, 0), (5, 6, 0, 0), (7, 8, 0, 0))
        base = int(_pack(base_exps))
        empty_cells = [i for i in range(16) if ((base >> (4 * i)) & 15) == 0]
        self.assertEqual(empty_cells, [2, 3, 6, 7, 10, 11, 14, 15])
        state = np.uint64(20261216)
        n = 40_000
        value_four = 0
        cell_counts = np.zeros(16, dtype=np.int64)
        for _ in range(n):
            # re-wrap state as np.uint64 on every direct Python call (Numba's
            # direct-call boundary otherwise falls back to a signed int64
            # specialization; the njit internal callers do not have this issue)
            new_board, next_state = add_random_tile_nb(
                np.uint64(base), np.uint64(state), empty_count
            )
            state = np.uint64(next_state)
            value = int(new_board)
            diff = [(value >> (4 * i)) & 15 for i in range(16)]
            changed = [i for i in range(16) if diff[i] != ((base >> (4 * i)) & 15)]
            self.assertEqual(len(changed), 1)
            cell = changed[0]
            self.assertIn(cell, empty_cells)
            self.assertEqual(((base >> (4 * cell)) & 15), 0)
            exponent = diff[cell]
            self.assertIn(exponent, (1, 2))
            cell_counts[cell] += 1
            if exponent == 2:
                value_four += 1

        self.assertEqual(int(cell_counts.sum()), n)
        p_four = value_four / n
        p_two = 1.0 - p_four
        # p(4) = 0.1, p(2) = 0.9; with n=40,000 the standard error is ~0.0015
        self.assertAlmostEqual(p_four, 0.1, delta=0.012)
        self.assertAlmostEqual(p_two, 0.9, delta=0.012)
        self.assertEqual(value_four + (n - value_four), n)
        # every spawn lands on an empty cell (never on an occupied cell)
        for cell in range(16):
            if cell not in empty_cells:
                self.assertEqual(int(cell_counts[cell]), 0)
        # uniform over the 8 empty cells: chi-square with 7 dof; threshold 30 is
        # extremely conservative (p ~ 9e-5), so this test is not flaky.
        expected = n / len(empty_cells)
        observed = np.array([cell_counts[cell] for cell in empty_cells], dtype=np.float64)
        self.assertEqual(int(observed.sum()), n)
        chi_square = float(((observed - expected) ** 2 / expected).sum())
        self.assertLess(chi_square, 30.0)
        for cell, count in zip(empty_cells, observed):
            self.assertGreater(count, 0.8 * expected, msg=f"cell {cell}: {count}")
            self.assertLess(count, 1.2 * expected, msg=f"cell {cell}: {count}")

    def test_spawn_values_in_actual_episodes(self):
        prng = random.Random(4242)
        spawn_values = []
        for seed in range(8):
            env = FastGameEnv(seed=seed)
            while not env.is_terminal():
                action = prng.choice(env.legal_actions())
                before_after, _ = env.get_afterstate(action)
                before_empty = sum(1 for v in _flat(before_after.exponents) if v == 0)
                self.assertGreater(before_empty, 0)
                env.step(action)
                r, c, value = env.last_spawn
                self.assertIn(value, (2, 4))
                self.assertEqual(before_after.exponents[r][c], 0)
                self.assertEqual(env.board.exponents[r][c], {2: 1, 4: 2}[value])
                spawn_values.append(value)
        self.assertGreater(len(spawn_values), 200)
        p_four = spawn_values.count(4) / len(spawn_values)
        self.assertGreater(p_four, 0.04)
        self.assertLess(p_four, 0.17)
        self.assertGreater(spawn_values.count(2), 0)
        self.assertGreater(spawn_values.count(4), 0)


@unittest.skipUnless(ROLLOUT_AVAILABLE, ROLLOUT_SKIP_REASON)
class TestRolloutKernels(unittest.TestCase):
    """Batched kernels vs GAME rules / per-slot FastGameEnv."""

    def test_td_enumerate_batch_matches_fast_env(self):
        exps_list = _kernel_boards()[:120]
        n = len(exps_list)
        self.assertGreater(n, 80)
        active = np.ones(n, dtype=np.bool_)
        active[::9] = False
        data = _enumerate_rollout_candidates(exps_list, active)
        self.assertGreater(data["n_flat"], 100)
        expected_flat = []
        for g, exps in enumerate(exps_list):
            if not active[g]:
                self.assertFalse(bool(data["cand_mask"][g].any()))
                continue
            env = FastGameEnv.from_board_observation(_obs(exps), rng_state=0)
            legal = env.legal_actions()
            for action in range(4):
                if action in legal:
                    after, reward = env.get_afterstate(action)
                    self.assertTrue(bool(data["cand_mask"][g, action]), msg=(g, action))
                    self.assertEqual(
                        int(data["cand_boards"][g, action]), int(_pack(after.exponents))
                    )
                    self.assertEqual(int(data["cand_rewards"][g, action]), int(reward))
                    expected_flat.append(
                        (g, action, int(_pack(after.exponents)), int(reward))
                    )
                else:
                    self.assertFalse(bool(data["cand_mask"][g, action]), msg=(g, action))
                    self.assertEqual(int(data["cand_boards"][g, action]), int(data["boards"][g]))
                    self.assertEqual(int(data["cand_rewards"][g, action]), 0)
        self.assertEqual(data["n_flat"], len(expected_flat))
        for j, (g, action, board, reward) in enumerate(expected_flat):
            self.assertEqual(int(data["flat_slot"][j]), g)
            self.assertEqual(int(data["flat_action"][j]), action)
            self.assertEqual(int(data["flat_boards"][j]), board)

    def test_td_choose_actions_matches_select_best_action(self):
        exps_list = _kernel_boards()[:80]
        n = len(exps_list)
        active = np.ones(n, dtype=np.bool_)
        active[::11] = False
        data = _enumerate_rollout_candidates(exps_list, active)
        rng = np.random.default_rng(2026)
        tie_init = [int(x) for x in rng.integers(0, 2**63, size=n, dtype=np.int64)]

        def run(cand_v):
            chosen = np.full(n, -99, dtype=np.int64)
            tie_state = np.array(tie_init, dtype=np.uint64)
            rollout_module.td_choose_actions(
                active,
                data["cand_mask"],
                data["cand_rewards"],
                cand_v,
                chosen,
                tie_state,
            )
            tied_any = False
            not_first = False
            for g in range(n):
                if not active[g]:
                    self.assertEqual(int(chosen[g]), -99)
                    self.assertEqual(int(tie_state[g]), tie_init[g])
                    continue
                legal = [a for a in range(4) if bool(data["cand_mask"][g, a])]
                scores = [
                    float(data["cand_rewards"][g, a]) + float(cand_v[g, a])
                    for a in legal
                ]
                expected_action, expected_tie = select_best_action(
                    scores, legal, tie_state=tie_init[g]
                )
                self.assertEqual(int(chosen[g]), expected_action, msg=(g, legal, scores))
                self.assertEqual(int(tie_state[g]), expected_tie)
                self.assertIn(int(chosen[g]), legal)
                if expected_tie != tie_init[g]:
                    tied_any = True
                if int(chosen[g]) != legal[0]:
                    not_first = True
            return chosen, tied_any, not_first

        # all-zero values -> reward-only scores, many exact ties across actions
        chosen_zero, tied_any, not_first = run(np.zeros((n, 4), dtype=np.float32))
        self.assertTrue(tied_any, "expected reward ties to advance the tie state")
        self.assertTrue(not_first, "tie-breaking must not always pick the first action")
        # random values -> unique max / occasional ties, still identical to reference
        random_v = rng.normal(0.0, 10.0, size=(n, 4)).astype(np.float32)
        run(random_v)

    def test_ddqn_choose_actions_matches_reference(self):
        exps_list = _kernel_boards()[:70]
        n = len(exps_list)
        active = np.ones(n, dtype=np.bool_)
        active[-5:] = False
        data = _enumerate_rollout_candidates(exps_list, active)
        legal_mask = data["cand_mask"].copy()
        rng = np.random.default_rng(99)
        qvals = rng.normal(0.0, 5.0, size=(n, 4)).astype(np.float32)
        # force exact Q ties on a few active rows with >= 2 legal actions
        tie_rows = [
            g for g in range(n) if active[g] and int(legal_mask[g].sum()) >= 2
        ][:6]
        self.assertGreaterEqual(len(tie_rows), 3)
        for g in tie_rows:
            qvals[g, :] = 1.0

        def reference(eps, policy_state, tie_state):
            # inactive rows are left untouched by the kernel (we seed them with -2)
            chosen = np.full(n, -2, dtype=np.int64)
            for g in range(n):
                if not active[g]:
                    continue
                legal = [a for a in range(4) if legal_mask[g, a]]
                if eps > 0.0:
                    ns, rnd = splitmix64_next(int(policy_state[g]))
                    policy_state[g] = ns
                    if uniform_unit_float(rnd) < eps:
                        ns2, rnd2 = splitmix64_next(ns)
                        policy_state[g] = ns2
                        chosen[g] = legal[rnd2 % len(legal)]
                        continue
                scores = [float(qvals[g, a]) for a in legal]
                action, new_tie = select_best_action(
                    scores, legal, tie_state=int(tie_state[g])
                )
                chosen[g] = action
                tie_state[g] = new_tie
            return chosen, policy_state, tie_state

        for eps in (0.0, 0.25, 0.5, 1.0):
            with self.subTest(epsilon=eps):
                p_init = rng.integers(0, 2**63, size=n, dtype=np.int64).astype(np.uint64)
                t_init = rng.integers(0, 2**63, size=n, dtype=np.int64).astype(np.uint64)
                policy = p_init.copy()
                tie = t_init.copy()
                chosen = np.full(n, -2, dtype=np.int64)
                rollout_module.ddqn_choose_actions(
                    active,
                    qvals,
                    legal_mask,
                    np.float64(eps),
                    policy,
                    tie,
                    chosen,
                )
                ref, ref_policy, ref_tie = reference(eps, p_init.copy(), t_init.copy())
                self.assertEqual(chosen.tolist(), ref.tolist())
                self.assertTrue(np.array_equal(policy, ref_policy))
                self.assertTrue(np.array_equal(tie, ref_tie))
                for g in range(n):
                    if not active[g]:
                        self.assertEqual(int(chosen[g]), -2)
                        self.assertEqual(int(policy[g]), int(p_init[g]))
                        self.assertEqual(int(tie[g]), int(t_init[g]))
                        continue
                    legal = [a for a in range(4) if legal_mask[g, a]]
                    self.assertIn(int(chosen[g]), legal)
                    if eps > 0.0:
                        # every active row consumes at least one policy draw
                        self.assertNotEqual(int(policy[g]), int(p_init[g]))
                    else:
                        self.assertEqual(int(policy[g]), int(p_init[g]))
                if eps == 0.0:
                    # the forced tie rows must have advanced their tie state
                    self.assertTrue(
                        any(int(tie[g]) != int(t_init[g]) for g in tie_rows)
                    )

    def test_ddqn_execute_round_matches_independent_reference(self):
        exps_list = _kernel_boards()[10:70]
        n = len(exps_list)
        active = np.ones(n, dtype=np.bool_)
        active[-6:] = False
        rng = np.random.default_rng(7)
        initial_state = rng.integers(0, 2**63, size=n, dtype=np.int64).astype(np.uint64)
        boards = np.array([int(_pack(e)) for e in exps_list], dtype=np.uint64)
        boards_init = boards.copy()
        rng_state = initial_state.copy()
        score = np.zeros(n, dtype=np.int64)
        moves = np.zeros(n, dtype=np.int64)
        legal_mask = np.zeros((n, 4), dtype=np.bool_)
        chosen = np.full(n, -1, dtype=np.int64)
        for g, exps in enumerate(exps_list):
            legal = [int(a) for a in _obs(exps).to_game_board().legal_actions()]
            for action in range(4):
                legal_mask[g, action] = action in legal
            if active[g]:
                chosen[g] = legal[int(rng.integers(0, len(legal)))]
        tr_state = np.zeros((n, 16), dtype=np.uint8)
        tr_action = np.zeros(n, dtype=np.uint8)
        tr_reward = np.zeros(n, dtype=np.float32)
        tr_next_state = np.zeros((n, 16), dtype=np.uint8)
        tr_done = np.zeros(n, dtype=np.bool_)
        tr_next_mask = np.zeros((n, 4), dtype=np.bool_)
        fin_mask = np.zeros(n, dtype=np.bool_)
        fin_score = np.zeros(n, dtype=np.int64)
        fin_max_tile = np.zeros(n, dtype=np.int64)
        fin_steps = np.zeros(n, dtype=np.int64)
        fin_won = np.zeros(n, dtype=np.bool_)
        error_flag = np.zeros(1, dtype=np.int64)
        tables = _tables()
        n_fin = int(
            rollout_module.ddqn_execute_round(
                active,
                boards,
                rng_state,
                score,
                moves,
                chosen,
                legal_mask,
                tables["row_left"],
                tables["row_right"],
                tables["empty_count"],
                tables["row_adjacent_equal"],
                tr_state,
                tr_action,
                tr_reward,
                tr_next_state,
                tr_done,
                tr_next_mask,
                fin_mask,
                fin_score,
                fin_max_tile,
                fin_steps,
                fin_won,
                error_flag,
            )
        )
        self.assertEqual(int(error_flag[0]), 0)
        expected_fin = 0
        for g in range(n):
            if not active[g]:
                self.assertEqual(int(score[g]), 0)
                self.assertEqual(int(moves[g]), 0)
                self.assertEqual(int(boards[g]), int(boards_init[g]))
                self.assertEqual(int(rng_state[g]), int(initial_state[g]))
                self.assertFalse(bool(fin_mask[g]))
                continue
            obs0 = _obs(exps_list[g])
            legal0 = [int(a) for a in obs0.to_game_board().legal_actions()]
            action = int(chosen[g])
            self.assertIn(action, legal0)
            next_obs, reward, terminal, next_state = _reference_step(
                obs0, int(initial_state[g]), action
            )
            self.assertEqual(tr_state[g].tolist(), _flat(exps_list[g]))
            self.assertEqual(int(tr_action[g]), action)
            self.assertEqual(float(tr_reward[g]), float(reward))
            self.assertEqual(tr_next_state[g].tolist(), _flat(next_obs.exponents))
            self.assertEqual(bool(tr_done[g]), terminal)
            if terminal:
                expected_mask = [False, False, False, False]
            else:
                next_legal = [int(a) for a in next_obs.to_game_board().legal_actions()]
                expected_mask = [a in next_legal for a in range(4)]
            self.assertEqual(tr_next_mask[g].tolist(), expected_mask)
            self.assertEqual(legal_mask[g].tolist(), expected_mask)
            self.assertEqual(int(score[g]), reward)
            self.assertEqual(int(moves[g]), 1)
            self.assertEqual(int(boards[g]), int(_pack(next_obs.exponents)))
            self.assertEqual(int(rng_state[g]), next_state)
            self.assertEqual(bool(fin_mask[g]), terminal)
            if terminal:
                expected_fin += 1
                self.assertEqual(int(fin_score[g]), int(score[g]))
                self.assertEqual(int(fin_steps[g]), 1)
                self.assertEqual(
                    int(fin_max_tile[g]), next_obs.to_game_board().max_tile()
                )
                self.assertEqual(
                    bool(fin_won[g]), next_obs.to_game_board().max_tile() >= 2048
                )
            else:
                self.assertEqual(int(fin_score[g]), 0)
        self.assertEqual(n_fin, expected_fin)

    def test_td_execute_and_emit_round_matches_independent_reference(self):
        exps_list = _kernel_boards()[5:55]
        n = len(exps_list)
        data = _enumerate_rollout_candidates(exps_list, np.ones(n, dtype=np.bool_))
        active = data["active"]
        tables = _tables()
        rng = np.random.default_rng(11)
        initial_state = rng.integers(0, 2**63, size=n, dtype=np.int64).astype(np.uint64)
        boards = data["boards"].copy()
        rng_state = initial_state.copy()
        score = np.zeros(n, dtype=np.int64)
        moves = np.zeros(n, dtype=np.int64)
        cand_boards = data["cand_boards"].copy()
        cand_rewards = data["cand_rewards"].copy()
        cand_mask = data["cand_mask"].copy()
        cand_v = np.zeros((n, 4), dtype=np.float32)
        chosen = np.full(n, -1, dtype=np.int64)
        tie_state = rng.integers(0, 2**63, size=n, dtype=np.int64).astype(np.uint64)
        rollout_module.td_choose_actions(
            active, cand_mask, cand_rewards, cand_v, chosen, tie_state
        )
        chosen_first = chosen.copy()
        pending = np.zeros(n, dtype=np.bool_)
        z_prev = np.zeros(n, dtype=np.uint64)
        tr_cur = np.zeros((n, 16), dtype=np.uint8)
        tr_next = np.zeros((n, 16), dtype=np.uint8)
        tr_next_reward = np.zeros(n, dtype=np.float32)
        tr_terminal = np.zeros(n, dtype=np.bool_)
        fin_mask = np.zeros(n, dtype=np.bool_)
        fin_score = np.zeros(n, dtype=np.int64)
        fin_max_tile = np.zeros(n, dtype=np.int64)
        fin_steps = np.zeros(n, dtype=np.int64)
        fin_won = np.zeros(n, dtype=np.bool_)
        n_fin = int(
            rollout_module.td_execute_round(
                active,
                boards,
                rng_state,
                score,
                moves,
                chosen,
                cand_boards,
                cand_rewards,
                tables["row_left"],
                tables["row_right"],
                tables["empty_count"],
                tables["row_adjacent_equal"],
                pending,
                z_prev,
                tr_cur,
                tr_next,
                tr_next_reward,
                tr_terminal,
                fin_mask,
                fin_score,
                fin_max_tile,
                fin_steps,
                fin_won,
            )
        )
        # second candidate evaluation on the new boards (as the rollout does)
        second = _enumerate_packed(boards, active)
        values = np.array(
            [
                float(int(second["flat_boards"][i]) % 97)
                for i in range(second["n_flat"])
            ],
            dtype=np.float32,
        )
        rollout_module.scatter_candidate_values(
            second["flat_slot"],
            second["flat_action"],
            second["n_flat"],
            values,
            cand_v,
        )
        chosen_after = np.full(n, -1, dtype=np.int64)
        tie_before_second = tie_state.copy()
        rollout_module.td_choose_actions(
            active, second["cand_mask"], second["cand_rewards"], cand_v, chosen_after, tie_state
        )
        rollout_module.td_emit_nonterminal(
            active,
            pending,
            chosen_after,
            second["cand_boards"],
            second["cand_rewards"],
            tr_next,
            tr_next_reward,
            tr_terminal,
        )
        expected_fin = 0
        for g in range(n):
            obs0 = _obs(exps_list[g])
            gb0 = obs0.to_game_board()
            legal0 = [int(a) for a in gb0.legal_actions()]
            a0 = int(chosen_first[g])
            self.assertIn(a0, legal0)
            exp_after0, exp_reward0 = gb0.afterstate(a0)
            next_obs, reward0, terminal, next_state = _reference_step(
                obs0, int(initial_state[g]), a0
            )
            self.assertEqual(tr_cur[g].tolist(), _flat(exp_after0.to_exponents()))
            self.assertEqual(int(z_prev[g]), int(_pack(exp_after0.to_exponents())))
            self.assertEqual(int(score[g]), reward0)
            self.assertEqual(int(moves[g]), 1)
            self.assertEqual(int(rng_state[g]), next_state)
            self.assertEqual(int(boards[g]), int(_pack(next_obs.exponents)))
            self.assertFalse(bool(pending[g]))
            if terminal:
                expected_fin += 1
                self.assertTrue(bool(tr_terminal[g]))
                self.assertEqual(tr_next[g].tolist(), [0] * 16)
                self.assertEqual(float(tr_next_reward[g]), 0.0)
                self.assertTrue(bool(fin_mask[g]))
                self.assertEqual(int(fin_score[g]), reward0)
                self.assertEqual(int(fin_steps[g]), 1)
                self.assertEqual(
                    int(fin_max_tile[g]), next_obs.to_game_board().max_tile()
                )
                self.assertEqual(
                    bool(fin_won[g]), next_obs.to_game_board().max_tile() >= 2048
                )
                self.assertEqual(int(chosen_after[g]), -1)
            else:
                self.assertFalse(bool(tr_terminal[g]))
                self.assertFalse(bool(fin_mask[g]))
                gb1 = next_obs.to_game_board()
                legal1 = [int(a) for a in gb1.legal_actions()]
                a1 = int(chosen_after[g])
                self.assertIn(a1, legal1)
                exp_after1, exp_reward1 = gb1.afterstate(a1)
                self.assertEqual(tr_next[g].tolist(), _flat(exp_after1.to_exponents()))
                self.assertEqual(float(tr_next_reward[g]), float(exp_reward1))
                scores = []
                for action in legal1:
                    g_after, g_reward = gb1.afterstate(action)
                    scores.append(
                        float(g_reward)
                        + float(int(_pack(g_after.to_exponents())) % 97)
                    )
                expected_action, expected_tie = select_best_action(
                    scores, legal1, tie_state=int(tie_before_second[g])
                )
                self.assertEqual(a1, expected_action, msg=g)
                self.assertEqual(int(tie_state[g]), expected_tie)
        self.assertEqual(n_fin, expected_fin)


@unittest.skipUnless(ROLLOUT_AVAILABLE, ROLLOUT_SKIP_REASON)
class TestRolloutEvaluation(unittest.TestCase):
    """Lock-step greedy evaluation == sequential GAME/SplitMix64 reference."""

    def test_evaluate_td_afterstate_matches_sequential_reference(self):
        seeds = [0, 1, 2, 3, 4]
        result = rollout_module.evaluate_td_afterstate(_forward_values_int, seeds)
        expected = _sequential_td_reference(seeds)
        self.assertEqual(result["scores"].tolist(), [e[0] for e in expected])
        self.assertEqual(result["steps"].tolist(), [e[1] for e in expected])
        self.assertEqual(result["max_tiles"].tolist(), [e[2] for e in expected])
        self.assertEqual(result["reached_2048"].tolist(), [e[3] for e in expected])
        self.assertEqual(result["eval_seeds"].tolist(), seeds)
        self.assertEqual(int(result["rounds"]), max(e[1] for e in expected))
        self.assertEqual(result["scores"].dtype, np.int64)
        self.assertEqual(result["steps"].dtype, np.int64)
        self.assertEqual(result["max_tiles"].dtype, np.int64)
        self.assertEqual(result["reached_2048"].dtype, np.bool_)
        # deterministic replay
        again = rollout_module.evaluate_td_afterstate(_forward_values_int, seeds)
        for key in ("scores", "steps", "max_tiles", "reached_2048", "rounds"):
            np.testing.assert_array_equal(result[key], again[key])

    def test_evaluate_double_dqn_matches_sequential_reference(self):
        seeds = [0, 1, 2, 3, 4]
        result = rollout_module.evaluate_double_dqn(_forward_q_int, seeds)
        expected = _sequential_ddqn_reference(seeds)
        self.assertEqual(result["scores"].tolist(), [e[0] for e in expected])
        self.assertEqual(result["steps"].tolist(), [e[1] for e in expected])
        self.assertEqual(result["max_tiles"].tolist(), [e[2] for e in expected])
        self.assertEqual(result["reached_2048"].tolist(), [e[3] for e in expected])
        self.assertEqual(result["eval_seeds"].tolist(), seeds)
        self.assertEqual(int(result["rounds"]), max(e[1] for e in expected))
        self.assertEqual(result["scores"].dtype, np.int64)
        self.assertEqual(result["steps"].dtype, np.int64)
        self.assertEqual(result["max_tiles"].dtype, np.int64)
        self.assertEqual(result["reached_2048"].dtype, np.bool_)
        again = rollout_module.evaluate_double_dqn(_forward_q_int, seeds)
        for key in ("scores", "steps", "max_tiles", "reached_2048", "rounds"):
            np.testing.assert_array_equal(result[key], again[key])

    def test_evaluation_respects_episode_order_and_empty_seeds(self):
        seeds = [7, 3, 11]
        result = rollout_module.evaluate_double_dqn(_forward_q_int, np.asarray(seeds, dtype=np.int64))
        self.assertEqual(result["eval_seeds"].tolist(), seeds)
        self.assertEqual(result["scores"].shape, (3,))
        # each seed's outcome equals the sequential reference for that seed
        for i, seed in enumerate(seeds):
            expected = _sequential_ddqn_reference([seed])[0]
            self.assertEqual(
                (
                    int(result["scores"][i]),
                    int(result["steps"][i]),
                    int(result["max_tiles"][i]),
                    bool(result["reached_2048"][i]),
                ),
                expected,
                msg=seed,
            )


@unittest.skipUnless(ROLLOUT_AVAILABLE, ROLLOUT_SKIP_REASON)
class TestRolloutEndToEnd(unittest.TestCase):
    """Small real rollout objects: emitted transitions + epsilon schedule."""

    def test_td_rollout_emits_correct_afterstate_transitions(self):
        rollout = rollout_module.TDAfterstateRollout(
            num_workers=2,
            games_per_worker=1,
            train_seed=7,
            forward_values=_forward_values_int,
        )
        self.assertEqual(rollout.games, 2)
        rollout.start_all()
        self.assertTrue(bool(rollout.active.all()))
        all_records = []
        total_rows = 0
        completed_before = 0
        round_idx = 0
        for round_idx in range(400):
            active_before = rollout.active.copy()
            boards_before = rollout.boards.copy()
            rng_before = rollout.rng_state.copy()
            chosen_before = rollout.chosen.copy()
            score_before = rollout.score.copy()
            moves_before = rollout.moves.copy()
            batch, records = rollout.run_round(restart=True)
            rows = np.flatnonzero(active_before)
            self.assertEqual(batch.current_exponents.shape, (len(rows), 16))
            self.assertEqual(batch.next_exponents.shape, (len(rows), 16))
            self.assertEqual(batch.next_rewards.shape, (len(rows),))
            self.assertEqual(batch.terminal.shape, (len(rows),))
            self.assertEqual(batch.current_exponents.dtype, np.uint8)
            self.assertEqual(batch.next_exponents.dtype, np.uint8)
            self.assertEqual(batch.next_rewards.dtype, np.float32)
            self.assertEqual(batch.terminal.dtype, np.bool_)
            self.assertEqual(
                [r["episode_index"] for r in records],
                list(range(completed_before, completed_before + len(records))),
            )
            rec_by_slot = {r["slot"]: r for r in records}
            finished_slots = set(rec_by_slot)
            for j, g in enumerate(rows.tolist()):
                obs0 = board_to_observation(boards_before[g])
                gb0 = obs0.to_game_board()
                legal0 = [int(a) for a in gb0.legal_actions()]
                a0 = int(chosen_before[g])
                self.assertIn(a0, legal0, msg=(round_idx, g))
                exp_after, exp_reward = gb0.afterstate(a0)
                next_obs, reward, terminal, next_state = _reference_step(
                    obs0, int(rng_before[g]), a0
                )
                self.assertEqual(reward, int(exp_reward))
                self.assertEqual(
                    batch.current_exponents[j].tolist(), _flat(exp_after.to_exponents())
                )
                self.assertEqual(bool(batch.terminal[j]), terminal)
                self.assertEqual(bool(batch.terminal[j]), g in finished_slots)
                if terminal:
                    self.assertEqual(batch.next_exponents[j].tolist(), [0] * 16)
                    self.assertEqual(float(batch.next_rewards[j]), 0.0)
                    rec = rec_by_slot[g]
                    self.assertEqual(rec["score"], int(score_before[g]) + reward)
                    self.assertEqual(rec["steps"], int(moves_before[g]) + 1)
                    self.assertEqual(
                        rec["max_tile"], next_obs.to_game_board().max_tile()
                    )
                    self.assertEqual(rec["reached_2048"], rec["max_tile"] >= 2048)
                    self.assertGreaterEqual(rec["episode_wall_time_s"], 0.0)
                    # restarted slot: fresh game with a ready legal choice
                    self.assertEqual(int(rollout.score[g]), 0)
                    self.assertEqual(int(rollout.moves[g]), 0)
                    fresh_legal = [
                        int(a)
                        for a in board_to_observation(rollout.boards[g])
                        .to_game_board()
                        .legal_actions()
                    ]
                    self.assertIn(int(rollout.chosen[g]), fresh_legal)
                else:
                    self.assertEqual(int(rollout.boards[g]), int(_pack(next_obs.exponents)))
                    self.assertEqual(int(rollout.rng_state[g]), next_state)
                    self.assertEqual(int(rollout.score[g]), int(score_before[g]) + reward)
                    self.assertEqual(int(rollout.moves[g]), int(moves_before[g]) + 1)
                    gb1 = next_obs.to_game_board()
                    legal1 = [int(a) for a in gb1.legal_actions()]
                    a1 = int(rollout.chosen[g])
                    self.assertIn(a1, legal1)
                    exp_after1, exp_reward1 = gb1.afterstate(a1)
                    self.assertEqual(
                        batch.next_exponents[j].tolist(),
                        _flat(exp_after1.to_exponents()),
                    )
                    self.assertEqual(float(batch.next_rewards[j]), float(exp_reward1))
            completed_before += len(records)
            all_records.extend(records)
            total_rows += len(rows)
            self.assertEqual(rollout.completed, completed_before)
            self.assertEqual(len(all_records), completed_before)
            self.assertEqual(int(rollout.env_steps), total_rows)
            self.assertEqual(int(rollout.generated_positions), total_rows)
            self.assertEqual(int(rollout.saturation_count), 0)
            self.assertTrue(bool(rollout.active.all()))
            if rollout.completed >= 1:
                break
        self.assertGreaterEqual(rollout.completed, 1)
        self.assertLess(round_idx, 399)
        self.assertGreaterEqual(len(all_records), 1)
        for rec in all_records:
            self.assertGreater(rec["score"], 0)
            self.assertGreater(rec["steps"], 0)
            self.assertIn(rec["max_tile"], (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048))

    def test_ddqn_rollout_epsilon_greedy_and_transitions(self):
        rollout = rollout_module.DoubleDQNRollout(
            num_workers=2,
            games_per_worker=1,
            train_seed=7,
            forward_q=_forward_q_int,
        )
        self.assertEqual(rollout.games, 2)
        self.assertAlmostEqual(rollout.epsilon(), 1.0, places=12)
        rollout.start_all()
        total_rows = 0
        completed_before = 0
        for round_idx in range(8):
            active_before = rollout.active.copy()
            env_steps_before = int(rollout.env_steps)
            eps = rollout.epsilon(env_steps_before)
            self.assertAlmostEqual(eps, epsilon_for_env_steps(env_steps_before), places=12)
            boards_before = rollout.boards.copy()
            rng_before = rollout.rng_state.copy()
            chosen_before = rollout.chosen.copy()
            policy_before = rollout.policy_state.copy()
            tie_before = rollout.tie_state.copy()
            mask_before = rollout.legal_mask.copy()
            score_before = rollout.score.copy()
            moves_before = rollout.moves.copy()
            # expected Q values for the start-of-round boards (full rollout batch)
            value_buf = np.zeros((rollout.games, 16, 4, 4), dtype=np.float32)
            rollout_module.encode_all_boards(boards_before, value_buf.reshape(-1))
            q_all = np.asarray(
                rollout.forward_q(value_buf, rollout.games), dtype=np.float32
            ).reshape(rollout.games, 4)

            batch, records = rollout.run_round(restart=True)
            rows = np.flatnonzero(active_before)
            self.assertEqual(batch.states.shape, (len(rows), 16))
            self.assertEqual(batch.actions.shape, (len(rows),))
            self.assertEqual(batch.rewards.shape, (len(rows),))
            self.assertEqual(batch.next_states.shape, (len(rows), 16))
            self.assertEqual(batch.dones.shape, (len(rows),))
            self.assertEqual(batch.next_legal_masks.shape, (len(rows), 4))
            self.assertEqual(batch.states.dtype, np.uint8)
            self.assertEqual(batch.actions.dtype, np.uint8)
            self.assertEqual(batch.rewards.dtype, np.float32)
            self.assertEqual(batch.next_states.dtype, np.uint8)
            self.assertEqual(batch.dones.dtype, np.bool_)
            self.assertEqual(batch.next_legal_masks.dtype, np.bool_)
            rec_by_slot = {r["slot"]: r for r in records}
            finished_slots = set(rec_by_slot)
            for j, g in enumerate(rows.tolist()):
                obs0 = board_to_observation(boards_before[g])
                gb0 = obs0.to_game_board()
                legal0 = [int(a) for a in gb0.legal_actions()]
                self.assertEqual(
                    mask_before[g].tolist(), [a in legal0 for a in range(4)]
                )
                exp_action, exp_policy, exp_tie = _reference_ddqn_choose(
                    q_all[g],
                    legal0,
                    eps,
                    int(policy_before[g]),
                    int(tie_before[g]),
                )
                action = int(batch.actions[j])
                self.assertEqual(action, exp_action, msg=(round_idx, g))
                self.assertIn(action, legal0)
                next_obs, reward, terminal, next_state = _reference_step(
                    obs0, int(rng_before[g]), action
                )
                self.assertEqual(batch.states[j].tolist(), _flat(obs0.exponents))
                self.assertEqual(float(batch.rewards[j]), float(reward))
                self.assertEqual(
                    batch.next_states[j].tolist(), _flat(next_obs.exponents)
                )
                self.assertEqual(bool(batch.dones[j]), terminal)
                if terminal:
                    expected_mask = [False, False, False, False]
                else:
                    next_legal = [
                        int(a) for a in next_obs.to_game_board().legal_actions()
                    ]
                    expected_mask = [a in next_legal for a in range(4)]
                self.assertEqual(batch.next_legal_masks[j].tolist(), expected_mask)
                self.assertEqual(bool(batch.dones[j]), g in finished_slots)
                if terminal:
                    rec = rec_by_slot[g]
                    self.assertEqual(rec["score"], int(score_before[g]) + reward)
                    self.assertEqual(rec["steps"], int(moves_before[g]) + 1)
                    self.assertEqual(
                        rec["max_tile"], next_obs.to_game_board().max_tile()
                    )
                    self.assertEqual(rec["reached_2048"], rec["max_tile"] >= 2048)
                    self.assertEqual(int(rollout.score[g]), 0)
                    self.assertEqual(int(rollout.moves[g]), 0)
                else:
                    self.assertEqual(int(rollout.boards[g]), int(_pack(next_obs.exponents)))
                    self.assertEqual(int(rollout.rng_state[g]), next_state)
                    self.assertEqual(int(rollout.score[g]), int(score_before[g]) + reward)
                    self.assertEqual(int(rollout.moves[g]), int(moves_before[g]) + 1)
                    self.assertEqual(int(rollout.policy_state[g]), exp_policy)
                    self.assertEqual(int(rollout.tie_state[g]), exp_tie)
                    self.assertEqual(rollout.legal_mask[g].tolist(), expected_mask)
                    # DDQN chooses its next action at the start of the next round
                    # (after the current board is encoded); no choice is made here.
            total_rows += len(rows)
            completed_before += len(records)
            self.assertEqual(int(rollout.env_steps), total_rows)
            self.assertEqual(rollout.completed, completed_before)
            self.assertEqual(int(rollout.generated_positions), total_rows)
        self.assertEqual(total_rows, rollout.games * 8)

    def test_ddqn_rollout_epsilon_schedule_values(self):
        rollout = rollout_module.DoubleDQNRollout(
            num_workers=1,
            games_per_worker=1,
            train_seed=7,
            forward_q=_forward_q_int,
        )
        for steps in (0, 1, 100, 250_000, 500_000, 750_000, 999_999, 1_000_000, 1_500_000):
            self.assertAlmostEqual(
                rollout.epsilon(steps), epsilon_for_env_steps(steps), places=12
            )
        custom = rollout_module.DoubleDQNRollout(
            num_workers=1,
            games_per_worker=1,
            train_seed=7,
            forward_q=_forward_q_int,
            epsilon_start=0.5,
            epsilon_end=0.05,
            epsilon_decay_env_steps=100,
        )
        for steps in (0, 25, 50, 75, 100, 150):
            self.assertAlmostEqual(
                custom.epsilon(steps),
                epsilon_for_env_steps(
                    steps, epsilon_start=0.5, epsilon_end=0.05, decay_env_steps=100
                ),
                places=12,
            )
        rollout.start_all()
        batch, _records = rollout.run_round(restart=True)
        self.assertEqual(int(rollout.env_steps), len(batch.actions))
        self.assertAlmostEqual(
            rollout.epsilon(), epsilon_for_env_steps(int(rollout.env_steps)), places=12
        )


@unittest.skipUnless(ROLLOUT_AVAILABLE, ROLLOUT_SKIP_REASON)
class TestBoundaryDrainResume(unittest.TestCase):
    """Boundary drain: frozen slots keep their state; drained slots restart."""

    def _assert_state_equal(self, actual, expected, msg=""):
        self.assertEqual(
            tuple(int(v) for v in actual),
            tuple(int(v) for v in expected),
            msg=msg,
        )

    def test_td_drain_to_and_resume(self):
        rollout = rollout_module.TDAfterstateRollout(
            num_workers=2,
            games_per_worker=1,
            train_seed=7,
            forward_values=_forward_values_int,
        )
        rollout.start_all()
        for _ in range(3):
            rollout.run_round(restart=True)
        self.assertFalse(rollout.draining)
        with self.assertRaises(RuntimeError):
            rollout.resume_after_drain()
        before = {
            g: (
                int(rollout.boards[g]),
                int(rollout.rng_state[g]),
                int(rollout.score[g]),
                int(rollout.moves[g]),
                int(rollout.chosen[g]),
            )
            for g in range(rollout.games)
        }
        with self.assertRaises(ValueError):
            rollout.drain_to(rollout.completed + rollout.games + 5)
        target = rollout.completed + 1
        batches, records = rollout.drain_to(target)
        self.assertEqual(rollout.completed, target)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["slot"], 0)  # first active slot was drained
        self.assertEqual(records[0]["episode_index"], target - 1)
        self.assertTrue(rollout.draining)
        self.assertEqual(int(np.count_nonzero(rollout.active)), 0)
        self.assertGreaterEqual(len(batches), 1)
        for batch in batches:
            self.assertGreater(batch.current_exponents.shape[0], 0)
            self.assertEqual(batch.current_exponents.shape[1], 16)
        # frozen slots were not touched by the drain rounds
        for g in range(1, rollout.games):
            self._assert_state_equal(
                (
                    rollout.boards[g],
                    rollout.rng_state[g],
                    rollout.score[g],
                    rollout.moves[g],
                    rollout.chosen[g],
                ),
                before[g],
                msg=f"frozen slot {g}",
            )
        # nothing left to drain returns empty without mutating
        self.assertEqual(rollout.drain_to(rollout.completed), ([], []))

        rollout.resume_after_drain()
        self.assertFalse(rollout.draining)
        self.assertTrue(bool(rollout.active.all()))
        for g in range(1, rollout.games):
            # frozen slots resume exactly where they were (board/rng/score/moves/choice)
            self._assert_state_equal(
                (
                    rollout.boards[g],
                    rollout.rng_state[g],
                    rollout.score[g],
                    rollout.moves[g],
                    rollout.chosen[g],
                ),
                before[g],
                msg=f"frozen slot {g} after resume",
            )
        # the drained slot has a fresh game with a legal ready choice
        self.assertEqual(int(rollout.score[0]), 0)
        self.assertEqual(int(rollout.moves[0]), 0)
        self.assertNotEqual(int(rollout.boards[0]), before[0][0])
        fresh_legal = [
            int(a)
            for a in board_to_observation(rollout.boards[0])
            .to_game_board()
            .legal_actions()
        ]
        self.assertIn(int(rollout.chosen[0]), fresh_legal)
        # normal training resumes: every slot advances one move
        batch, records = rollout.run_round(restart=True)
        self.assertEqual(batch.current_exponents.shape, (rollout.games, 16))
        self.assertEqual(rollout.completed, target + len(records))
        self.assertTrue(bool(rollout.active.all()))
        with self.assertRaises(RuntimeError):
            rollout.resume_after_drain()

    def test_ddqn_drain_to_and_resume(self):
        rollout = rollout_module.DoubleDQNRollout(
            num_workers=2,
            games_per_worker=1,
            train_seed=7,
            forward_q=_forward_q_int,
        )
        rollout.start_all()
        for _ in range(3):
            rollout.run_round(restart=True)
        self.assertFalse(rollout.draining)
        with self.assertRaises(RuntimeError):
            rollout.resume_after_drain()
        before = {
            g: (
                int(rollout.boards[g]),
                int(rollout.rng_state[g]),
                int(rollout.score[g]),
                int(rollout.moves[g]),
                int(rollout.chosen[g]),
                int(rollout.policy_state[g]),
                int(rollout.tie_state[g]),
                tuple(bool(v) for v in rollout.legal_mask[g]),
            )
            for g in range(rollout.games)
        }
        with self.assertRaises(ValueError):
            rollout.drain_to(rollout.completed + rollout.games + 5)
        target = rollout.completed + 1
        batches, records = rollout.drain_to(target)
        self.assertEqual(rollout.completed, target)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["slot"], 0)
        self.assertTrue(rollout.draining)
        self.assertEqual(int(np.count_nonzero(rollout.active)), 0)
        for g in range(1, rollout.games):
            actual = (
                int(rollout.boards[g]),
                int(rollout.rng_state[g]),
                int(rollout.score[g]),
                int(rollout.moves[g]),
                int(rollout.chosen[g]),
                int(rollout.policy_state[g]),
                int(rollout.tie_state[g]),
                tuple(bool(v) for v in rollout.legal_mask[g]),
            )
            self.assertEqual(actual, before[g], msg=f"frozen slot {g}")
        self.assertEqual(rollout.drain_to(rollout.completed), ([], []))

        rollout.resume_after_drain()
        self.assertFalse(rollout.draining)
        self.assertTrue(bool(rollout.active.all()))
        for g in range(1, rollout.games):
            actual = (
                int(rollout.boards[g]),
                int(rollout.rng_state[g]),
                int(rollout.score[g]),
                int(rollout.moves[g]),
                int(rollout.chosen[g]),
                int(rollout.policy_state[g]),
                int(rollout.tie_state[g]),
                tuple(bool(v) for v in rollout.legal_mask[g]),
            )
            self.assertEqual(actual, before[g], msg=f"frozen slot {g} after resume")
        self.assertEqual(int(rollout.score[0]), 0)
        self.assertEqual(int(rollout.moves[0]), 0)
        self.assertNotEqual(int(rollout.boards[0]), before[0][0])
        fresh_legal = [
            int(a)
            for a in board_to_observation(rollout.boards[0])
            .to_game_board()
            .legal_actions()
        ]
        self.assertEqual(
            rollout.legal_mask[0].tolist(), [a in fresh_legal for a in range(4)]
        )
        # the choice for the freshly started slot is made at the start of the
        # next round (DDQN chooses after encoding the current board)
        batch, records = rollout.run_round(restart=True)
        self.assertEqual(batch.states.shape, (rollout.games, 16))
        self.assertIn(int(batch.actions[0]), fresh_legal)
        self.assertEqual(rollout.completed, target + len(records))
        self.assertTrue(bool(rollout.active.all()))
        with self.assertRaises(RuntimeError):
            rollout.resume_after_drain()
