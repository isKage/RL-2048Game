"""Lock-step batched rollout engines for the two Deep RL methods.

Why batched?  A single FC-CNN forward on a modern GPU costs ~0.3 ms because of
kernel-launch overhead regardless of whether the batch has 1 or 32 rows.  The
five deterministic *generator workers* required by the protocol are therefore
implemented as five independent SplitMix64 RNG streams, each owning several
concurrent game slots; all active slots advance one move per round so that the
shared GPU forward pass batches the afterstate / state evaluations of every
slot.  This changes neither the game protocol nor any algorithm hyper-parameter:
every slot plays a completely normal 2048 episode from an empty board, the
transition stream is emitted in a deterministic slot order and consumed FIFO by
the trainer.

The batched kernels here call the existing 2014 rule primitives
(``src.training.kernels``) and never re-implement slide/merge/spawn logic.

All env arrays live on the CPU; GPU inference is injected through small
callables so that the rollout code itself is testable on CPU:

* ``forward_values(value_buf_np, n) -> np.ndarray[n]`` for TD-afterstate;
* ``forward_q(value_buf_np, n_rows) -> np.ndarray[n_rows, 4]`` for Double DQN.

``value_buf_np`` is the pre-allocated ``(max_batch, 16, 4, 4)`` float32 buffer
whose first ``n`` rows have already been encoded by Numba.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from numba import njit

from src.training.kernels import (
    _next_rand as _next_rand_nb,
    add_random_tile_nb,
    apply_move_nb,
    is_terminal_nb,
    max_exponent,
)
from src.training.tables import get_tables

from .env_adapter import TileOverflowError, initial_board_nb
from .rng import mix_seed, seeds_for_evaluation, u64, uniform_unit_float, worker_stream_seeds

N_CELLS = 16
N_VALUE_FEATURES = 256  # 16 channels * 16 cells


# ===========================================================================
# Overflow guard (inherited 4-bit board packing: max tile 32768)
# ===========================================================================
@njit(cache=True)
def _has_exp15(board):
    """Whether the board holds a 32768 tile (merging two would need exponent 16)."""
    for i in range(16):
        if ((board >> np.uint64(4 * i)) & np.uint64(15)) == np.uint64(15):
            return True
    return False


@njit(cache=True)
def _tile_sum(board):
    """Sum of tile values (slide+merge preserves it; overflow breaks it)."""
    total = np.int64(0)
    for i in range(16):
        e = np.int64((board >> np.uint64(4 * i)) & np.uint64(15))
        if e > 0:
            total += np.int64(1) << e
    return total


# ===========================================================================
# Numba kernels: shared encoding
# ===========================================================================
@njit(cache=True)
def encode_boards_into(flat_boards, n, out_flat):
    """Encode ``flat_boards[0:n]`` (uint64 boards) into ``out_flat`` float32.

    ``out_flat`` is a flat view of a ``(B, 16, 4, 4)`` buffer (sample-major,
    then channel, then cell).  Only rows ``0..n-1`` are written; rows beyond
    ``n`` are left untouched (the caller reads only the first ``n`` outputs).
    """
    for i in range(n):
        base = i * N_VALUE_FEATURES
        for k in range(N_VALUE_FEATURES):
            out_flat[base + k] = 0.0
        b = flat_boards[i]
        for cell in range(16):
            e = (b >> np.uint64(4 * cell)) & np.uint64(15)
            out_flat[base + np.int64(e) * 16 + cell] = 1.0


@njit(cache=True)
def encode_all_boards(boards, out_flat):
    """Encode every board in ``boards`` (length B) into ``out_flat``."""
    for i in range(boards.shape[0]):
        base = i * N_VALUE_FEATURES
        for k in range(N_VALUE_FEATURES):
            out_flat[base + k] = 0.0
        b = boards[i]
        for cell in range(16):
            e = (b >> np.uint64(4 * cell)) & np.uint64(15)
            out_flat[base + np.int64(e) * 16 + cell] = 1.0


@njit(cache=True)
def board_exponents_row(board, out_row):
    """Write the 16 row-major exponents of ``board`` into ``out_row``."""
    for i in range(16):
        out_row[i] = np.uint8((board >> np.uint64(4 * i)) & np.uint64(15))


# ===========================================================================
# Numba kernels: TD-afterstate
# ===========================================================================
@njit(cache=True)
def td_enumerate_batch(
    boards,
    active,
    row_left,
    row_right,
    cand_boards,
    cand_rewards,
    cand_mask,
    flat_boards,
    flat_slot,
    flat_action,
):
    """Enumerate legal afterstates of every active slot; return flat count."""
    n = 0
    for g in range(boards.shape[0]):
        if not active[g]:
            continue
        b = boards[g]
        risky = _has_exp15(b)
        base_sum = np.int64(0)
        if risky:
            base_sum = _tile_sum(b)
        for a in range(4):
            nb, rw = apply_move_nb(b, a, row_left, row_right)
            if nb != b:
                if risky and _tile_sum(nb) != base_sum:
                    return -1  # 4-bit overflow: two 32768 tiles merged into 65536
                cand_mask[g, a] = True
                cand_boards[g, a] = nb
                cand_rewards[g, a] = rw
                flat_boards[n] = nb
                flat_slot[n] = g
                flat_action[n] = a
                n += 1
            else:
                cand_mask[g, a] = False
                cand_boards[g, a] = b
                cand_rewards[g, a] = 0
    return n


@njit(cache=True)
def scatter_candidate_values(flat_slot, flat_action, n, values, cand_v):
    for i in range(n):
        cand_v[flat_slot[i], flat_action[i]] = values[i]


@njit(cache=True)
def td_choose_actions(active, cand_mask, cand_rewards, cand_v, chosen, tie_state):
    """Greedy 1-ply selection ``argmax r + V(z)`` with seeded tie-breaking."""
    ties = np.empty(4, dtype=np.int64)
    for g in range(chosen.shape[0]):
        if not active[g]:
            continue
        best = np.float64(-1.0e300)
        count = 0
        for a in range(4):
            if cand_mask[g, a]:
                v = np.float64(cand_rewards[g, a]) + np.float64(cand_v[g, a])
                if v > best:
                    best = v
                    count = 1
                    ties[0] = a
                elif v == best:
                    ties[count] = a
                    count += 1
        if count == 0:
            chosen[g] = -1
        elif count == 1:
            chosen[g] = ties[0]
        else:
            ns, rnd = _next_rand_nb(tie_state[g])
            tie_state[g] = ns
            chosen[g] = ties[np.int64(rnd % np.uint64(count))]


@njit(cache=True)
def td_execute_round(
    active,
    boards,
    rng_state,
    score,
    moves,
    chosen,
    cand_boards,
    cand_rewards,
    row_left,
    row_right,
    empty_count,
    row_adjacent_equal,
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
):
    """Execute one chosen action per active slot (move + one random spawn).

    Terminal transitions are completed immediately (target 0); non-terminal
    transitions get their ``z_{t+1}`` and ``r_{t+1}`` filled after the next
    candidate evaluation + action selection (``td_emit_nonterminal``).
    """
    n_fin = 0
    for g in range(boards.shape[0]):
        if not active[g]:
            continue
        a = chosen[g]
        after = cand_boards[g, a]
        rw = cand_rewards[g, a]
        nb, ns = add_random_tile_nb(after, rng_state[g], empty_count)
        terminal = is_terminal_nb(nb, empty_count, row_adjacent_equal)
        board_exponents_row(after, tr_cur[g])
        z_prev[g] = after
        score[g] += rw
        moves[g] += 1
        boards[g] = nb
        rng_state[g] = ns
        if terminal:
            tr_terminal[g] = True
            tr_next_reward[g] = np.float32(0.0)
            for i in range(16):
                tr_next[g, i] = np.uint8(0)
            pending[g] = False
            exp = max_exponent(nb)
            fin_mask[g] = True
            fin_score[g] = score[g]
            fin_max_tile[g] = np.int64(1) << np.int64(exp)
            fin_steps[g] = moves[g]
            fin_won[g] = exp >= 11
            n_fin += 1
        else:
            tr_terminal[g] = False
            pending[g] = True
            fin_mask[g] = False
    return n_fin


@njit(cache=True)
def td_emit_nonterminal(active, pending, chosen, cand_boards, cand_rewards, tr_next, tr_next_reward, tr_terminal):
    """Complete non-terminal transitions with the chosen next afterstate/reward."""
    for g in range(active.shape[0]):
        if not active[g] or not pending[g]:
            continue
        a = chosen[g]
        after = cand_boards[g, a]
        board_exponents_row(after, tr_next[g])
        tr_next_reward[g] = np.float32(cand_rewards[g, a])
        tr_terminal[g] = False
        pending[g] = False


@njit(cache=True)
def td_start_games(
    slots,
    worker_state,
    games_per_worker,
    boards,
    rng_state,
    tie_state,
    score,
    moves,
    chosen,
    pending,
    active,
    empty_count,
):
    """Start a fresh episode in every slot of ``slots`` using worker streams."""
    for i in range(slots.shape[0]):
        g = slots[i]
        w = g // games_per_worker
        st, game_seed = _next_rand_nb(worker_state[w])
        st, tie_seed = _next_rand_nb(st)
        worker_state[w] = st
        b, ns = initial_board_nb(game_seed, empty_count)
        boards[g] = b
        rng_state[g] = ns
        tie_state[g] = tie_seed
        score[g] = 0
        moves[g] = 0
        chosen[g] = -1
        pending[g] = False
        active[g] = True


@njit(cache=True)
def td_eval_init(eval_seeds, boards, rng_state, tie_state, active, empty_count):
    """Initialise evaluation slots directly from the fixed per-episode seed list."""
    for i in range(eval_seeds.shape[0]):
        seed = np.uint64(eval_seeds[i])
        b, ns = initial_board_nb(seed, empty_count)
        boards[i] = b
        rng_state[i] = ns
        st, tie_seed = _next_rand_nb(seed ^ np.uint64(0xA5A5A5A5A5A5A5A5))
        tie_state[i] = tie_seed
        active[i] = True


@njit(cache=True)
def td_eval_execute(
    active,
    boards,
    rng_state,
    score,
    moves,
    chosen,
    cand_boards,
    cand_rewards,
    row_left,
    row_right,
    empty_count,
    row_adjacent_equal,
):
    """One greedy move per active evaluation slot (no transitions emitted)."""
    for g in range(boards.shape[0]):
        if not active[g]:
            continue
        a = chosen[g]
        after = cand_boards[g, a]
        rw = cand_rewards[g, a]
        nb, ns = add_random_tile_nb(after, rng_state[g], empty_count)
        terminal = is_terminal_nb(nb, empty_count, row_adjacent_equal)
        score[g] += rw
        moves[g] += 1
        boards[g] = nb
        rng_state[g] = ns
        if terminal:
            active[g] = False


# ===========================================================================
# Numba kernels: Double DQN
# ===========================================================================
@njit(cache=True)
def ddqn_choose_actions(active, qvals, legal_mask, epsilon, policy_state, tie_state, chosen):
    """Masked epsilon-greedy selection over the legal action subset."""
    ties = np.empty(4, dtype=np.int64)
    for g in range(chosen.shape[0]):
        if not active[g]:
            continue
        explored = False
        if epsilon > 0.0:
            ns, rnd = _next_rand_nb(policy_state[g])
            policy_state[g] = ns
            u = np.float64(rnd >> np.uint64(11)) * 1.1102230246251565e-16
            if u < epsilon:
                count = np.int64(0)
                for a in range(4):
                    if legal_mask[g, a]:
                        count += 1
                ns2, rnd2 = _next_rand_nb(policy_state[g])
                policy_state[g] = ns2
                target = rnd2 % np.uint64(count)
                seen = np.int64(0)
                for a in range(4):
                    if legal_mask[g, a]:
                        if seen == target:
                            chosen[g] = a
                            break
                        seen += 1
                explored = True
        if explored:
            continue
        best = np.float64(-1.0e300)
        count = 0
        for a in range(4):
            if legal_mask[g, a]:
                v = np.float64(qvals[g, a])
                if v > best:
                    best = v
                    count = 1
                    ties[0] = a
                elif v == best:
                    ties[count] = a
                    count += 1
        if count == 0:
            chosen[g] = -1
        elif count == 1:
            chosen[g] = ties[0]
        else:
            ns, rnd = _next_rand_nb(tie_state[g])
            tie_state[g] = ns
            chosen[g] = ties[np.int64(rnd % np.uint64(count))]


@njit(cache=True)
def ddqn_execute_round(
    active,
    boards,
    rng_state,
    score,
    moves,
    chosen,
    legal_mask,
    row_left,
    row_right,
    empty_count,
    row_adjacent_equal,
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
):
    """Execute one chosen move per active slot and record the replay transition."""
    n_fin = 0
    for g in range(boards.shape[0]):
        if not active[g]:
            continue
        a = chosen[g]
        b = boards[g]
        tr_state[g] = 0
        after, rw = apply_move_nb(b, a, row_left, row_right)
        if _has_exp15(b) and _tile_sum(after) != _tile_sum(b):
            error_flag[0] = 1
            return n_fin
        for i in range(16):
            tr_state[g, i] = np.uint8((b >> np.uint64(4 * i)) & np.uint64(15))
        tr_action[g] = np.uint8(a)
        nb, ns = add_random_tile_nb(after, rng_state[g], empty_count)
        terminal = is_terminal_nb(nb, empty_count, row_adjacent_equal)
        board_exponents_row(nb, tr_next_state[g])
        tr_reward[g] = np.float32(rw)
        tr_done[g] = terminal
        for a2 in range(4):
            nm = np.bool_(False)
            if not terminal:
                nbm, _r = apply_move_nb(nb, a2, row_left, row_right)
                nm = nbm != nb
            tr_next_mask[g, a2] = nm
            legal_mask[g, a2] = nm
        score[g] += rw
        moves[g] += 1
        boards[g] = nb
        rng_state[g] = ns
        if terminal:
            exp = max_exponent(nb)
            fin_mask[g] = True
            fin_score[g] = score[g]
            fin_max_tile[g] = np.int64(1) << np.int64(exp)
            fin_steps[g] = moves[g]
            fin_won[g] = exp >= 11
            n_fin += 1
        else:
            fin_mask[g] = False
    return n_fin


@njit(cache=True)
def ddqn_reset_slots(
    slots,
    worker_state,
    games_per_worker,
    boards,
    rng_state,
    tie_state,
    policy_state,
    legal_mask,
    score,
    moves,
    active,
    row_left,
    row_right,
    empty_count,
):
    """Start fresh episodes in ``slots`` and compute their legal action masks."""
    for i in range(slots.shape[0]):
        g = slots[i]
        w = g // games_per_worker
        st, game_seed = _next_rand_nb(worker_state[w])
        st, tie_seed = _next_rand_nb(st)
        st, pol_seed = _next_rand_nb(st)
        worker_state[w] = st
        b, ns = initial_board_nb(game_seed, empty_count)
        boards[g] = b
        rng_state[g] = ns
        tie_state[g] = tie_seed
        policy_state[g] = pol_seed
        score[g] = 0
        moves[g] = 0
        active[g] = True
        for a in range(4):
            nb, rw = apply_move_nb(b, a, row_left, row_right)
            legal_mask[g, a] = nb != b


@njit(cache=True)
def ddqn_eval_init(eval_seeds, boards, rng_state, tie_state, policy_state, legal_mask, active, row_left, row_right, empty_count):
    for i in range(eval_seeds.shape[0]):
        seed = np.uint64(eval_seeds[i])
        b, ns = initial_board_nb(seed, empty_count)
        boards[i] = b
        rng_state[i] = ns
        st, tie_seed = _next_rand_nb(seed ^ np.uint64(0x5A5A5A5A5A5A5A5A))
        st2, pol_seed = _next_rand_nb(st)
        tie_state[i] = tie_seed
        policy_state[i] = pol_seed
        active[i] = True
        for a in range(4):
            nb, rw = apply_move_nb(b, a, row_left, row_right)
            legal_mask[i, a] = nb != b


@njit(cache=True)
def ddqn_eval_execute(
    active,
    boards,
    rng_state,
    score,
    moves,
    chosen,
    legal_mask,
    row_left,
    row_right,
    empty_count,
    row_adjacent_equal,
    error_flag,
):
    for g in range(boards.shape[0]):
        if not active[g]:
            continue
        a = chosen[g]
        b = boards[g]
        after, rw = apply_move_nb(b, a, row_left, row_right)
        if _has_exp15(b) and _tile_sum(after) != _tile_sum(b):
            error_flag[0] = 1
            return
        nb, ns = add_random_tile_nb(after, rng_state[g], empty_count)
        terminal = is_terminal_nb(nb, empty_count, row_adjacent_equal)
        score[g] += rw
        moves[g] += 1
        boards[g] = nb
        rng_state[g] = ns
        if terminal:
            active[g] = False
        else:
            for a2 in range(4):
                nbm, _r = apply_move_nb(nb, a2, row_left, row_right)
                legal_mask[g, a2] = nbm != nb


# ===========================================================================
# Python-side helpers
# ===========================================================================
def _empty_episode_records() -> list[dict[str, Any]]:
    return []


def _finished_episodes(
    fin_mask: np.ndarray,
    fin_score: np.ndarray,
    fin_max_tile: np.ndarray,
    fin_steps: np.ndarray,
    start_times: list[float],
    completed_before: int,
    now: float,
) -> list[dict[str, Any]]:
    """Build episode records for finished slots in ascending slot order."""
    slots = np.flatnonzero(fin_mask)
    records: list[dict[str, Any]] = []
    for j, slot in enumerate(slots.tolist()):
        tile = int(fin_max_tile[slot])
        records.append(
            {
                "episode_index": int(completed_before + j),
                "slot": int(slot),
                "score": int(fin_score[slot]),
                "max_tile": tile,
                "reached_2048": bool(tile >= 2048),
                "steps": int(fin_steps[slot]),
                "episode_wall_time_s": float(max(0.0, now - start_times[slot])),
            }
        )
    return records


@dataclass
class TDAfterstateBatch:
    """Compact TD-afterstate transitions emitted by one round."""

    current_exponents: np.ndarray  # (n, 16) uint8  -- z_t
    next_exponents: np.ndarray  # (n, 16) uint8  -- z_{t+1} (zeros for terminal)
    next_rewards: np.ndarray  # (n,) float32     -- r_{t+1}
    terminal: np.ndarray  # (n,) bool


@dataclass
class DoubleDQNBatch:
    """Compact Double DQN transitions emitted by one round."""

    states: np.ndarray  # (n, 16) uint8
    actions: np.ndarray  # (n,) uint8
    rewards: np.ndarray  # (n,) float32
    next_states: np.ndarray  # (n, 16) uint8
    dones: np.ndarray  # (n,) bool
    next_legal_masks: np.ndarray  # (n, 4) bool


# ===========================================================================
# TD-afterstate rollout
# ===========================================================================
class TDAfterstateRollout:
    """Batched TD-afterstate generator with 5 independent worker streams."""

    def __init__(
        self,
        *,
        num_workers: int = 5,
        games_per_worker: int = 16,
        train_seed: int = 20261216,
        forward_values: Callable[[np.ndarray, int], np.ndarray],
        gamma: float = 1.0,
    ) -> None:
        self.num_workers = int(num_workers)
        self.games_per_worker = int(games_per_worker)
        self.games = self.num_workers * self.games_per_worker
        self.train_seed = int(train_seed)
        self.forward_values = forward_values
        self.gamma = float(gamma)
        self.tables = get_tables()
        self.row_left = self.tables["row_left"]
        self.row_right = self.tables["row_right"]
        self.empty_count = self.tables["empty_count"]
        self.row_adjacent_equal = self.tables["row_adjacent_equal"]
        self.games_count = self.games
        g = self.games
        self.max_candidates = g * 4

        self.boards = np.zeros(g, dtype=np.uint64)
        self.rng_state = np.zeros(g, dtype=np.uint64)
        self.tie_state = np.zeros(g, dtype=np.uint64)
        self.score = np.zeros(g, dtype=np.int64)
        self.moves = np.zeros(g, dtype=np.int64)
        self.active = np.zeros(g, dtype=np.bool_)
        self.chosen = np.full(g, -1, dtype=np.int64)
        self.pending = np.zeros(g, dtype=np.bool_)
        self.z_prev = np.zeros(g, dtype=np.uint64)
        self.cand_boards = np.zeros((g, 4), dtype=np.uint64)
        self.cand_rewards = np.zeros((g, 4), dtype=np.int64)
        self.cand_mask = np.zeros((g, 4), dtype=np.bool_)
        self.cand_v = np.zeros((g, 4), dtype=np.float32)
        self.flat_boards = np.zeros(self.max_candidates, dtype=np.uint64)
        self.flat_slot = np.zeros(self.max_candidates, dtype=np.int64)
        self.flat_action = np.zeros(self.max_candidates, dtype=np.int64)
        self.value_buf = np.zeros((self.max_candidates, 16, 4, 4), dtype=np.float32)
        self.worker_state = np.array(worker_stream_seeds(self.train_seed, self.num_workers), dtype=np.uint64)
        # scratch transition buffers (indexed by slot)
        self._tr_cur = np.zeros((g, 16), dtype=np.uint8)
        self._tr_next = np.zeros((g, 16), dtype=np.uint8)
        self._tr_next_reward = np.zeros(g, dtype=np.float32)
        self._tr_terminal = np.zeros(g, dtype=np.bool_)
        self._fin_mask = np.zeros(g, dtype=np.bool_)
        self._fin_score = np.zeros(g, dtype=np.int64)
        self._fin_max_tile = np.zeros(g, dtype=np.int64)
        self._fin_steps = np.zeros(g, dtype=np.int64)
        self._fin_won = np.zeros(g, dtype=np.bool_)
        self.episode_start_time: list[float] = [0.0] * g

        self.completed = 0
        self.generated_positions = 0
        self.env_steps = 0
        self.saturation_count = 0
        self._draining = False
        self._paused_active: np.ndarray | None = None
        self._drain_slots: np.ndarray | None = None
        self._drain_finished: np.ndarray | None = None

    # -- lifecycle --------------------------------------------------------- #
    def start_all(self) -> None:
        """Start fresh episodes in every slot, then evaluate + choose."""
        slots = np.arange(self.games, dtype=np.int64)
        self._start_slots(slots)
        self._evaluate_and_choose()

    def _start_slots(self, slots: np.ndarray) -> None:
        if slots.size == 0:
            return
        td_start_games(
            slots,
            self.worker_state,
            self.games_per_worker,
            self.boards,
            self.rng_state,
            self.tie_state,
            self.score,
            self.moves,
            self.chosen,
            self.pending,
            self.active,
            self.empty_count,
        )
        now = time.perf_counter()
        for slot in slots.tolist():
            self.episode_start_time[slot] = now

    def _evaluate_and_choose(self, choose_mask: np.ndarray | None = None) -> None:
        n_flat = td_enumerate_batch(
            self.boards,
            self.active,
            self.row_left,
            self.row_right,
            self.cand_boards,
            self.cand_rewards,
            self.cand_mask,
            self.flat_boards,
            self.flat_slot,
            self.flat_action,
        )
        if n_flat < 0:
            raise TileOverflowError(
                "a move would merge two 32768 tiles into 65536, which the inherited "
                "4-bit 2014 board representation cannot hold; this run cannot continue faithfully"
            )
        if n_flat > 0:
            encode_boards_into(self.flat_boards, n_flat, self.value_buf.reshape(-1))
            values = self.forward_values(self.value_buf, n_flat)
            values = np.asarray(values, dtype=np.float32).reshape(-1)
            scatter_candidate_values(self.flat_slot, self.flat_action, n_flat, values, self.cand_v)
        mask = self.active if choose_mask is None else np.asarray(choose_mask, dtype=np.bool_)
        td_choose_actions(
            mask,
            self.cand_mask,
            self.cand_rewards,
            self.cand_v,
            self.chosen,
            self.tie_state,
        )

    # -- one round ---------------------------------------------------------- #
    def run_round(self, *, restart: bool = True) -> tuple[TDAfterstateBatch, list[dict[str, Any]]]:
        """Advance every active slot by one move; return transitions + episodes."""
        active_before = self.active.copy()
        n_active = int(np.count_nonzero(active_before))
        if n_active == 0:
            empty = TDAfterstateBatch(
                np.zeros((0, 16), dtype=np.uint8),
                np.zeros((0, 16), dtype=np.uint8),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.bool_),
            )
            return empty, []

        self._fin_mask[:] = False
        n_fin = td_execute_round(
            self.active,
            self.boards,
            self.rng_state,
            self.score,
            self.moves,
            self.chosen,
            self.cand_boards,
            self.cand_rewards,
            self.row_left,
            self.row_right,
            self.empty_count,
            self.row_adjacent_equal,
            self.pending,
            self.z_prev,
            self._tr_cur,
            self._tr_next,
            self._tr_next_reward,
            self._tr_terminal,
            self._fin_mask,
            self._fin_score,
            self._fin_max_tile,
            self._fin_steps,
            self._fin_won,
        )
        now = time.perf_counter()
        records = _finished_episodes(
            self._fin_mask,
            self._fin_score,
            self._fin_max_tile,
            self._fin_steps,
            self.episode_start_time,
            self.completed,
            now,
        )
        self.completed += int(n_fin)

        finished_slots = np.flatnonzero(self._fin_mask).astype(np.int64)
        if restart:
            # start new games for finished slots, keep the rest running
            self._start_slots(finished_slots)
        else:
            if finished_slots.size:
                self.active[finished_slots] = False

        # evaluate candidates on the new current boards and select next actions
        self._evaluate_and_choose()
        td_emit_nonterminal(
            self.active,
            self.pending,
            self.chosen,
            self.cand_boards,
            self.cand_rewards,
            self._tr_next,
            self._tr_next_reward,
            self._tr_terminal,
        )

        rows = np.flatnonzero(active_before)
        batch = TDAfterstateBatch(
            current_exponents=self._tr_cur[rows].copy(),
            next_exponents=self._tr_next[rows].copy(),
            next_rewards=self._tr_next_reward[rows].copy(),
            terminal=self._tr_terminal[rows].copy(),
        )
        n_emitted = int(rows.size)
        self.generated_positions += n_emitted
        self.env_steps += n_emitted
        self.saturation_count += int(np.count_nonzero(self._tr_cur[rows] > 15))
        self.saturation_count += int(np.count_nonzero(self._tr_next[rows] > 15))
        return batch, records

    # -- boundary drain ------------------------------------------------------ #
    @property
    def draining(self) -> bool:
        return bool(getattr(self, "_draining", False))

    def begin_drain(self, target_completed: int) -> None:
        """Freeze most slots and arm a drain of exactly ``target - completed`` games.

        Only the first ``r`` active slots (``r = target - completed <= G``) are
        advanced with ``restart=False`` until they finish their current games;
        all other slots are frozen mid-game with their state untouched.  The
        trainer processes each drain round (transitions + updates) and then
        calls :meth:`resume_after_drain`.
        """
        if getattr(self, "_draining", False):
            raise RuntimeError("a drain is already in progress")
        need = int(target_completed) - int(self.completed)
        if need <= 0:
            raise ValueError(f"nothing to drain: completed={self.completed}, target={target_completed}")
        if need > int(np.count_nonzero(self.active)):
            raise ValueError(
                f"cannot drain {need} games: only {int(np.count_nonzero(self.active))} active slots"
            )
        saved_active = self.active.copy()
        drain_slots = np.flatnonzero(saved_active)[:need].astype(np.int64)
        self.active[:] = False
        self.active[drain_slots] = True
        self._paused_active = saved_active
        self._drain_slots = drain_slots.copy()
        self._draining = True

    def drain_to(
        self, target_completed: int
    ) -> tuple[list[TDAfterstateBatch], list[dict[str, Any]]]:
        """Convenience helper: arm + run a full drain to the target, returning its batches."""
        need = int(target_completed) - int(self.completed)
        if need <= 0:
            return [], []
        self.begin_drain(target_completed)
        batches: list[TDAfterstateBatch] = []
        episodes: list[dict[str, Any]] = []
        while int(np.count_nonzero(self.active)) > 0:
            batch, recs = self.run_round(restart=False)
            batches.append(batch)
            episodes.extend(recs)
            if self.completed > target_completed:
                raise RuntimeError("drain overshot the target training-game count")
        if self.completed != target_completed:
            raise RuntimeError(
                f"drain ended at {self.completed} games, expected {target_completed}"
            )
        return batches, episodes

    def resume_after_drain(self) -> None:
        """Re-activate frozen slots and start new games for the drained ones."""
        if not getattr(self, "_draining", False):
            raise RuntimeError("resume_after_drain called without a preceding drain_to")
        # Only the slots that were armed for the drain and have finished their
        # game are restarted; all other slots stay frozen with their state
        # (board, chosen action, evaluated candidates) untouched.
        drain_slots = np.asarray(self._drain_slots, dtype=np.int64)
        finished = drain_slots[~self.active[drain_slots]]
        self._start_slots(finished)
        self.active[:] = self._paused_active
        # evaluate candidates for all active slots (paused slots get the same
        # candidates as before); only newly started slots still lack a choice.
        need_choice = np.logical_and(self.active, self.chosen < 0)
        self._evaluate_and_choose(choose_mask=need_choice)
        self._draining = False
        self._paused_active = None
        self._drain_slots = None
        self._drain_finished = None

    # -- checkpoint state ---------------------------------------------------- #
    def state_dict(self) -> dict[str, Any]:
        return {
            "num_workers": self.num_workers,
            "games_per_worker": self.games_per_worker,
            "train_seed": self.train_seed,
            "boards": self.boards.copy(),
            "rng_state": self.rng_state.copy(),
            "tie_state": self.tie_state.copy(),
            "score": self.score.copy(),
            "moves": self.moves.copy(),
            "active": self.active.copy(),
            "chosen": self.chosen.copy(),
            "pending": self.pending.copy(),
            "z_prev": self.z_prev.copy(),
            "cand_boards": self.cand_boards.copy(),
            "cand_rewards": self.cand_rewards.copy(),
            "cand_mask": self.cand_mask.copy(),
            "cand_v": self.cand_v.copy(),
            "worker_state": self.worker_state.copy(),
            "completed": int(self.completed),
            "generated_positions": int(self.generated_positions),
            "env_steps": int(self.env_steps),
            "saturation_count": int(self.saturation_count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["num_workers"]) != self.num_workers or int(state["games_per_worker"]) != self.games_per_worker:
            raise ValueError("rollout state has a different slot layout")
        if int(state["train_seed"]) != self.train_seed:
            raise ValueError("rollout state has a different train_seed")
        for name in (
            "boards",
            "rng_state",
            "tie_state",
            "score",
            "moves",
            "active",
            "chosen",
            "pending",
            "z_prev",
            "cand_boards",
            "cand_rewards",
            "cand_mask",
            "cand_v",
            "worker_state",
        ):
            setattr(self, name, np.asarray(state[name]).copy())
        self.completed = int(state["completed"])
        self.generated_positions = int(state["generated_positions"])
        self.env_steps = int(state["env_steps"])
        self.saturation_count = int(state.get("saturation_count", 0))
        # episode timing is wall-clock metadata; restart from now
        self.episode_start_time = [time.perf_counter()] * self.games
        # pending transitions must not survive a checkpoint boundary
        self.pending[:] = False


# ===========================================================================
# Double DQN rollout
# ===========================================================================
class DoubleDQNRollout:
    """Batched epsilon-greedy generator for Double DQN (uniform replay feed)."""

    def __init__(
        self,
        *,
        num_workers: int = 5,
        games_per_worker: int = 16,
        train_seed: int = 20261216,
        forward_q: Callable[[np.ndarray, int], np.ndarray],
        gamma: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay_env_steps: int = 1_000_000,
    ) -> None:
        self.num_workers = int(num_workers)
        self.games_per_worker = int(games_per_worker)
        self.games = self.num_workers * self.games_per_worker
        self.train_seed = int(train_seed)
        self.forward_q = forward_q
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay_env_steps = int(epsilon_decay_env_steps)
        self.tables = get_tables()
        self.row_left = self.tables["row_left"]
        self.row_right = self.tables["row_right"]
        self.empty_count = self.tables["empty_count"]
        self.row_adjacent_equal = self.tables["row_adjacent_equal"]
        g = self.games

        self.boards = np.zeros(g, dtype=np.uint64)
        self.rng_state = np.zeros(g, dtype=np.uint64)
        self.tie_state = np.zeros(g, dtype=np.uint64)
        self.policy_state = np.zeros(g, dtype=np.uint64)
        self.legal_mask = np.zeros((g, 4), dtype=np.bool_)
        self.score = np.zeros(g, dtype=np.int64)
        self.moves = np.zeros(g, dtype=np.int64)
        self.active = np.zeros(g, dtype=np.bool_)
        self.chosen = np.full(g, -1, dtype=np.int64)
        self.qvals = np.zeros((g, 4), dtype=np.float32)
        self.value_buf = np.zeros((g, 16, 4, 4), dtype=np.float32)
        self.worker_state = np.array(worker_stream_seeds(self.train_seed, self.num_workers), dtype=np.uint64)

        self._tr_state = np.zeros((g, 16), dtype=np.uint8)
        self._tr_action = np.zeros(g, dtype=np.uint8)
        self._tr_reward = np.zeros(g, dtype=np.float32)
        self._tr_next_state = np.zeros((g, 16), dtype=np.uint8)
        self._tr_done = np.zeros(g, dtype=np.bool_)
        self._tr_next_mask = np.zeros((g, 4), dtype=np.bool_)
        self._fin_mask = np.zeros(g, dtype=np.bool_)
        self._fin_score = np.zeros(g, dtype=np.int64)
        self._fin_max_tile = np.zeros(g, dtype=np.int64)
        self._fin_steps = np.zeros(g, dtype=np.int64)
        self._fin_won = np.zeros(g, dtype=np.bool_)
        self._error_flag = np.zeros(1, dtype=np.int64)
        self.episode_start_time: list[float] = [0.0] * g

        self.completed = 0
        self.env_steps = 0
        self.generated_positions = 0
        self._draining = False
        self._paused_active: np.ndarray | None = None
        self._drain_slots: np.ndarray | None = None
        self._drain_finished: np.ndarray | None = None

    # -- lifecycle ---------------------------------------------------------- #
    def start_all(self) -> None:
        slots = np.arange(self.games, dtype=np.int64)
        ddqn_reset_slots(
            slots,
            self.worker_state,
            self.games_per_worker,
            self.boards,
            self.rng_state,
            self.tie_state,
            self.policy_state,
            self.legal_mask,
            self.score,
            self.moves,
            self.active,
            self.row_left,
            self.row_right,
            self.empty_count,
        )
        now = time.perf_counter()
        for slot in range(self.games):
            self.episode_start_time[slot] = now

    def epsilon(self, env_steps: int | None = None) -> float:
        steps = self.env_steps if env_steps is None else int(env_steps)
        frac = min(1.0, max(0.0, float(steps) / float(self.epsilon_decay_env_steps)))
        return float(self.epsilon_start + (self.epsilon_end - self.epsilon_start) * frac)

    # -- one round ---------------------------------------------------------- #
    def run_round(self, *, restart: bool = True) -> tuple[DoubleDQNBatch, list[dict[str, Any]]]:
        active_before = self.active.copy()
        n_active = int(np.count_nonzero(active_before))
        if n_active == 0:
            empty = DoubleDQNBatch(
                np.zeros((0, 16), dtype=np.uint8),
                np.zeros((0,), dtype=np.uint8),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 16), dtype=np.uint8),
                np.zeros((0,), dtype=np.bool_),
                np.zeros((0, 4), dtype=np.bool_),
            )
            return empty, []

        # Both normal and boundary-drain rounds are *training* rollouts, so the
        # behaviour policy always follows the epsilon schedule on env_steps.
        eps = self.epsilon(self.env_steps)
        # evaluate Q for the current boards (fixed batch = all slots)
        encode_all_boards(self.boards, self.value_buf.reshape(-1))
        qvals = self.forward_q(self.value_buf, self.games)
        self.qvals[:, :] = np.asarray(qvals, dtype=np.float32).reshape(self.games, 4)
        ddqn_choose_actions(
            self.active,
            self.qvals,
            self.legal_mask,
            np.float64(eps),
            self.policy_state,
            self.tie_state,
            self.chosen,
        )
        # execute one move per active slot
        self._error_flag[0] = 0
        self._fin_mask[:] = False
        n_fin = ddqn_execute_round(
            self.active,
            self.boards,
            self.rng_state,
            self.score,
            self.moves,
            self.chosen,
            self.legal_mask,
            self.row_left,
            self.row_right,
            self.empty_count,
            self.row_adjacent_equal,
            self._tr_state,
            self._tr_action,
            self._tr_reward,
            self._tr_next_state,
            self._tr_done,
            self._tr_next_mask,
            self._fin_mask,
            self._fin_score,
            self._fin_max_tile,
            self._fin_steps,
            self._fin_won,
            self._error_flag,
        )
        if self._error_flag[0] != 0:
            raise TileOverflowError(
                "a move would merge two 32768 tiles into 65536, which the inherited "
                "4-bit 2014 board representation cannot hold; this run cannot continue faithfully"
            )
        now = time.perf_counter()
        records = _finished_episodes(
            self._fin_mask,
            self._fin_score,
            self._fin_max_tile,
            self._fin_steps,
            self.episode_start_time,
            self.completed,
            now,
        )
        self.completed += int(n_fin)
        finished_slots = np.flatnonzero(self._fin_mask).astype(np.int64)
        if restart:
            ddqn_reset_slots(
                finished_slots,
                self.worker_state,
                self.games_per_worker,
                self.boards,
                self.rng_state,
                self.tie_state,
                self.policy_state,
                self.legal_mask,
                self.score,
                self.moves,
                self.active,
                self.row_left,
                self.row_right,
                self.empty_count,
            )
            now2 = time.perf_counter()
            for slot in finished_slots.tolist():
                self.episode_start_time[slot] = now2
        else:
            if finished_slots.size:
                self.active[finished_slots] = False

        rows = np.flatnonzero(active_before)
        batch = DoubleDQNBatch(
            states=self._tr_state[rows].copy(),
            actions=self._tr_action[rows].copy(),
            rewards=self._tr_reward[rows].copy(),
            next_states=self._tr_next_state[rows].copy(),
            dones=self._tr_done[rows].copy(),
            next_legal_masks=self._tr_next_mask[rows].copy(),
        )
        n_emitted = int(rows.size)
        self.env_steps += n_emitted
        self.generated_positions += n_emitted
        return batch, records

    # -- boundary drain ------------------------------------------------------ #
    @property
    def draining(self) -> bool:
        return bool(getattr(self, "_draining", False))

    def begin_drain(self, target_completed: int) -> None:
        """Freeze most slots and arm a drain of exactly ``target - completed`` games."""
        if getattr(self, "_draining", False):
            raise RuntimeError("a drain is already in progress")
        need = int(target_completed) - int(self.completed)
        if need <= 0:
            raise ValueError(f"nothing to drain: completed={self.completed}, target={target_completed}")
        if need > int(np.count_nonzero(self.active)):
            raise ValueError(
                f"cannot drain {need} games: only {int(np.count_nonzero(self.active))} active slots"
            )
        saved_active = self.active.copy()
        drain_slots = np.flatnonzero(saved_active)[:need].astype(np.int64)
        self.active[:] = False
        self.active[drain_slots] = True
        self._paused_active = saved_active
        self._drain_slots = drain_slots.copy()
        self._draining = True

    def drain_to(self, target_completed: int) -> tuple[list[DoubleDQNBatch], list[dict[str, Any]]]:
        need = int(target_completed) - int(self.completed)
        if need <= 0:
            return [], []
        self.begin_drain(target_completed)
        batches: list[DoubleDQNBatch] = []
        episodes: list[dict[str, Any]] = []
        while int(np.count_nonzero(self.active)) > 0:
            batch, recs = self.run_round(restart=False)
            batches.append(batch)
            episodes.extend(recs)
            if self.completed > target_completed:
                raise RuntimeError("drain overshot the target training-game count")
        if self.completed != target_completed:
            raise RuntimeError(
                f"drain ended at {self.completed} games, expected {target_completed}"
            )
        return batches, episodes

    def resume_after_drain(self) -> None:
        """Re-activate frozen slots and start new games for the drained ones."""
        if not getattr(self, "_draining", False):
            raise RuntimeError("resume_after_drain called without a preceding drain_to")
        drain_slots = np.asarray(self._drain_slots, dtype=np.int64)
        finished = drain_slots[~self.active[drain_slots]]
        ddqn_reset_slots(
            finished,
            self.worker_state,
            self.games_per_worker,
            self.boards,
            self.rng_state,
            self.tie_state,
            self.policy_state,
            self.legal_mask,
            self.score,
            self.moves,
            self.active,
            self.row_left,
            self.row_right,
            self.empty_count,
        )
        now = time.perf_counter()
        for slot in finished.tolist():
            self.episode_start_time[slot] = now
        self.active[:] = self._paused_active
        self._draining = False
        self._paused_active = None
        self._drain_slots = None
        self._drain_finished = None

    # -- checkpoint state ---------------------------------------------------- #
    def state_dict(self) -> dict[str, Any]:
        return {
            "num_workers": self.num_workers,
            "games_per_worker": self.games_per_worker,
            "train_seed": self.train_seed,
            "boards": self.boards.copy(),
            "rng_state": self.rng_state.copy(),
            "tie_state": self.tie_state.copy(),
            "policy_state": self.policy_state.copy(),
            "legal_mask": self.legal_mask.copy(),
            "score": self.score.copy(),
            "moves": self.moves.copy(),
            "active": self.active.copy(),
            "chosen": self.chosen.copy(),
            "worker_state": self.worker_state.copy(),
            "completed": int(self.completed),
            "env_steps": int(self.env_steps),
            "generated_positions": int(self.generated_positions),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["num_workers"]) != self.num_workers or int(state["games_per_worker"]) != self.games_per_worker:
            raise ValueError("rollout state has a different slot layout")
        if int(state["train_seed"]) != self.train_seed:
            raise ValueError("rollout state has a different train_seed")
        for name in (
            "boards",
            "rng_state",
            "tie_state",
            "policy_state",
            "legal_mask",
            "score",
            "moves",
            "active",
            "chosen",
            "worker_state",
        ):
            setattr(self, name, np.asarray(state[name]).copy())
        self.completed = int(state["completed"])
        self.env_steps = int(state["env_steps"])
        self.generated_positions = int(state["generated_positions"])
        self.episode_start_time = [time.perf_counter()] * self.games


# ===========================================================================
# Batched greedy evaluation (1,000 games on the fixed evaluation seed list)
# ===========================================================================
def evaluate_td_afterstate(
    forward_values: Callable[[np.ndarray, int], np.ndarray],
    eval_seeds: np.ndarray | list[int],
    *,
    gamma: float = 1.0,
) -> dict[str, np.ndarray]:
    """Play all evaluation games greedily and in lock-step; return per-game arrays."""
    seeds = np.asarray(eval_seeds, dtype=np.uint64)
    n = int(seeds.shape[0])
    tables = get_tables()
    row_left, row_right = tables["row_left"], tables["row_right"]
    empty_count, row_adjacent_equal = tables["empty_count"], tables["row_adjacent_equal"]

    boards = np.zeros(n, dtype=np.uint64)
    rng_state = np.zeros(n, dtype=np.uint64)
    tie_state = np.zeros(n, dtype=np.uint64)
    score = np.zeros(n, dtype=np.int64)
    moves = np.zeros(n, dtype=np.int64)
    active = np.zeros(n, dtype=np.bool_)
    chosen = np.full(n, -1, dtype=np.int64)
    cand_boards = np.zeros((n, 4), dtype=np.uint64)
    cand_rewards = np.zeros((n, 4), dtype=np.int64)
    cand_mask = np.zeros((n, 4), dtype=np.bool_)
    cand_v = np.zeros((n, 4), dtype=np.float32)
    flat_boards = np.zeros(n * 4, dtype=np.uint64)
    flat_slot = np.zeros(n * 4, dtype=np.int64)
    flat_action = np.zeros(n * 4, dtype=np.int64)
    value_buf = np.zeros((n * 4, 16, 4, 4), dtype=np.float32)

    td_eval_init(seeds, boards, rng_state, tie_state, active, empty_count)
    rounds = 0
    while True:
        n_active = int(np.count_nonzero(active))
        if n_active == 0:
            break
        n_flat = td_enumerate_batch(
            boards,
            active,
            row_left,
            row_right,
            cand_boards,
            cand_rewards,
            cand_mask,
            flat_boards,
            flat_slot,
            flat_action,
        )
        if n_flat < 0:
            raise TileOverflowError(
                "evaluation reached a 32768+32768 merge that the inherited 4-bit board "
                "representation cannot represent"
            )
        encode_boards_into(flat_boards, n_flat, value_buf.reshape(-1))
        values = np.asarray(forward_values(value_buf, n_flat), dtype=np.float32).reshape(-1)
        scatter_candidate_values(flat_slot, flat_action, n_flat, values, cand_v)
        td_choose_actions(active, cand_mask, cand_rewards, cand_v, chosen, tie_state)
        td_eval_execute(
            active,
            boards,
            rng_state,
            score,
            moves,
            chosen,
            cand_boards,
            cand_rewards,
            row_left,
            row_right,
            empty_count,
            row_adjacent_equal,
        )
        rounds += 1
    max_exp = np.zeros(n, dtype=np.int64)
    for g in range(n):
        max_exp[g] = max_exponent(boards[g])
    max_tiles = np.left_shift(np.int64(1), max_exp)
    max_tiles[max_exp == 0] = 0
    return {
        "scores": score.astype(np.int64),
        "steps": moves.astype(np.int64),
        "max_tiles": max_tiles.astype(np.int64),
        "reached_2048": (max_exp >= 11).astype(np.bool_),
        "eval_seeds": seeds.astype(np.int64),
        "rounds": np.int64(rounds),
    }


def evaluate_double_dqn(
    forward_q: Callable[[np.ndarray, int], np.ndarray],
    eval_seeds: np.ndarray | list[int],
) -> dict[str, np.ndarray]:
    """Play all evaluation games greedily (epsilon=0) in lock-step."""
    seeds = np.asarray(eval_seeds, dtype=np.uint64)
    n = int(seeds.shape[0])
    tables = get_tables()
    row_left, row_right = tables["row_left"], tables["row_right"]
    empty_count, row_adjacent_equal = tables["empty_count"], tables["row_adjacent_equal"]

    boards = np.zeros(n, dtype=np.uint64)
    rng_state = np.zeros(n, dtype=np.uint64)
    tie_state = np.zeros(n, dtype=np.uint64)
    policy_state = np.zeros(n, dtype=np.uint64)
    legal_mask = np.zeros((n, 4), dtype=np.bool_)
    score = np.zeros(n, dtype=np.int64)
    moves = np.zeros(n, dtype=np.int64)
    active = np.zeros(n, dtype=np.bool_)
    chosen = np.full(n, -1, dtype=np.int64)
    value_buf = np.zeros((n, 16, 4, 4), dtype=np.float32)

    ddqn_eval_init(
        seeds, boards, rng_state, tie_state, policy_state, legal_mask, active, row_left, row_right, empty_count
    )
    error_flag = np.zeros(1, dtype=np.int64)
    rounds = 0
    while True:
        n_active = int(np.count_nonzero(active))
        if n_active == 0:
            break
        encode_all_boards(boards, value_buf.reshape(-1))
        qvals = np.asarray(forward_q(value_buf, n), dtype=np.float32).reshape(n, 4)
        ddqn_choose_actions(
            active,
            qvals,
            legal_mask,
            np.float64(0.0),
            policy_state,
            tie_state,
            chosen,
        )
        error_flag[0] = 0
        ddqn_eval_execute(
            active,
            boards,
            rng_state,
            score,
            moves,
            chosen,
            legal_mask,
            row_left,
            row_right,
            empty_count,
            row_adjacent_equal,
            error_flag,
        )
        if error_flag[0] != 0:
            raise TileOverflowError(
                "evaluation reached a 32768+32768 merge that the inherited 4-bit board "
                "representation cannot represent"
            )
        rounds += 1
    max_exp = np.zeros(n, dtype=np.int64)
    for g in range(n):
        max_exp[g] = max_exponent(boards[g])
    max_tiles = np.left_shift(np.int64(1), max_exp)
    max_tiles[max_exp == 0] = 0
    return {
        "scores": score.astype(np.int64),
        "steps": moves.astype(np.int64),
        "max_tiles": max_tiles.astype(np.int64),
        "reached_2048": (max_exp >= 11).astype(np.bool_),
        "eval_seeds": seeds.astype(np.int64),
        "rounds": np.int64(rounds),
    }


__all__ = [
    "DoubleDQNBatch",
    "DoubleDQNRollout",
    "TileOverflowError",
    "TDAfterstateBatch",
    "TDAfterstateRollout",
    "board_exponents_row",
    "ddqn_choose_actions",
    "ddqn_eval_execute",
    "ddqn_eval_init",
    "ddqn_execute_round",
    "ddqn_reset_slots",
    "encode_all_boards",
    "encode_boards_into",
    "evaluate_double_dqn",
    "evaluate_td_afterstate",
    "scatter_candidate_values",
    "td_choose_actions",
    "td_emit_nonterminal",
    "td_enumerate_batch",
    "td_eval_execute",
    "td_eval_init",
    "td_execute_round",
    "td_start_games",
]
