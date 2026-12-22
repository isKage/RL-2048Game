"""Numba-accelerated 2048 n-tuple kernels for the post-decision branch.

Two algorithms are implemented:

* TD-Afterstate (baseline, one U table): identical semantics to
  src.reproduce.training.kernels.train_afterstate_batch -- the alpha used by
  the reproduce reference is applied directly to every addressed tuple weight
  (no division by the number of tuples).  A parity test checks that this
  branch's kernel produces bitwise-identical weights to the reproduce kernel.
* Coupled Dual-TD (new method, V table + U table): per step

    q_max = max_a [ r(s, a) + U(f(s, a)) ]        (decision, epsilon = 0)
    V(s)  <- V(s)  + alpha_v * (q_max - V(s))     (update A, deterministic)
    s''   ~ spawn(f(s, a))                        (observed transition)
    y_U   = 0 if s'' terminal else V(s'')         (V(s'') read AFTER update A)
    U(s') <- U(s') + alpha_u * (y_U - U(s'))      (update B, no inner max)

Board representation: 16 tile exponents packed as 4-bit nibbles in a uint64
(cell i at bits 4*i, row-major).  Each n-tuple table is a flat float64 array of
17 * 50,625 weights.  The pure 2048 rule primitives live in
src.common.game_rules (algorithm-independent shared module).
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.common.game_rules import (
    _col_code,
    _row_codes,
    add_random_tile_nb,
    apply_move_nb,
    is_terminal_nb,
    max_exponent,
)

from .tables import LUT_W, NUM_TUPLES


# ---------------------------------------------------------------------------
# n-tuple address / evaluation helpers
# ---------------------------------------------------------------------------
@njit(cache=True)
def _fill_addrs(b, row_index, square_index, addrs):
    """Fill addrs[0:17] with the base-15 tuple addresses of board b."""
    r0, r1, r2, r3 = _row_codes(b)
    c0 = _col_code(b, 0)
    c1 = _col_code(b, 1)
    c2 = _col_code(b, 2)
    c3 = _col_code(b, 3)
    addrs[0] = row_index[r0]
    addrs[1] = row_index[r1]
    addrs[2] = row_index[r2]
    addrs[3] = row_index[r3]
    addrs[4] = row_index[c0]
    addrs[5] = row_index[c1]
    addrs[6] = row_index[c2]
    addrs[7] = row_index[c3]
    p00 = r0 & 0xFF
    p01 = (r0 >> 4) & 0xFF
    p02 = (r0 >> 8) & 0xFF
    p10 = r1 & 0xFF
    p11 = (r1 >> 4) & 0xFF
    p12 = (r1 >> 8) & 0xFF
    p20 = r2 & 0xFF
    p21 = (r2 >> 4) & 0xFF
    p22 = (r2 >> 8) & 0xFF
    p30 = r3 & 0xFF
    p31 = (r3 >> 4) & 0xFF
    p32 = (r3 >> 8) & 0xFF
    addrs[8] = square_index[p00 | (p10 << 8)]
    addrs[9] = square_index[p01 | (p11 << 8)]
    addrs[10] = square_index[p02 | (p12 << 8)]
    addrs[11] = square_index[p10 | (p20 << 8)]
    addrs[12] = square_index[p11 | (p21 << 8)]
    addrs[13] = square_index[p12 | (p22 << 8)]
    addrs[14] = square_index[p20 | (p30 << 8)]
    addrs[15] = square_index[p21 | (p31 << 8)]
    addrs[16] = square_index[p22 | (p32 << 8)]


@njit(cache=True)
def _eval_addrs(lut, addrs):
    """Evaluate one n-tuple table from pre-computed tuple addresses."""
    value = np.float64(0.0)
    for t in range(NUM_TUPLES):
        value += lut[t * LUT_W + addrs[t]]
    return value


@njit(cache=True)
def _fill_after_candidates(lut, b, row_left, row_right, row_index, square_index,
                           cand_b, cand_rw, cand_val, cand_ok, cand_addrs):
    """Evaluate every legal action by r + U(afterstate); return the best action.

    Actions are scanned in canonical order 0..3 (UP, RIGHT, DOWN, LEFT) and the
    winner is the first action reaching the strict maximum (ties -> lowest index).
    Returns -1 when no action is legal (terminal board).
    """
    best_a = np.int64(-1)
    best_v = np.float64(-1e300)
    for a in range(4):
        nb, rw = apply_move_nb(b, a, row_left, row_right)
        if nb == b:
            cand_ok[a] = False
            cand_b[a] = np.uint64(0)
            cand_rw[a] = np.int64(0)
            cand_val[a] = np.float64(-1e300)
        else:
            cand_ok[a] = True
            _fill_addrs(nb, row_index, square_index, cand_addrs[a])
            value = np.float64(rw) + _eval_addrs(lut, cand_addrs[a])
            cand_b[a] = nb
            cand_rw[a] = rw
            cand_val[a] = value
            if value > best_v:
                best_v = value
                best_a = a
    return best_a


# ---------------------------------------------------------------------------
# TD-AFTERSTATE (baseline, paper Fig. 6)
# ---------------------------------------------------------------------------
@njit(cache=True)
def train_afterstate_batch(lut, alpha, rng, n_games, scores, max_tiles, moves_out,
                           row_left, row_right, empty_count, row_index, square_index,
                           row_adjacent_equal, tuple_cells, tuple_powers):
    """Play n_games greedy TD-afterstate training games (online updates)."""
    state = rng[0]
    cand_b = np.empty(4, dtype=np.uint64)
    cand_rw = np.empty(4, dtype=np.int64)
    cand_val = np.empty(4, dtype=np.float64)
    cand_ok = np.empty(4, dtype=np.bool_)
    cand_addrs = np.empty((4, NUM_TUPLES), dtype=np.int64)
    next_b = np.empty(4, dtype=np.uint64)
    next_rw = np.empty(4, dtype=np.int64)
    next_val = np.empty(4, dtype=np.float64)
    next_ok = np.empty(4, dtype=np.bool_)
    next_addrs = np.empty((4, NUM_TUPLES), dtype=np.int64)

    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)
        best_a = _fill_after_candidates(lut, b, row_left, row_right, row_index, square_index,
                                        cand_b, cand_rw, cand_val, cand_ok, cand_addrs)
        while best_a >= 0:
            rw = cand_rw[best_a]
            after = cand_b[best_a]
            f_chosen = cand_val[best_a] - np.float64(rw)
            score += rw
            moves += 1
            b_next, state = add_random_tile_nb(after, state, empty_count)
            if is_terminal_nb(b_next, empty_count, row_adjacent_equal):
                delta = alpha * (np.float64(0.0) - f_chosen)
                for t in range(NUM_TUPLES):
                    lut[t * LUT_W + cand_addrs[best_a, t]] += delta
                b = b_next
                break
            nxt_best = _fill_after_candidates(lut, b_next, row_left, row_right, row_index,
                                              square_index, next_b, next_rw, next_val,
                                              next_ok, next_addrs)
            target = next_val[nxt_best]
            delta = alpha * (target - f_chosen)
            for t in range(NUM_TUPLES):
                lut[t * LUT_W + cand_addrs[best_a, t]] += delta
            for a in range(4):
                if next_ok[a]:
                    matches = np.int64(0)
                    for t in range(NUM_TUPLES):
                        if next_addrs[a, t] == cand_addrs[best_a, t]:
                            matches += 1
                    next_val[a] += delta * np.float64(matches)
            for a in range(4):
                cand_b[a] = next_b[a]
                cand_rw[a] = next_rw[a]
                cand_val[a] = next_val[a]
                cand_ok[a] = next_ok[a]
                for t in range(NUM_TUPLES):
                    cand_addrs[a, t] = next_addrs[a, t]
            b = b_next
            best_a = np.int64(-1)
            best_v = np.float64(-1e300)
            for a in range(4):
                if cand_ok[a] and cand_val[a] > best_v:
                    best_v = cand_val[a]
                    best_a = a
        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


@njit(cache=True)
def eval_afterstate_batch(lut, rng, n_games, scores, max_tiles, moves_out,
                          row_left, row_right, empty_count, row_index, square_index,
                          row_adjacent_equal, tuple_cells, tuple_powers):
    """Play n_games greedy evaluation games with an afterstate-value network (U)."""
    state = rng[0]
    addrs = np.empty((4, NUM_TUPLES), dtype=np.int64)
    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)
        while True:
            best_a = np.int64(-1)
            best_v = np.float64(-1e300)
            best_b = np.uint64(0)
            best_rw = np.int64(0)
            for a in range(4):
                nb, rw = apply_move_nb(b, a, row_left, row_right)
                if nb != b:
                    _fill_addrs(nb, row_index, square_index, addrs[a])
                    value = np.float64(rw) + _eval_addrs(lut, addrs[a])
                    if value > best_v:
                        best_v = value
                        best_a = a
                        best_b = nb
                        best_rw = rw
            if best_a < 0:
                break
            score += best_rw
            moves += 1
            b, state = add_random_tile_nb(best_b, state, empty_count)
            if is_terminal_nb(b, empty_count, row_adjacent_equal):
                break
        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


# ---------------------------------------------------------------------------
# COUPLED DUAL-TD (new method: V table + U table, two coupled updates per step)
# ---------------------------------------------------------------------------
@njit(cache=True)
def train_coupled_dual_batch(v_lut, u_lut, alpha_v, alpha_u, rng, n_games,
                             scores, max_tiles, moves_out,
                             row_left, row_right, empty_count, row_index, square_index,
                             row_adjacent_equal, tuple_cells, tuple_powers):
    """Play n_games greedy Coupled Dual-TD training games (online updates).

    Per step (s -> s' -> s''):
      q_max = max_a [r(s,a) + U(f(s,a))]                 (decision)
      V(s)  += alpha_v * (q_max - V(s))                  (update A)
      y_U    = 0 if s'' terminal else V(s'')             (after update A)
      U(s') += alpha_u * (y_U - U(s'))                   (update B)
    """
    state = rng[0]
    cand_b = np.empty(4, dtype=np.uint64)
    cand_rw = np.empty(4, dtype=np.int64)
    cand_val = np.empty(4, dtype=np.float64)
    cand_ok = np.empty(4, dtype=np.bool_)
    cand_addrs = np.empty((4, NUM_TUPLES), dtype=np.int64)
    addrs_s = np.empty(NUM_TUPLES, dtype=np.int64)

    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)

        _fill_addrs(b, row_index, square_index, addrs_s)
        v_s = _eval_addrs(v_lut, addrs_s)
        best_a = _fill_after_candidates(u_lut, b, row_left, row_right, row_index, square_index,
                                        cand_b, cand_rw, cand_val, cand_ok, cand_addrs)

        while best_a >= 0:
            rw = cand_rw[best_a]
            after = cand_b[best_a]
            q_max = cand_val[best_a]              # r + U(afterstate), before any update
            u_chosen = q_max - np.float64(rw)      # U(s') cached from the candidate
            score += rw
            moves += 1

            # ---- update A (deterministic stage, reuse q_max) --------------
            delta_v = alpha_v * (q_max - v_s)
            for t in range(NUM_TUPLES):
                v_lut[t * LUT_W + addrs_s[t]] += delta_v
            v_s = v_s + delta_v

            # ---- stage 2: random tile spawn -> s'' ------------------------
            b_next, state = add_random_tile_nb(after, state, empty_count)

            if is_terminal_nb(b_next, empty_count, row_adjacent_equal):
                # y_U = 0 at a terminal state: U(s') <- U(s') + alpha_u * (0 - U(s'))
                delta_u = alpha_u * (np.float64(0.0) - u_chosen)
                for t in range(NUM_TUPLES):
                    u_lut[t * LUT_W + cand_addrs[best_a, t]] += delta_u
                b = b_next
                break

            # ---- update B (sampled stage: target is V(s'') from updated V) --
            _fill_addrs(b_next, row_index, square_index, addrs_s)
            v_s = _eval_addrs(v_lut, addrs_s)
            delta_u = alpha_u * (v_s - u_chosen)
            for t in range(NUM_TUPLES):
                u_lut[t * LUT_W + cand_addrs[best_a, t]] += delta_u

            b = b_next
            best_a = _fill_after_candidates(u_lut, b, row_left, row_right, row_index,
                                            square_index, cand_b, cand_rw, cand_val,
                                            cand_ok, cand_addrs)

        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


@njit(cache=True)
def eval_coupled_dual_batch(u_lut, rng, n_games, scores, max_tiles, moves_out,
                            row_left, row_right, empty_count, row_index, square_index,
                            row_adjacent_equal, tuple_cells, tuple_powers):
    """Greedy evaluation of Coupled Dual-TD: the policy depends only on U.

    Q_cand(a) = r(s,a) + U(f(s,a)); this is the same greedy rule as
    TD-Afterstate, hence we delegate to the same afterstate-value rollout.
    """
    eval_afterstate_batch(u_lut, rng, n_games, scores, max_tiles, moves_out,
                          row_left, row_right, empty_count, row_index, square_index,
                          row_adjacent_equal, tuple_cells, tuple_powers)


__all__ = [
    "_eval_addrs",
    "_fill_addrs",
    "_fill_after_candidates",
    "eval_afterstate_batch",
    "eval_coupled_dual_batch",
    "train_afterstate_batch",
    "train_coupled_dual_batch",
]
