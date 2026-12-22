"""Numba-accelerated 2048 n-tuple kernels for the three stochastic_reward methods.

All methods use the 17 x 4-tuple network over 15 tile values, pure greedy
play (epsilon = 0) and gamma = 1.  The alpha semantics are identical to
``src.post_decision``: every addressed tuple weight receives
``alpha * (target - current)`` directly (never divided by 17).

Three training kernels, all online (one update per game step):

1. ``train_pbrs_td_afterstate_batch`` -- two-stage paired PBRS + Post-Decision TD.
   One table U~.  Decision: ``argmax_a [r_merge + beta*(Phi(s') - Phi(s)) + U~(s')]``.
   Update: ``U~(s') += alpha * (y - U~(s'))`` with target
   ``y = beta*(gamma*Phi(s'') - Phi(s')) + gamma * max_a' [r_merge + beta*(Phi(s'') - Phi(s'')) + U~(s'')]``
   (the inner term is r_det(s'',a') + U~(f(s'',a')) with a' = a' action from s'');
   at terminal s'': ``y = -beta*Phi(s')``.

2. ``train_pbrs_coupled_dual_batch`` -- two-stage paired PBRS + Coupled Dual-TD.
   Tables V~, U~.  Decision/update A as above with q_max = max_a [r_det + U~];
   ``V~(s) += alpha_v*(q_max - V~(s))``; after spawn
   ``y_U = beta*(gamma*Phi(s'') - Phi(s')) + gamma*V~(s'')`` (0 for terminal,
   Phi(terminal)=0 and V~(terminal)=0); ``U~(s') += alpha_u*(y_U - U~(s'))``.

3. ``train_asym_coupled_dual_batch`` -- asymmetric risk-sensitive r_sto + Coupled Dual-TD.
   Tables V, U.  Decision/update A: q_max = max_a [r_merge + U(f(s,a))].
   After spawn: ``delta_sto = gamma*V(s'') - U(s')`` (V(s'')=0 at terminal),
   ``r_sto = lambda_pos*max(0, delta_sto) - lambda_neg*max(0, -delta_sto)``,
   ``U(s') += alpha_u*(r_sto + gamma*V(s'') - U(s'))``.

Evaluation uses the PBRS-corrected greedy rule
``Evaluate(s,a) = r_merge + beta*Phi(f(s,a)) + U~(f(s,a))`` for the two PBRS
methods (beta = 0 degenerates to the standard ``r + U`` rule used by
``asym_coupled_dual`` and by post_decision).

Board representation: 16 tile exponents packed as 4-bit nibbles in a uint64
(cell i at bits 4*i, row-major).  Each n-tuple table is a flat float64 array of
17 * 50,625 weights.  Phi is the 24-edge board potential of potential.py.

Implementation note (mirrors src.post_decision.kernels): in the two single-table
afterstate paths the Q values of the next state are computed once before the
U update and then adjusted by ``delta * matches`` where `matches` counts how
many of the 17 tuple addresses coincide with the updated s' addresses.  This is
the exact incremental form of "re-evaluate U(s'') after updating U(s')" and
avoids a second full candidate pass.  For Coupled Dual-TD the cached V(s) is
updated by ``v_s = v_s + delta_v`` exactly as in the post_decision kernel.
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

from .potential import phi_board_lut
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
def _fill_pbrs_candidates(lut, beta, b, phi_b, row_left, row_right, row_index,
                          square_index, edge_phi, cand_b, cand_rw, cand_phi,
                          cand_val, cand_ok, cand_addrs):
    """Scan all legal actions with ``r_det(s,a) = r + beta*(Phi(s') - Phi(s))``.

    Returns the greedy action (strict ``>`` scan over actions 0..3, so the
    lowest action index wins ties), or -1 when the board is terminal.
    """
    best_a = np.int64(-1)
    best_v = np.float64(-1e300)
    for a in range(4):
        nb, rw = apply_move_nb(b, a, row_left, row_right)
        if nb == b:
            cand_ok[a] = False
            cand_b[a] = np.uint64(0)
            cand_rw[a] = np.int64(0)
            cand_phi[a] = np.float64(0.0)
            cand_val[a] = np.float64(-1e300)
        else:
            cand_ok[a] = True
            _fill_addrs(nb, row_index, square_index, cand_addrs[a])
            phi_a = phi_board_lut(nb, edge_phi)
            value = np.float64(rw) + beta * (phi_a - phi_b) + _eval_addrs(lut, cand_addrs[a])
            cand_b[a] = nb
            cand_rw[a] = rw
            cand_phi[a] = phi_a
            cand_val[a] = value
            if value > best_v:
                best_v = value
                best_a = a
    return best_a


@njit(cache=True)
def _fill_after_candidates(lut, b, row_left, row_right, row_index, square_index,
                           cand_b, cand_rw, cand_val, cand_ok, cand_addrs):
    """Evaluate every legal action by r + U(afterstate); return the best action."""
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
# Method 1: pbrs_td_afterstate
# ---------------------------------------------------------------------------
@njit(cache=True)
def train_pbrs_td_afterstate_batch(u_lut, alpha, beta, gamma, rng, n_games,
                                   scores, max_tiles, moves_out,
                                   row_left, row_right, empty_count, row_index,
                                   square_index, row_adjacent_equal,
                                   tuple_cells, tuple_powers, edge_phi):
    """Greedy online training for PDS-PBRS + Post-Decision TD (one U~ table)."""
    state = rng[0]
    cand_b = np.empty(4, dtype=np.uint64)
    cand_rw = np.empty(4, dtype=np.int64)
    cand_phi = np.empty(4, dtype=np.float64)
    cand_val = np.empty(4, dtype=np.float64)
    cand_ok = np.empty(4, dtype=np.bool_)
    cand_addrs = np.empty((4, NUM_TUPLES), dtype=np.int64)
    next_b = np.empty(4, dtype=np.uint64)
    next_rw = np.empty(4, dtype=np.int64)
    next_phi = np.empty(4, dtype=np.float64)
    next_val = np.empty(4, dtype=np.float64)
    next_ok = np.empty(4, dtype=np.bool_)
    next_addrs = np.empty((4, NUM_TUPLES), dtype=np.int64)

    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)

        phi_s = phi_board_lut(b, edge_phi)
        best_a = _fill_pbrs_candidates(
            u_lut, beta, b, phi_s, row_left, row_right, row_index, square_index,
            edge_phi, cand_b, cand_rw, cand_phi, cand_val, cand_ok, cand_addrs,
        )
        while best_a >= 0:
            rw = cand_rw[best_a]
            after = cand_b[best_a]
            phi_after = cand_phi[best_a]
            r_det = np.float64(rw) + beta * (phi_after - phi_s)
            u_chosen = cand_val[best_a] - r_det
            score += rw
            moves += 1

            b_next, state = add_random_tile_nb(after, state, empty_count)
            if is_terminal_nb(b_next, empty_count, row_adjacent_equal):
                # Phi(s'') = 0 at terminal; gamma * v_next = 0, so y = -beta*Phi(s').
                y = -beta * phi_after
                delta = alpha * (y - u_chosen)
                for t in range(NUM_TUPLES):
                    u_lut[t * LUT_W + cand_addrs[best_a, t]] += delta
                b = b_next
                break

            phi_next = phi_board_lut(b_next, edge_phi)
            nxt_best = _fill_pbrs_candidates(
                u_lut, beta, b_next, phi_next, row_left, row_right, row_index,
                square_index, edge_phi, next_b, next_rw, next_phi, next_val,
                next_ok, next_addrs,
            )
            v_next = next_val[nxt_best]
            r_sto = beta * (gamma * phi_next - phi_after)
            y = r_sto + gamma * v_next
            delta = alpha * (y - u_chosen)
            for t in range(NUM_TUPLES):
                u_lut[t * LUT_W + cand_addrs[best_a, t]] += delta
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
                cand_phi[a] = next_phi[a]
                cand_val[a] = next_val[a]
                cand_ok[a] = next_ok[a]
                for t in range(NUM_TUPLES):
                    cand_addrs[a, t] = next_addrs[a, t]
            b = b_next
            phi_s = phi_next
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


# ---------------------------------------------------------------------------
# Method 2: pbrs_coupled_dual
# ---------------------------------------------------------------------------
@njit(cache=True)
def train_pbrs_coupled_dual_batch(v_lut, u_lut, alpha_v, alpha_u, beta, gamma,
                                  rng, n_games, scores, max_tiles, moves_out,
                                  row_left, row_right, empty_count, row_index,
                                  square_index, row_adjacent_equal,
                                  tuple_cells, tuple_powers, edge_phi):
    """Greedy online training for PDS-PBRS + Coupled Dual-TD (V~ and U~ tables)."""
    state = rng[0]
    cand_b = np.empty(4, dtype=np.uint64)
    cand_rw = np.empty(4, dtype=np.int64)
    cand_phi = np.empty(4, dtype=np.float64)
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
        phi_s = phi_board_lut(b, edge_phi)
        best_a = _fill_pbrs_candidates(
            u_lut, beta, b, phi_s, row_left, row_right, row_index, square_index,
            edge_phi, cand_b, cand_rw, cand_phi, cand_val, cand_ok, cand_addrs,
        )

        while best_a >= 0:
            rw = cand_rw[best_a]
            after = cand_b[best_a]
            phi_after = cand_phi[best_a]
            r_det = np.float64(rw) + beta * (phi_after - phi_s)
            q_max = cand_val[best_a]  # r_det + U~(s'), before any update
            u_chosen = q_max - r_det
            score += rw
            moves += 1

            # ---- update A (deterministic stage; keeps -beta*Phi(s)) --------
            delta_v = alpha_v * (q_max - v_s)
            for t in range(NUM_TUPLES):
                v_lut[t * LUT_W + addrs_s[t]] += delta_v
            v_s = v_s + delta_v

            # ---- stage 2: random tile spawn -> s'' ------------------------
            b_next, state = add_random_tile_nb(after, state, empty_count)

            if is_terminal_nb(b_next, empty_count, row_adjacent_equal):
                # Phi(s'') = 0 and V~(s'') = 0: y_U = -beta*Phi(s').
                y_u = -beta * phi_after
                delta_u = alpha_u * (y_u - u_chosen)
                for t in range(NUM_TUPLES):
                    u_lut[t * LUT_W + cand_addrs[best_a, t]] += delta_u
                b = b_next
                break

            # ---- update B (sampled stage, no inner max) --------------------
            phi_next = phi_board_lut(b_next, edge_phi)
            _fill_addrs(b_next, row_index, square_index, addrs_s)
            v_next = _eval_addrs(v_lut, addrs_s)  # V~ after update A
            y_u = beta * (gamma * phi_next - phi_after) + gamma * v_next
            delta_u = alpha_u * (y_u - u_chosen)
            for t in range(NUM_TUPLES):
                u_lut[t * LUT_W + cand_addrs[best_a, t]] += delta_u

            b = b_next
            phi_s = phi_next
            v_s = v_next  # V(s'') already read from the updated V~ table
            best_a = _fill_pbrs_candidates(
                u_lut, beta, b, phi_s, row_left, row_right, row_index,
                square_index, edge_phi, cand_b, cand_rw, cand_phi, cand_val,
                cand_ok, cand_addrs,
            )

        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


# ---------------------------------------------------------------------------
# Method 3: asym_coupled_dual
# ---------------------------------------------------------------------------
@njit(cache=True)
def train_asym_coupled_dual_batch(v_lut, u_lut, alpha_v, alpha_u, gamma,
                                  lambda_pos, lambda_neg, rng, n_games,
                                  scores, max_tiles, moves_out,
                                  row_left, row_right, empty_count, row_index,
                                  square_index, row_adjacent_equal,
                                  tuple_cells, tuple_powers, edge_phi):
    """Greedy online training for asymmetric risk-sensitive r_sto + Coupled Dual-TD."""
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
        best_a = _fill_after_candidates(
            u_lut, b, row_left, row_right, row_index, square_index,
            cand_b, cand_rw, cand_val, cand_ok, cand_addrs,
        )

        while best_a >= 0:
            rw = cand_rw[best_a]
            after = cand_b[best_a]
            q_max = cand_val[best_a]  # r_merge + U(s'), before any update
            u_chosen = q_max - np.float64(rw)
            score += rw
            moves += 1

            # ---- update A (identical to standard Coupled Dual-TD) ---------
            delta_v = alpha_v * (q_max - v_s)
            for t in range(NUM_TUPLES):
                v_lut[t * LUT_W + addrs_s[t]] += delta_v
            v_s = v_s + delta_v

            # ---- stage 2: random tile spawn -> s'' ------------------------
            b_next, state = add_random_tile_nb(after, state, empty_count)
            terminal = is_terminal_nb(b_next, empty_count, row_adjacent_equal)
            if terminal:
                v_next = np.float64(0.0)  # V(terminal) = 0
            else:
                _fill_addrs(b_next, row_index, square_index, addrs_s)
                v_next = _eval_addrs(v_lut, addrs_s)  # V after update A

            # ---- update B: asymmetric risk-sensitive r_sto ----------------
            delta_sto = gamma * v_next - u_chosen
            r_sto = (
                lambda_pos * max(np.float64(0.0), delta_sto)
                - lambda_neg * max(np.float64(0.0), -delta_sto)
            )
            y_u = r_sto + gamma * v_next
            delta_u = alpha_u * (y_u - u_chosen)
            for t in range(NUM_TUPLES):
                u_lut[t * LUT_W + cand_addrs[best_a, t]] += delta_u

            b = b_next
            if terminal:
                break
            v_s = v_next  # V(s'') already read from the updated V table
            best_a = _fill_after_candidates(
                u_lut, b, row_left, row_right, row_index, square_index,
                cand_b, cand_rw, cand_val, cand_ok, cand_addrs,
            )

        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


# ---------------------------------------------------------------------------
# Greedy evaluation: Evaluate(s,a) = r_merge + beta*Phi(s') + U(s')
# (beta = 0 for asym_coupled_dual, reducing to the standard r + U rule)
# ---------------------------------------------------------------------------
@njit(cache=True)
def eval_stochastic_batch(u_lut, beta, rng, n_games, scores, max_tiles, moves_out,
                          row_left, row_right, empty_count, row_index,
                          square_index, row_adjacent_equal, tuple_cells,
                          tuple_powers, edge_phi):
    """Play n_games greedy evaluation games with the PBRS-corrected rule."""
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
                    value = (
                        np.float64(rw)
                        + beta * phi_board_lut(nb, edge_phi)
                        + _eval_addrs(u_lut, addrs[a])
                    )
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


__all__ = [
    "_eval_addrs",
    "_fill_addrs",
    "_fill_after_candidates",
    "_fill_pbrs_candidates",
    "eval_stochastic_batch",
    "train_asym_coupled_dual_batch",
    "train_pbrs_coupled_dual_batch",
    "train_pbrs_td_afterstate_batch",
]
