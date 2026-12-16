"""Numba-accelerated 2048 game + n-tuple TD learning kernels.

The kernels implement exactly the three paper algorithms:

* ``q-learning``    - four state-action networks ``V_a(s)`` (paper Fig. 4)
* ``td-state``      - one state-value network, expectation over all next states (Fig. 5)
* ``td-afterstate`` - one afterstate-value network, one-step afterstate TD (Fig. 6)

Board representation: 16 tile exponents packed as 4-bit nibbles in a
``uint64`` (cell ``i`` at bits ``4*i``; row-major).  The value network is a
flat float64 array of ``17 * 50_625`` weights.  Q-learning uses four such
blocks concatenated (action order UP, RIGHT, DOWN, LEFT).

All kernels are pure functions over NumPy arrays so that they can be cached
by Numba and called from ``trainer.py``; the Python reference implementation
in :mod:`src.agents.td` is the semantic anchor used by the unit tests.
"""

from __future__ import annotations

import numpy as np
from numba import njit

LUT_W = 50625       # 15 ** 4 weights per 4-tuple
NUM_TUPLES = 17     # 4 rows + 4 columns + 9 squares
Q_STRIDE = LUT_W * NUM_TUPLES  # 860_625 weights per Q network


# ---------------------------------------------------------------------------
# Board primitives
# ---------------------------------------------------------------------------
@njit(cache=True)
def _row_codes(b):
    r0 = np.int64(b & np.uint64(0xFFFF))
    r1 = np.int64((b >> np.uint64(16)) & np.uint64(0xFFFF))
    r2 = np.int64((b >> np.uint64(32)) & np.uint64(0xFFFF))
    r3 = np.int64((b >> np.uint64(48)) & np.uint64(0xFFFF))
    return r0, r1, r2, r3


@njit(cache=True)
def _col_code(b, c):
    return np.int64(
        ((b >> np.uint64(4 * c)) & np.uint64(15))
        | (((b >> np.uint64(4 * (c + 4))) & np.uint64(15)) << np.uint64(4))
        | (((b >> np.uint64(4 * (c + 8))) & np.uint64(15)) << np.uint64(8))
        | (((b >> np.uint64(4 * (c + 12))) & np.uint64(15)) << np.uint64(12))
    )


@njit(cache=True)
def _fill_addrs(b, row_index, square_index, addrs):
    """Fill ``addrs[0:17]`` with the base-15 tuple addresses of board ``b``."""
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
    """Evaluate one n-tuple network from pre-computed tuple addresses."""
    value = np.float64(0.0)
    for t in range(NUM_TUPLES):
        value += lut[t * LUT_W + addrs[t]]
    return value


@njit(cache=True)
def _eval_addrs_net(lut, offset, addrs):
    """Evaluate one of the four Q networks (``offset = action * Q_STRIDE``)."""
    value = np.float64(0.0)
    for t in range(NUM_TUPLES):
        value += lut[offset + t * LUT_W + addrs[t]]
    return value


@njit(cache=True)
def apply_move_nb(b, action, row_left, row_right):
    """Apply one 2048 move to board ``b``; returns ``(new_board, reward)``.

    Actions: 0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT.  An illegal move returns
    the unchanged board and reward 0.
    """
    new_b = np.uint64(0)
    reward = np.int64(0)
    if action == 3:  # LEFT
        for r in range(4):
            code = np.int64((b >> np.uint64(16 * r)) & np.uint64(0xFFFF))
            packed = row_left[code]
            new_b |= np.uint64(packed & 0xFFFF) << np.uint64(16 * r)
            reward += packed >> 20
    elif action == 1:  # RIGHT
        for r in range(4):
            code = np.int64((b >> np.uint64(16 * r)) & np.uint64(0xFFFF))
            packed = row_right[code]
            new_b |= np.uint64(packed & 0xFFFF) << np.uint64(16 * r)
            reward += packed >> 20
    elif action == 0:  # UP
        for c in range(4):
            code = _col_code(b, c)
            packed = row_left[code]
            nc = np.uint64(packed & 0xFFFF)
            reward += packed >> 20
            new_b |= (nc & np.uint64(15)) << np.uint64(4 * c)
            new_b |= ((nc >> np.uint64(4)) & np.uint64(15)) << np.uint64(4 * (c + 4))
            new_b |= ((nc >> np.uint64(8)) & np.uint64(15)) << np.uint64(4 * (c + 8))
            new_b |= ((nc >> np.uint64(12)) & np.uint64(15)) << np.uint64(4 * (c + 12))
    else:  # DOWN
        for c in range(4):
            code = _col_code(b, c)
            packed = row_right[code]
            nc = np.uint64(packed & 0xFFFF)
            reward += packed >> 20
            new_b |= (nc & np.uint64(15)) << np.uint64(4 * c)
            new_b |= ((nc >> np.uint64(4)) & np.uint64(15)) << np.uint64(4 * (c + 4))
            new_b |= ((nc >> np.uint64(8)) & np.uint64(15)) << np.uint64(4 * (c + 8))
            new_b |= ((nc >> np.uint64(12)) & np.uint64(15)) << np.uint64(4 * (c + 12))
    return new_b, reward


@njit(cache=True)
def is_terminal_nb(b, empty_count, row_adjacent_equal):
    """True iff board ``b`` has no empty cell and no equal adjacent pair."""
    r0, r1, r2, r3 = _row_codes(b)
    empties = empty_count[r0] + empty_count[r1] + empty_count[r2] + empty_count[r3]
    if empties > 0:
        return False
    if (row_adjacent_equal[r0] or row_adjacent_equal[r1]
            or row_adjacent_equal[r2] or row_adjacent_equal[r3]):
        return False
    if (row_adjacent_equal[_col_code(b, 0)] or row_adjacent_equal[_col_code(b, 1)]
            or row_adjacent_equal[_col_code(b, 2)] or row_adjacent_equal[_col_code(b, 3)]):
        return False
    return True


@njit(cache=True)
def max_exponent(b):
    """Largest tile exponent on board ``b`` (11 means a 2048 tile)."""
    best = np.int64(0)
    for i in range(16):
        value = np.int64((b >> np.uint64(4 * i)) & np.uint64(15))
        if value > best:
            best = value
    return best


@njit(cache=True)
def _next_rand(state):
    """SplitMix64: returns ``(new_state, 64-bit random value)``."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return state, z


@njit(cache=True)
def add_random_tile_nb(b, state, empty_count):
    """Place a random 2-tile (p=0.9) or 4-tile (p=0.1) on a random empty cell."""
    r0, r1, r2, r3 = _row_codes(b)
    empties = empty_count[r0] + empty_count[r1] + empty_count[r2] + empty_count[r3]
    state, rnd = _next_rand(state)
    target = np.int64(rnd % np.uint64(empties))
    seen = np.int64(0)
    cell = np.int64(0)
    for i in range(16):
        if ((b >> np.uint64(4 * i)) & np.uint64(15)) == 0:
            if seen == target:
                cell = i
                break
            seen += 1
    state, rnd2 = _next_rand(state)
    tile = np.uint64(2) if (rnd2 % np.uint64(10)) == 0 else np.uint64(1)
    return b | (tile << np.uint64(4 * cell)), state


# ---------------------------------------------------------------------------
# TD-AFTERSTATE (paper Fig. 6)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _fill_after_candidates(lut, b, row_left, row_right, row_index, square_index,
                           cand_b, cand_rw, cand_val, cand_ok, cand_addrs):
    """Evaluate all legal actions by ``r + V(afterstate)``; return best action."""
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


@njit(cache=True)
def train_afterstate_batch(lut, alpha, rng, n_games, scores, max_tiles, moves_out,
                           row_left, row_right, empty_count, row_index, square_index,
                           row_adjacent_equal, tuple_cells, tuple_powers):
    """Play ``n_games`` greedy TD-afterstate training games (online updates)."""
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
    """Play ``n_games`` greedy evaluation games with a TD-afterstate network."""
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
# Q-LEARNING (paper Fig. 4)
# ---------------------------------------------------------------------------
@njit(cache=True)
def train_q_batch(lut, alpha, rng, n_games, scores, max_tiles, moves_out,
                  row_left, row_right, empty_count, row_index, square_index,
                  row_adjacent_equal, tuple_cells, tuple_powers):
    """Play ``n_games`` greedy Q-learning training games (online updates)."""
    state = rng[0]
    val = np.empty(4, dtype=np.float64)
    ok = np.empty(4, dtype=np.bool_)
    next_val = np.empty(4, dtype=np.float64)
    next_ok = np.empty(4, dtype=np.bool_)
    addrs = np.empty(NUM_TUPLES, dtype=np.int64)
    next_addrs = np.empty(NUM_TUPLES, dtype=np.int64)

    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)
        _fill_addrs(b, row_index, square_index, addrs)
        for a in range(4):
            nb, rw = apply_move_nb(b, a, row_left, row_right)
            if nb == b:
                ok[a] = False
                val[a] = np.float64(-1e300)
            else:
                ok[a] = True
                val[a] = _eval_addrs_net(lut, a * Q_STRIDE, addrs)
        while True:
            best_a = np.int64(-1)
            best_v = np.float64(-1e300)
            for a in range(4):
                if ok[a] and val[a] > best_v:
                    best_v = val[a]
                    best_a = a
            if best_a < 0:
                break
            after, rw = apply_move_nb(b, best_a, row_left, row_right)
            score += rw
            moves += 1
            b_next, state = add_random_tile_nb(after, state, empty_count)
            if is_terminal_nb(b_next, empty_count, row_adjacent_equal):
                delta = alpha * (np.float64(rw) - val[best_a])
                offset = best_a * Q_STRIDE
                for t in range(NUM_TUPLES):
                    lut[offset + t * LUT_W + addrs[t]] += delta
                b = b_next
                break
            _fill_addrs(b_next, row_index, square_index, next_addrs)
            vnext = np.float64(-1e300)
            for a in range(4):
                nb, rw_a = apply_move_nb(b_next, a, row_left, row_right)
                if nb == b_next:
                    next_ok[a] = False
                    next_val[a] = np.float64(-1e300)
                else:
                    next_ok[a] = True
                    v = _eval_addrs_net(lut, a * Q_STRIDE, next_addrs)
                    next_val[a] = v
                    if v > vnext:
                        vnext = v
            target = np.float64(rw) + vnext
            delta = alpha * (target - val[best_a])
            offset = best_a * Q_STRIDE
            for t in range(NUM_TUPLES):
                lut[offset + t * LUT_W + addrs[t]] += delta
            matches = np.int64(0)
            for t in range(NUM_TUPLES):
                if next_addrs[t] == addrs[t]:
                    matches += 1
            next_val[best_a] += delta * np.float64(matches)
            for a in range(4):
                val[a] = next_val[a]
                ok[a] = next_ok[a]
            for t in range(NUM_TUPLES):
                addrs[t] = next_addrs[t]
            b = b_next
        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


@njit(cache=True)
def eval_q_batch(lut, rng, n_games, scores, max_tiles, moves_out,
                 row_left, row_right, empty_count, row_index, square_index,
                 row_adjacent_equal, tuple_cells, tuple_powers):
    """Play ``n_games`` greedy evaluation games with a Q-learning network."""
    state = rng[0]
    addrs = np.empty(NUM_TUPLES, dtype=np.int64)
    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)
        while True:
            _fill_addrs(b, row_index, square_index, addrs)
            best_a = np.int64(-1)
            best_v = np.float64(-1e300)
            for a in range(4):
                nb, rw = apply_move_nb(b, a, row_left, row_right)
                if nb != b:
                    v = _eval_addrs_net(lut, a * Q_STRIDE, addrs)
                    if v > best_v:
                        best_v = v
                        best_a = a
            if best_a < 0:
                break
            after, rw = apply_move_nb(b, best_a, row_left, row_right)
            score += rw
            moves += 1
            b, state = add_random_tile_nb(after, state, empty_count)
            if is_terminal_nb(b, empty_count, row_adjacent_equal):
                break
        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


# ---------------------------------------------------------------------------
# TD-STATE (paper Fig. 5)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _full_board_terminal(b):
    """True iff a *full* board (no empty cell) has no equal adjacent pair."""
    for r in range(4):
        code = np.int64((b >> np.uint64(16 * r)) & np.uint64(0xFFFF))
        for c in range(3):
            if ((code >> np.uint64(4 * c)) & np.uint64(15)) == ((code >> np.uint64(4 * (c + 1))) & np.uint64(15)):
                return False
    for c in range(4):
        code = _col_code(b, c)
        for r in range(3):
            if ((code >> np.uint64(4 * r)) & np.uint64(15)) == ((code >> np.uint64(4 * (r + 1))) & np.uint64(15)):
                return False
    return True


@njit(cache=True)
def _td_fill_candidates(lut, b, row_left, row_right, empty_count, row_index, square_index,
                        tuple_cells, tuple_powers, q_val, q_ok, q_after, q_after_rw):
    """Evaluate all actions by r + sum P(s,a,s_next) V(s_next); return best.

    Terminal successor states contribute V = 0 (MDP convention, matching the
    TD-state update and paper Fig. 5 where V(terminal) = 0).  A successor can
    only be terminal when the afterstate has exactly one empty cell, so the
    special case is local and cheap.
    """
    best_a = np.int64(-1)
    best_v = np.float64(-1e300)
    for a in range(4):
        after, rw = apply_move_nb(b, a, row_left, row_right)
        if after == b:
            q_ok[a] = False
            q_val[a] = np.float64(-1e300)
            q_after[a] = np.uint64(0)
            q_after_rw[a] = np.int64(0)
            continue
        q_ok[a] = True
        r0, r1, r2, r3 = _row_codes(after)
        empties = empty_count[r0] + empty_count[r1] + empty_count[r2] + empty_count[r3]
        term_one = False
        term_two = False
        if empties == 1:
            empty_cell = np.int64(0)
            for i in range(16):
                if ((after >> np.uint64(4 * i)) & np.uint64(15)) == 0:
                    empty_cell = i
                    break
            next_one = after | (np.uint64(1) << np.uint64(4 * empty_cell))
            next_two = after | (np.uint64(2) << np.uint64(4 * empty_cell))
            term_one = _full_board_terminal(next_one)
            term_two = _full_board_terminal(next_two)
        addrs_tmp = np.empty(NUM_TUPLES, dtype=np.int64)
        _fill_addrs(after, row_index, square_index, addrs_tmp)
        f = _eval_addrs(lut, addrs_tmp)
        acc_one = np.float64(0.0)
        acc_two = np.float64(0.0)
        for t in range(NUM_TUPLES):
            base = t * LUT_W + addrs_tmp[t]
            w0 = lut[base]
            for p in range(4):
                if ((after >> np.uint64(4 * tuple_cells[t, p])) & np.uint64(15)) == 0:
                    power = tuple_powers[t, p]
                    acc_one += lut[base + power] - w0
                    acc_two += lut[base + 2 * power] - w0
        numerator = np.float64(empties) * f + 0.9 * acc_one + 0.1 * acc_two
        if term_one:
            numerator -= 0.9 * (f + acc_one)
        if term_two:
            numerator -= 0.1 * (f + acc_two)
        expected = numerator / np.float64(empties) if empties > 0 else f
        value = np.float64(rw) + expected
        q_val[a] = value
        q_after[a] = after
        q_after_rw[a] = rw
        if value > best_v:
            best_v = value
            best_a = a
    return best_a


@njit(cache=True)
def train_tdstate_batch(lut, alpha, rng, n_games, scores, max_tiles, moves_out,
                        row_left, row_right, empty_count, row_index, square_index,
                        row_adjacent_equal, tuple_cells, tuple_powers):
    """Play ``n_games`` greedy TD-state training games (online updates)."""
    state = rng[0]
    q_val = np.empty(4, dtype=np.float64)
    q_ok = np.empty(4, dtype=np.bool_)
    q_after = np.empty(4, dtype=np.uint64)
    q_after_rw = np.empty(4, dtype=np.int64)
    addrs = np.empty(NUM_TUPLES, dtype=np.int64)
    next_addrs = np.empty(NUM_TUPLES, dtype=np.int64)

    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)
        _fill_addrs(b, row_index, square_index, addrs)
        state_val = _eval_addrs(lut, addrs)
        best_a = _td_fill_candidates(lut, b, row_left, row_right, empty_count, row_index,
                                     square_index, tuple_cells, tuple_powers,
                                     q_val, q_ok, q_after, q_after_rw)
        while best_a >= 0:
            rw = q_after_rw[best_a]
            after = q_after[best_a]
            score += rw
            moves += 1
            b_next, state = add_random_tile_nb(after, state, empty_count)
            if is_terminal_nb(b_next, empty_count, row_adjacent_equal):
                delta = alpha * (np.float64(rw) - state_val)
                for t in range(NUM_TUPLES):
                    lut[t * LUT_W + addrs[t]] += delta
                b = b_next
                break
            _fill_addrs(b_next, row_index, square_index, next_addrs)
            v_next_pre = _eval_addrs(lut, next_addrs)
            target = np.float64(rw) + v_next_pre
            delta = alpha * (target - state_val)
            for t in range(NUM_TUPLES):
                lut[t * LUT_W + addrs[t]] += delta
            matches = np.int64(0)
            for t in range(NUM_TUPLES):
                if next_addrs[t] == addrs[t]:
                    matches += 1
            state_val = v_next_pre + delta * np.float64(matches)
            for t in range(NUM_TUPLES):
                addrs[t] = next_addrs[t]
            b = b_next
            best_a = _td_fill_candidates(lut, b, row_left, row_right, empty_count, row_index,
                                         square_index, tuple_cells, tuple_powers,
                                         q_val, q_ok, q_after, q_after_rw)
        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state


@njit(cache=True)
def eval_tdstate_batch(lut, rng, n_games, scores, max_tiles, moves_out,
                       row_left, row_right, empty_count, row_index, square_index,
                       row_adjacent_equal, tuple_cells, tuple_powers):
    """Play ``n_games`` greedy evaluation games with a TD-state network."""
    state = rng[0]
    q_val = np.empty(4, dtype=np.float64)
    q_ok = np.empty(4, dtype=np.bool_)
    q_after = np.empty(4, dtype=np.uint64)
    q_after_rw = np.empty(4, dtype=np.int64)
    for g in range(n_games):
        b = np.uint64(0)
        b, state = add_random_tile_nb(b, state, empty_count)
        b, state = add_random_tile_nb(b, state, empty_count)
        score = np.int64(0)
        moves = np.int64(0)
        best_a = _td_fill_candidates(lut, b, row_left, row_right, empty_count, row_index,
                                     square_index, tuple_cells, tuple_powers,
                                     q_val, q_ok, q_after, q_after_rw)
        while best_a >= 0:
            rw = q_after_rw[best_a]
            after = q_after[best_a]
            score += rw
            moves += 1
            b, state = add_random_tile_nb(after, state, empty_count)
            if is_terminal_nb(b, empty_count, row_adjacent_equal):
                break
            best_a = _td_fill_candidates(lut, b, row_left, row_right, empty_count, row_index,
                                         square_index, tuple_cells, tuple_powers,
                                         q_val, q_ok, q_after, q_after_rw)
        scores[g] = score
        max_tiles[g] = max_exponent(b)
        moves_out[g] = moves
    rng[0] = state