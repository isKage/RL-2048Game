"""Controlled TD-state terminal-successor diagnostic (supports the report discussion).

Runs three variants of the TD-state EVALUATE / TD-target terminal handling at a
reduced 100,000-game budget (single seed, 200 evaluation games) to show why the
reproduction's TD-state result exceeds the value reported in the paper:

* ``skip_eval+zero_target`` -- our implementation: V(terminal)=0 in EVALUATE and
  in the TD target (MDP convention, matching Q-learning / TD-afterstate);
* ``literal_eval+zero_target`` -- network output counted for terminal successors
  in EVALUATE, target still zero at terminal;
* ``literal_eval+literal_target`` -- literal paper Fig. 5 pseudocode: network
  output used for terminal successors in both EVALUATE and the TD target.

Usage (from the project root, rl conda env)::

    python tests/report/td_state_terminal_diagnostic.py --games 100000

The script only imports the Numba kernels/tables and writes nothing to the
repository; it prints one summary line per variant.  Reported numbers in
``outputs/reports/reproduce/reproduce.tex`` at 100,000 games (seed 20240614):
89.5% / 48,070; 80.0% / 36,217; 42.5% / 21,837.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from numba import njit
from src.reproduce.training import kernels as K
from src.reproduce.training.tables import get_tables, zero_lut, zero_q_lut

LUT_W = K.LUT_W
NUM_TUPLES = K.NUM_TUPLES

@njit(cache=False)
def candidates_variant(lut, b, row_left, row_right, empty_count, row_index, square_index,
                       row_adjacent_equal, tuple_cells, tuple_powers,
                       skip_terminal_in_eval, zero_terminal_target,
                       q_val, q_ok, q_after, q_after_rw):
    best_a = np.int64(-1)
    best_v = np.float64(-1e300)
    for a in range(4):
        after, rw = K.apply_move_nb(b, a, row_left, row_right)
        if after == b:
            q_ok[a] = False; q_val[a] = np.float64(-1e300)
            q_after[a] = np.uint64(0); q_after_rw[a] = np.int64(0)
            continue
        q_ok[a] = True
        r0, r1, r2, r3 = K._row_codes(after)
        empties = empty_count[r0] + empty_count[r1] + empty_count[r2] + empty_count[r3]
        term_one = False; term_two = False
        if empties == 1:
            empty_cell = np.int64(0)
            for i in range(16):
                if ((after >> np.uint64(4 * i)) & np.uint64(15)) == 0:
                    empty_cell = i; break
            next_one = after | (np.uint64(1) << np.uint64(4 * empty_cell))
            next_two = after | (np.uint64(2) << np.uint64(4 * empty_cell))
            term_one = K._full_board_terminal(next_one)
            term_two = K._full_board_terminal(next_two)
        addrs = np.empty(NUM_TUPLES, dtype=np.int64)
        K._fill_addrs(after, row_index, square_index, addrs)
        f = K._eval_addrs(lut, addrs)
        acc_one = np.float64(0.0); acc_two = np.float64(0.0)
        for t in range(NUM_TUPLES):
            base = t * LUT_W + addrs[t]
            w0 = lut[base]
            for p in range(4):
                if ((after >> np.uint64(4 * tuple_cells[t, p])) & np.uint64(15)) == 0:
                    power = tuple_powers[t, p]
                    acc_one += lut[base + power] - w0
                    acc_two += lut[base + 2 * power] - w0
        numerator = np.float64(empties) * f + 0.9 * acc_one + 0.1 * acc_two
        if skip_terminal_in_eval:
            if term_one: numerator -= 0.9 * (f + acc_one)
            if term_two: numerator -= 0.1 * (f + acc_two)
        expected = numerator / np.float64(empties) if empties > 0 else f
        value = np.float64(rw) + expected
        q_val[a] = value; q_after[a] = after; q_after_rw[a] = rw
        if value > best_v:
            best_v = value; best_a = a
    return best_a

@njit(cache=False)
def train_variant(lut, alpha, rng, n_games, scores, max_tiles, moves_out,
                  row_left, row_right, empty_count, row_index, square_index,
                  row_adjacent_equal, tuple_cells, tuple_powers,
                  skip_terminal_in_eval, zero_terminal_target):
    state = rng[0]
    q_val = np.empty(4, dtype=np.float64); q_ok = np.empty(4, dtype=np.bool_)
    q_after = np.empty(4, dtype=np.uint64); q_after_rw = np.empty(4, dtype=np.int64)
    addrs = np.empty(NUM_TUPLES, dtype=np.int64); next_addrs = np.empty(NUM_TUPLES, dtype=np.int64)
    for g in range(n_games):
        b = np.uint64(0)
        b, state = K.add_random_tile_nb(b, state, empty_count)
        b, state = K.add_random_tile_nb(b, state, empty_count)
        score = np.int64(0); moves = np.int64(0)
        K._fill_addrs(b, row_index, square_index, addrs)
        state_val = K._eval_addrs(lut, addrs)
        best_a = candidates_variant(lut, b, row_left, row_right, empty_count, row_index, square_index,
                                    row_adjacent_equal, tuple_cells, tuple_powers,
                                    skip_terminal_in_eval, zero_terminal_target,
                                    q_val, q_ok, q_after, q_after_rw)
        while best_a >= 0:
            rw = q_after_rw[best_a]; after = q_after[best_a]
            score += rw; moves += 1
            b_next, state = K.add_random_tile_nb(after, state, empty_count)
            if K.is_terminal_nb(b_next, empty_count, row_adjacent_equal):
                if zero_terminal_target:
                    target = np.float64(rw)
                else:
                    K._fill_addrs(b_next, row_index, square_index, next_addrs)
                    target = np.float64(rw) + K._eval_addrs(lut, next_addrs)
                delta = alpha * (target - state_val)
                for t in range(NUM_TUPLES):
                    lut[t * LUT_W + addrs[t]] += delta
                b = b_next
                break
            K._fill_addrs(b_next, row_index, square_index, next_addrs)
            v_next_pre = K._eval_addrs(lut, next_addrs)
            target = np.float64(rw) + v_next_pre
            delta = alpha * (target - state_val)
            for t in range(NUM_TUPLES):
                lut[t * LUT_W + addrs[t]] += delta
            matches = np.int64(0)
            for t in range(NUM_TUPLES):
                if next_addrs[t] == addrs[t]: matches += 1
            state_val = v_next_pre + delta * np.float64(matches)
            for t in range(NUM_TUPLES): addrs[t] = next_addrs[t]
            b = b_next
            best_a = candidates_variant(lut, b, row_left, row_right, empty_count, row_index, square_index,
                                        row_adjacent_equal, tuple_cells, tuple_powers,
                                        skip_terminal_in_eval, zero_terminal_target,
                                        q_val, q_ok, q_after, q_after_rw)
        scores[g] = score; max_tiles[g] = K.max_exponent(b); moves_out[g] = moves
    rng[0] = state

@njit(cache=False)
def eval_variant(lut, rng, n_games, scores, max_tiles, moves_out,
                 row_left, row_right, empty_count, row_index, square_index,
                 row_adjacent_equal, tuple_cells, tuple_powers,
                 skip_terminal_in_eval, zero_terminal_target):
    state = rng[0]
    q_val = np.empty(4, dtype=np.float64); q_ok = np.empty(4, dtype=np.bool_)
    q_after = np.empty(4, dtype=np.uint64); q_after_rw = np.empty(4, dtype=np.int64)
    for g in range(n_games):
        b = np.uint64(0)
        b, state = K.add_random_tile_nb(b, state, empty_count)
        b, state = K.add_random_tile_nb(b, state, empty_count)
        score = np.int64(0); moves = np.int64(0)
        best_a = candidates_variant(lut, b, row_left, row_right, empty_count, row_index, square_index,
                                    row_adjacent_equal, tuple_cells, tuple_powers,
                                    skip_terminal_in_eval, zero_terminal_target,
                                    q_val, q_ok, q_after, q_after_rw)
        while best_a >= 0:
            rw = q_after_rw[best_a]; after = q_after[best_a]
            score += rw; moves += 1
            b, state = K.add_random_tile_nb(after, state, empty_count)
            if K.is_terminal_nb(b, empty_count, row_adjacent_equal): break
            best_a = candidates_variant(lut, b, row_left, row_right, empty_count, row_index, square_index,
                                        row_adjacent_equal, tuple_cells, tuple_powers,
                                        skip_terminal_in_eval, zero_terminal_target,
                                        q_val, q_ok, q_after, q_after_rw)
        scores[g] = score; max_tiles[g] = K.max_exponent(b); moves_out[g] = moves
    rng[0] = state

def main():
    t = get_tables()
    kw = dict(row_left=t["row_left"], row_right=t["row_right"], empty_count=t["empty_count"],
              row_index=t["row_index"], square_index=t["square_index"],
              row_adjacent_equal=t["row_adjacent_equal"], tuple_cells=t["tuple_cells"],
              tuple_powers=t["tuple_powers"])
    variants = [("skip_eval+zero_target (current)", True, True),
                ("literal_eval+zero_target", False, True),
                ("literal_eval+literal_target", False, False)]
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=100000, help="training games per variant (default: 100000)")
    parser.add_argument("--seed", type=int, default=20240614, help="training RNG seed (default: 20240614)")
    parser.add_argument("--eval-games", type=int, default=200, help="evaluation games per variant (default: 200)")
    args = parser.parse_args()
    n = int(args.games)
    seed = int(args.seed)
    for name, skip_eval, zero_target in variants:
        lut = zero_lut(); rng = np.array([seed], dtype=np.uint64)
        sc = np.empty(n, dtype=np.int64); mt = np.empty(n, dtype=np.int64); mv = np.empty(n, dtype=np.int64)
        t0 = time.time()
        train_variant(lut, 0.0025, rng, min(n, 1000), sc[:min(n,1000)], mt[:min(n,1000)], mv[:min(n,1000)], **kw, skip_terminal_in_eval=skip_eval, zero_terminal_target=zero_target)
        warm = time.time() - t0
        t0 = time.time()
        train_variant(lut, 0.0025, rng, n, sc[:n], mt[:n], mv[:n], **kw, skip_terminal_in_eval=skip_eval, zero_terminal_target=zero_target)
        dt = time.time() - t0
        eval_n = int(args.eval_games)
        erng = np.array([seed + 1000003], dtype=np.uint64)
        esc = np.empty(eval_n, dtype=np.int64); emt = np.empty(eval_n, dtype=np.int64); emv = np.empty(eval_n, dtype=np.int64)
        eval_variant(lut, erng, eval_n, esc, emt, emv, **kw, skip_terminal_in_eval=skip_eval, zero_terminal_target=zero_target)
        print(f"[{name}] warm {warm:.1f}s train {n} in {dt:.1f}s | train last500 score {sc[max(0,n-500):n].mean():.0f} win {(mt[max(0,n-500):n]>=11).mean():.2f} | EVAL win {(emt>=11).mean():.3f} score {esc.mean():.0f} moves {emv.mean():.0f}", flush=True)

if __name__ == "__main__":
    main()