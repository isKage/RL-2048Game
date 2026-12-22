"""Pure-Python reference for the stochastic_reward update rules (test-only).

The production kernels in ``src.stochastic_reward.kernels`` are Numba
accelerated.  This module is an independent, deliberately literal
implementation used by the tests to check their numerics:

* 2048 moves are recomputed from the pure-Python row helper
  ``src.common.game_rules._move_row_left`` (not from the lookup tables);
* n-tuple addresses are derived directly from ``cfg.tuple_cells`` and the
  positional weights (15**3, 15**2, 15**1, 15**0), not from the kernel
  ``row_index`` / ``square_index`` lookup tables;
* Phi is computed from a literal enumeration of the 24 board edges (not from
  the edge lookup table), with the hard terminal convention Phi(terminal) = 0;
* the single-step functions implement the literal equations of
  docs/stochastic_reward/doc.tex (one update on copied weights);
* the full-game loops mirror the Numba kernels step by step (including the
  ``delta * matches`` candidate-cache adjustment of the afterstate path).

The only thing shared with the kernel is the SplitMix64 tile spawner
(``add_random_tile_nb``): both sides must consume exactly the same random
stream for a bitwise weight comparison to be meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.common.game_rules import _move_row_left, add_random_tile_nb
from src.stochastic_reward.config import StochasticRewardConfig

#: Action order used everywhere in the branch: UP, RIGHT, DOWN, LEFT.
ACTIONS: tuple[int, ...] = (0, 1, 2, 3)
_MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Board helpers and a pure-Python 2048 move
# ---------------------------------------------------------------------------
def board_to_grid(board: int) -> list[list[int]]:
    """Unpack a 16-nibble board into a 4x4 grid of exponents."""
    value = int(board)
    return [
        [(value >> (4 * (4 * row + col))) & 0xF for col in range(4)]
        for row in range(4)
    ]


def grid_to_board(grid: list[list[int]] | tuple[tuple[int, ...], ...]) -> int:
    """Pack a 4x4 grid of exponents into the kernel uint64 board layout."""
    board = 0
    for row in range(4):
        for col in range(4):
            board |= (int(grid[row][col]) & 0xF) << (4 * (4 * row + col))
    return board


def apply_move_py(board: int, action: int) -> tuple[int, int]:
    """Apply one 2048 move with pure Python; returns ``(new_board, reward)``."""
    grid = board_to_grid(board)
    if action in (1, 3):  # horizontal: LEFT, or RIGHT via a mirrored row
        rows = [list(row[::-1]) if action == 1 else list(row) for row in grid]
        reward = 0
        out_rows: list[list[int]] = []
        for row in rows:
            new_row, row_reward = _move_row_left(row)
            out_rows.append(new_row)
            reward += int(row_reward)
        if action == 1:
            out_rows = [list(reversed(row)) for row in out_rows]
        return grid_to_board(out_rows), reward
    if action in (0, 2):  # vertical: UP, or DOWN via a reversed column
        cols = [[grid[r][c] for r in range(4)] for c in range(4)]
        if action == 2:
            cols = [list(reversed(col)) for col in cols]
        reward = 0
        out_cols: list[list[int]] = []
        for col in cols:
            new_col, col_reward = _move_row_left(list(col))
            out_cols.append(new_col)
            reward += int(col_reward)
        if action == 2:
            out_cols = [list(reversed(col)) for col in out_cols]
        out_grid = [[out_cols[c][r] for c in range(4)] for r in range(4)]
        return grid_to_board(out_grid), reward
    raise ValueError(f"unknown action {action!r}")


def is_terminal_py(board: int) -> bool:
    """True iff no cell is empty and no equal neighbours remain."""
    grid = board_to_grid(board)
    for row in range(4):
        for col in range(4):
            value = grid[row][col]
            if value == 0:
                return False
            if col + 1 < 4 and grid[row][col + 1] == value:
                return False
            if row + 1 < 4 and grid[row + 1][col] == value:
                return False
    return True


def max_exponent_py(board: int) -> int:
    """Largest tile exponent on the board."""
    return max(value for row in board_to_grid(board) for value in row)


# ---------------------------------------------------------------------------
# n-tuple addressing / evaluation, derived from the config (not the LUTs)
# ---------------------------------------------------------------------------
def tuple_addresses(board: int, cfg: StochasticRewardConfig) -> list[int]:
    """Base-15 address of each of the 17 tuples of a board."""
    exponents = [(int(board) >> (4 * index)) & 0xF for index in range(16)]
    weights = cfg.position_weights
    return [
        sum(
            min(exponents[cell], cfg.max_exponent) * weights[position]
            for position, cell in enumerate(cells)
        )
        for cells in cfg.tuple_cells
    ]


def eval_addresses(weights: np.ndarray, addresses: list[int], cfg: StochasticRewardConfig) -> float:
    """Evaluate one flat weight vector at pre-computed tuple addresses."""
    flat = np.asarray(weights, dtype=np.float64).ravel()
    value = 0.0
    for tuple_index, address in enumerate(addresses):
        value += float(flat[tuple_index * cfg.tuple_weights + address])
    return value


def eval_table(weights: np.ndarray, board: int, cfg: StochasticRewardConfig) -> float:
    """Evaluate one flat weight vector on a board, summing tuples 0..16 in order."""
    return eval_addresses(weights, tuple_addresses(board, cfg), cfg)


# ---------------------------------------------------------------------------
# Potential Phi (literal 24-edge enumeration + terminal convention)
# ---------------------------------------------------------------------------
def _edge_term(e_i: int, e_j: int, cfg: StochasticRewardConfig) -> float:
    if e_i <= 0 or e_j <= 0:
        return 0.0
    d = abs(int(e_i) - int(e_j))
    value = 0.0
    if d == 0:
        value += cfg.w_eq
    elif d == 1:
        value += cfg.w_near
    value -= cfg.w_diff * d
    return value


def phi_board_py(board: int, cfg: StochasticRewardConfig) -> float:
    """Literal edge enumeration of Phi_board (no terminal adjustment)."""
    grid = board_to_grid(board)
    total = 0.0
    for row in range(4):
        for col in range(4):
            if col + 1 < 4:
                total += _edge_term(grid[row][col], grid[row][col + 1], cfg)
            if row + 1 < 4:
                total += _edge_term(grid[row][col], grid[row + 1][col], cfg)
    return total


def phi_py(board: int, cfg: StochasticRewardConfig) -> float:
    """Potential with the hard terminal convention: Phi(terminal) = 0."""
    if is_terminal_py(board):
        return 0.0
    return phi_board_py(board, cfg)


# ---------------------------------------------------------------------------
# Candidate scans (strict > in action order 0..3 -> lowest index wins ties)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    """One legal action of a board."""

    action: int
    after_board: int
    reward: int
    phi_after: float
    r_det: float
    q_value: float


def standard_candidates(u_weights: np.ndarray, board: int, cfg: StochasticRewardConfig) -> list[Candidate]:
    """Candidates with the standard rule ``q = r_merge + U(afterstate)``."""
    candidates: list[Candidate] = []
    for action in ACTIONS:
        after_board, reward = apply_move_py(board, action)
        if after_board == board:
            continue
        q_value = float(reward) + eval_table(u_weights, after_board, cfg)
        candidates.append(Candidate(action, after_board, int(reward), 0.0, float(reward), q_value))
    return candidates


def pbrs_candidates(u_weights: np.ndarray, board: int, cfg: StochasticRewardConfig) -> list[Candidate]:
    """Candidates with ``r_det = r_merge + beta*(Phi(s') - Phi(s))`` and q = r_det + U(s')."""
    phi_s = phi_py(board, cfg)
    candidates: list[Candidate] = []
    for action in ACTIONS:
        after_board, reward = apply_move_py(board, action)
        if after_board == board:
            continue
        phi_after = phi_py(after_board, cfg)
        r_det = float(reward) + cfg.beta * (phi_after - phi_s)
        q_value = r_det + eval_table(u_weights, after_board, cfg)
        candidates.append(Candidate(action, after_board, int(reward), phi_after, r_det, q_value))
    return candidates


def greedy_choice(candidates: list[Candidate]) -> Candidate | None:
    """Strict ``>`` scan in action order: the lowest action index wins ties."""
    best: Candidate | None = None
    for candidate in candidates:
        if best is None or candidate.q_value > best.q_value:
            best = candidate
    return best


def pbrs_eval_values(
    u_weights: np.ndarray, board: int, cfg: StochasticRewardConfig
) -> dict[int, float]:
    """Evaluation-period Q values: ``r_merge + beta*Phi(s') + U(s')``.

    Note: no ``-beta*Phi(s)`` term (it is the same constant for all actions).
    """
    values: dict[int, float] = {}
    for action in ACTIONS:
        after_board, reward = apply_move_py(board, action)
        if after_board == board:
            continue
        values[action] = (
            float(reward)
            + cfg.beta * phi_py(after_board, cfg)
            + eval_table(u_weights, after_board, cfg)
        )
    return values


# ---------------------------------------------------------------------------
# Literal single-step references (one update; the caller supplies s'')
# ---------------------------------------------------------------------------
def standard_td_afterstate_step(
    u_weights: np.ndarray,
    board: int,
    next_board: int,
    *,
    cfg: StochasticRewardConfig,
    alpha: float | None = None,
) -> dict[str, Any]:
    """One literal TD-Afterstate step: U(s') += alpha * (y - U(s')), y=0 at terminal."""
    alpha = float(cfg.alpha if alpha is None else alpha)
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    candidates = standard_candidates(u, board, cfg)
    chosen = greedy_choice(candidates)
    if chosen is None:
        raise ValueError(f"board {board:#x} has no legal action")
    u_chosen = chosen.q_value - float(chosen.reward)
    terminal = is_terminal_py(next_board)
    if terminal:
        v_next = None
        y = 0.0
    else:
        nxt = standard_candidates(u, next_board, cfg)
        best_next = greedy_choice(nxt)
        if best_next is None:
            raise ValueError(f"board {next_board:#x} is terminal but terminal=False")
        v_next = best_next.q_value
        y = v_next
    delta = alpha * (y - u_chosen)
    for tuple_index, address in enumerate(tuple_addresses(chosen.after_board, cfg)):
        u[tuple_index * cfg.tuple_weights + address] += delta
    return {
        "action": chosen.action,
        "after_board": chosen.after_board,
        "reward": chosen.reward,
        "candidates": candidates,
        "q_values": {c.action: c.q_value for c in candidates},
        "q_max": chosen.q_value,
        "u_chosen": u_chosen,
        "terminal": terminal,
        "v_next": v_next,
        "y": y,
        "delta": delta,
        "u_weights": u,
    }


def standard_coupled_dual_step(
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    board: int,
    next_board: int,
    *,
    cfg: StochasticRewardConfig,
    alpha_v: float | None = None,
    alpha_u: float | None = None,
) -> dict[str, Any]:
    """One literal Coupled Dual-TD step (q=r+U; V update A; y_U=V(s''), 0 at terminal)."""
    alpha_v = float(cfg.effective_alpha_v if alpha_v is None else alpha_v)
    alpha_u = float(cfg.effective_alpha_u if alpha_u is None else alpha_u)
    v = np.array(v_weights, dtype=np.float64, copy=True).ravel()
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    candidates = standard_candidates(u, board, cfg)
    chosen = greedy_choice(candidates)
    if chosen is None:
        raise ValueError(f"board {board:#x} has no legal action")
    q_max = chosen.q_value
    u_chosen = q_max - float(chosen.reward)
    addrs_s = tuple_addresses(board, cfg)
    v_s_before = eval_addresses(v, addrs_s, cfg)
    delta_v = alpha_v * (q_max - v_s_before)
    for tuple_index, address in enumerate(addrs_s):
        v[tuple_index * cfg.tuple_weights + address] += delta_v
    v_s_after = v_s_before + delta_v
    terminal = is_terminal_py(next_board)
    if terminal:
        v_next = 0.0
    else:
        v_next = eval_table(v, next_board, cfg)
    y_u = v_next
    delta_u = alpha_u * (y_u - u_chosen)
    for tuple_index, address in enumerate(tuple_addresses(chosen.after_board, cfg)):
        u[tuple_index * cfg.tuple_weights + address] += delta_u
    return {
        "action": chosen.action,
        "after_board": chosen.after_board,
        "reward": chosen.reward,
        "candidates": candidates,
        "q_values": {c.action: c.q_value for c in candidates},
        "q_max": q_max,
        "u_chosen": u_chosen,
        "v_s_before": v_s_before,
        "delta_v": delta_v,
        "v_s_after": v_s_after,
        "terminal": terminal,
        "v_next": v_next,
        "y_u": y_u,
        "delta_u": delta_u,
        "v_weights": v,
        "u_weights": u,
    }


def pbrs_td_afterstate_step(
    u_weights: np.ndarray,
    board: int,
    next_board: int,
    *,
    cfg: StochasticRewardConfig,
    alpha: float | None = None,
) -> dict[str, Any]:
    """One literal PDS-PBRS + Post-Decision TD step (method 1)."""
    alpha = float(cfg.alpha if alpha is None else alpha)
    beta = float(cfg.beta)
    gamma = float(cfg.gamma)
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    phi_s = phi_py(board, cfg)
    candidates = pbrs_candidates(u, board, cfg)
    chosen = greedy_choice(candidates)
    if chosen is None:
        raise ValueError(f"board {board:#x} has no legal action")
    r_det = chosen.r_det
    u_chosen = chosen.q_value - r_det
    phi_after = chosen.phi_after
    terminal = is_terminal_py(next_board)
    if terminal:
        phi_next = 0.0
        v_next = None
        r_sto = -beta * phi_after  # beta * (gamma*0 - Phi(s'))
        y = r_sto
    else:
        phi_next = phi_py(next_board, cfg)
        nxt = pbrs_candidates(u, next_board, cfg)
        best_next = greedy_choice(nxt)
        if best_next is None:
            raise ValueError(f"board {next_board:#x} is terminal but terminal=False")
        v_next = best_next.q_value
        r_sto = beta * (gamma * phi_next - phi_after)
        y = r_sto + gamma * v_next
    delta = alpha * (y - u_chosen)
    for tuple_index, address in enumerate(tuple_addresses(chosen.after_board, cfg)):
        u[tuple_index * cfg.tuple_weights + address] += delta
    return {
        "action": chosen.action,
        "after_board": chosen.after_board,
        "reward": chosen.reward,
        "candidates": candidates,
        "q_values": {c.action: c.q_value for c in candidates},
        "q_max": chosen.q_value,
        "r_det": r_det,
        "u_chosen": u_chosen,
        "phi_s": phi_s,
        "phi_after": phi_after,
        "phi_next": phi_next,
        "terminal": terminal,
        "v_next": v_next,
        "r_sto": r_sto,
        "y": y,
        "delta": delta,
        "u_weights": u,
    }


def pbrs_coupled_dual_step(
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    board: int,
    next_board: int,
    *,
    cfg: StochasticRewardConfig,
    alpha_v: float | None = None,
    alpha_u: float | None = None,
) -> dict[str, Any]:
    """One literal PDS-PBRS + Coupled Dual-TD step (method 2)."""
    alpha_v = float(cfg.effective_alpha_v if alpha_v is None else alpha_v)
    alpha_u = float(cfg.effective_alpha_u if alpha_u is None else alpha_u)
    beta = float(cfg.beta)
    gamma = float(cfg.gamma)
    v = np.array(v_weights, dtype=np.float64, copy=True).ravel()
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    phi_s = phi_py(board, cfg)
    candidates = pbrs_candidates(u, board, cfg)
    chosen = greedy_choice(candidates)
    if chosen is None:
        raise ValueError(f"board {board:#x} has no legal action")
    r_det = chosen.r_det
    q_max = chosen.q_value
    u_chosen = q_max - r_det
    phi_after = chosen.phi_after
    addrs_s = tuple_addresses(board, cfg)
    v_s_before = eval_addresses(v, addrs_s, cfg)
    delta_v = alpha_v * (q_max - v_s_before)
    for tuple_index, address in enumerate(addrs_s):
        v[tuple_index * cfg.tuple_weights + address] += delta_v
    v_s_after = v_s_before + delta_v
    terminal = is_terminal_py(next_board)
    if terminal:
        phi_next = 0.0
        v_next = 0.0
        r_sto = -beta * phi_after
        y_u = r_sto
    else:
        phi_next = phi_py(next_board, cfg)
        v_next = eval_table(v, next_board, cfg)  # V~ after update A
        r_sto = beta * (gamma * phi_next - phi_after)
        y_u = r_sto + gamma * v_next
    delta_u = alpha_u * (y_u - u_chosen)
    for tuple_index, address in enumerate(tuple_addresses(chosen.after_board, cfg)):
        u[tuple_index * cfg.tuple_weights + address] += delta_u
    return {
        "action": chosen.action,
        "after_board": chosen.after_board,
        "reward": chosen.reward,
        "candidates": candidates,
        "q_values": {c.action: c.q_value for c in candidates},
        "q_max": q_max,
        "r_det": r_det,
        "u_chosen": u_chosen,
        "phi_s": phi_s,
        "phi_after": phi_after,
        "phi_next": phi_next,
        "v_s_before": v_s_before,
        "delta_v": delta_v,
        "v_s_after": v_s_after,
        "terminal": terminal,
        "v_next": v_next,
        "r_sto": r_sto,
        "y_u": y_u,
        "delta_u": delta_u,
        "v_weights": v,
        "u_weights": u,
    }


def asym_coupled_dual_step(
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    board: int,
    next_board: int,
    *,
    cfg: StochasticRewardConfig,
    alpha_v: float | None = None,
    alpha_u: float | None = None,
    lambda_pos: float | None = None,
    lambda_neg: float | None = None,
) -> dict[str, Any]:
    """One literal asymmetric risk-sensitive Coupled Dual-TD step (method 3)."""
    alpha_v = float(cfg.effective_alpha_v if alpha_v is None else alpha_v)
    alpha_u = float(cfg.effective_alpha_u if alpha_u is None else alpha_u)
    gamma = float(cfg.gamma)
    lam_pos = float(cfg.lambda_pos if lambda_pos is None else lambda_pos)
    lam_neg = float(cfg.lambda_neg if lambda_neg is None else lambda_neg)
    v = np.array(v_weights, dtype=np.float64, copy=True).ravel()
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    candidates = standard_candidates(u, board, cfg)
    chosen = greedy_choice(candidates)
    if chosen is None:
        raise ValueError(f"board {board:#x} has no legal action")
    q_max = chosen.q_value
    u_chosen = q_max - float(chosen.reward)
    addrs_s = tuple_addresses(board, cfg)
    v_s_before = eval_addresses(v, addrs_s, cfg)
    delta_v = alpha_v * (q_max - v_s_before)
    for tuple_index, address in enumerate(addrs_s):
        v[tuple_index * cfg.tuple_weights + address] += delta_v
    v_s_after = v_s_before + delta_v
    terminal = is_terminal_py(next_board)
    if terminal:
        v_next = 0.0
    else:
        v_next = eval_table(v, next_board, cfg)  # V after update A
    delta_sto = gamma * v_next - u_chosen
    r_sto = lam_pos * max(0.0, delta_sto) - lam_neg * max(0.0, -delta_sto)
    y_u = r_sto + gamma * v_next
    delta_u = alpha_u * (y_u - u_chosen)
    for tuple_index, address in enumerate(tuple_addresses(chosen.after_board, cfg)):
        u[tuple_index * cfg.tuple_weights + address] += delta_u
    return {
        "action": chosen.action,
        "after_board": chosen.after_board,
        "reward": chosen.reward,
        "candidates": candidates,
        "q_values": {c.action: c.q_value for c in candidates},
        "q_max": q_max,
        "u_chosen": u_chosen,
        "v_s_before": v_s_before,
        "delta_v": delta_v,
        "v_s_after": v_s_after,
        "terminal": terminal,
        "v_next": v_next,
        "delta_sto": delta_sto,
        "r_sto": r_sto,
        "y_u": y_u,
        "delta_u": delta_u,
        "v_weights": v,
        "u_weights": u,
    }


# ---------------------------------------------------------------------------
# Full-game pure-Python rollouts (bitwise parity anchors for the kernels)
# ---------------------------------------------------------------------------
def _spawn(board: int, state: int, empty_count: np.ndarray) -> tuple[int, int]:
    """One SplitMix64 spawn via the shared ``add_random_tile_nb`` primitive."""
    new_board, new_state = add_random_tile_nb(np.uint64(board), np.uint64(state), empty_count)
    return int(new_board), int(new_state)


def _fill_pbrs_arrays(
    u: np.ndarray, beta: float, board: int, phi_b: float, cfg: StochasticRewardConfig
) -> tuple[int, dict[str, list[Any]]]:
    """Mirror ``_fill_pbrs_candidates`` (lists instead of preallocated arrays)."""
    cand: dict[str, list[Any]] = {
        "b": [0] * 4,
        "rw": [0] * 4,
        "phi": [0.0] * 4,
        "val": [-1e300] * 4,
        "ok": [False] * 4,
        "addrs": [None] * 4,
    }
    best_a = -1
    best_v = -1e300
    for a in range(4):
        nb, rw = apply_move_py(board, a)
        if nb == board:
            continue
        addrs = tuple_addresses(nb, cfg)
        phi_a = phi_py(nb, cfg)
        value = float(rw) + beta * (phi_a - phi_b) + eval_addresses(u, addrs, cfg)
        cand["b"][a] = nb
        cand["rw"][a] = int(rw)
        cand["phi"][a] = phi_a
        cand["val"][a] = value
        cand["ok"][a] = True
        cand["addrs"][a] = addrs
        if value > best_v:
            best_v = value
            best_a = a
    return best_a, cand


def _fill_standard_arrays(
    u: np.ndarray, board: int, cfg: StochasticRewardConfig
) -> tuple[int, dict[str, list[Any]]]:
    """Mirror ``_fill_after_candidates`` (lists instead of preallocated arrays)."""
    cand: dict[str, list[Any]] = {
        "b": [0] * 4,
        "rw": [0] * 4,
        "val": [-1e300] * 4,
        "ok": [False] * 4,
        "addrs": [None] * 4,
    }
    best_a = -1
    best_v = -1e300
    for a in range(4):
        nb, rw = apply_move_py(board, a)
        if nb == board:
            continue
        addrs = tuple_addresses(nb, cfg)
        value = float(rw) + eval_addresses(u, addrs, cfg)
        cand["b"][a] = nb
        cand["rw"][a] = int(rw)
        cand["val"][a] = value
        cand["ok"][a] = True
        cand["addrs"][a] = addrs
        if value > best_v:
            best_v = value
            best_a = a
    return best_a, cand


def train_pbrs_td_afterstate_games(
    u_weights: np.ndarray,
    rng_state: int,
    n_games: int,
    *,
    cfg: StochasticRewardConfig,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    empty_count: np.ndarray | None = None,
) -> dict[str, Any]:
    """Mirror ``train_pbrs_td_afterstate_batch`` for bitwise parity checks."""
    alpha = float(cfg.alpha if alpha is None else alpha)
    beta = float(cfg.beta if beta is None else beta)
    gamma = float(cfg.gamma if gamma is None else gamma)
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    if empty_count is None:
        from src.stochastic_reward import tables as sr_tables

        empty_count = sr_tables.get_tables(cfg)["empty_count"]
    state = int(rng_state) & _MASK64
    scores = np.zeros(n_games, dtype=np.int64)
    max_tiles = np.zeros(n_games, dtype=np.int64)
    moves_out = np.zeros(n_games, dtype=np.int64)
    terminal_updates = 0
    terminal_next_boards: list[int] = []
    terminal_after_boards: list[int] = []
    w = cfg.tuple_weights

    for game in range(n_games):
        board = 0
        board, state = _spawn(board, state, empty_count)
        board, state = _spawn(board, state, empty_count)
        score = 0
        moves = 0
        phi_s = phi_py(board, cfg)
        best_a, cand = _fill_pbrs_arrays(u, beta, board, phi_s, cfg)
        while best_a >= 0:
            rw = cand["rw"][best_a]
            after = cand["b"][best_a]
            phi_after = cand["phi"][best_a]
            r_det = float(rw) + beta * (phi_after - phi_s)
            u_chosen = cand["val"][best_a] - r_det
            score += rw
            moves += 1
            b_next, state = _spawn(after, state, empty_count)
            if is_terminal_py(b_next):
                y = -beta * phi_after
                delta = alpha * (y - u_chosen)
                for t, addr in enumerate(cand["addrs"][best_a]):
                    u[t * w + addr] += delta
                terminal_updates += 1
                terminal_next_boards.append(b_next)
                terminal_after_boards.append(after)
                board = b_next
                break
            phi_next = phi_py(b_next, cfg)
            nxt_best, nxt = _fill_pbrs_arrays(u, beta, b_next, phi_next, cfg)
            v_next = nxt["val"][nxt_best]
            r_sto = beta * (gamma * phi_next - phi_after)
            y = r_sto + gamma * v_next
            delta = alpha * (y - u_chosen)
            for t, addr in enumerate(cand["addrs"][best_a]):
                u[t * w + addr] += delta
            for a in range(4):
                if nxt["ok"][a]:
                    matches = 0
                    for t in range(17):
                        if nxt["addrs"][a][t] == cand["addrs"][best_a][t]:
                            matches += 1
                    nxt["val"][a] += delta * float(matches)
            cand = nxt
            board = b_next
            phi_s = phi_next
            best_a = -1
            best_v = -1e300
            for a in range(4):
                if cand["ok"][a] and cand["val"][a] > best_v:
                    best_v = cand["val"][a]
                    best_a = a
        scores[game] = score
        max_tiles[game] = max_exponent_py(board)
        moves_out[game] = moves

    return {
        "u_weights": u,
        "rng_state": state,
        "scores": scores,
        "max_tiles": max_tiles,
        "moves": moves_out,
        "terminal_updates": terminal_updates,
        "terminal_next_boards": terminal_next_boards,
        "terminal_after_boards": terminal_after_boards,
    }


def train_pbrs_coupled_dual_games(
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    rng_state: int,
    n_games: int,
    *,
    cfg: StochasticRewardConfig,
    alpha_v: float | None = None,
    alpha_u: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    empty_count: np.ndarray | None = None,
) -> dict[str, Any]:
    """Mirror ``train_pbrs_coupled_dual_batch`` for bitwise parity checks."""
    alpha_v = float(cfg.effective_alpha_v if alpha_v is None else alpha_v)
    alpha_u = float(cfg.effective_alpha_u if alpha_u is None else alpha_u)
    beta = float(cfg.beta if beta is None else beta)
    gamma = float(cfg.gamma if gamma is None else gamma)
    v = np.array(v_weights, dtype=np.float64, copy=True).ravel()
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    if empty_count is None:
        from src.stochastic_reward import tables as sr_tables

        empty_count = sr_tables.get_tables(cfg)["empty_count"]
    state = int(rng_state) & _MASK64
    scores = np.zeros(n_games, dtype=np.int64)
    max_tiles = np.zeros(n_games, dtype=np.int64)
    moves_out = np.zeros(n_games, dtype=np.int64)
    terminal_updates = 0
    terminal_next_boards: list[int] = []
    terminal_after_boards: list[int] = []
    w = cfg.tuple_weights

    for game in range(n_games):
        board = 0
        board, state = _spawn(board, state, empty_count)
        board, state = _spawn(board, state, empty_count)
        score = 0
        moves = 0
        addrs_s = tuple_addresses(board, cfg)
        v_s = eval_addresses(v, addrs_s, cfg)
        phi_s = phi_py(board, cfg)
        best_a, cand = _fill_pbrs_arrays(u, beta, board, phi_s, cfg)
        while best_a >= 0:
            rw = cand["rw"][best_a]
            after = cand["b"][best_a]
            phi_after = cand["phi"][best_a]
            r_det = float(rw) + beta * (phi_after - phi_s)
            q_max = cand["val"][best_a]
            u_chosen = q_max - r_det
            score += rw
            moves += 1
            delta_v = alpha_v * (q_max - v_s)
            for t, addr in enumerate(addrs_s):
                v[t * w + addr] += delta_v
            v_s = v_s + delta_v
            b_next, state = _spawn(after, state, empty_count)
            if is_terminal_py(b_next):
                y_u = -beta * phi_after
                delta_u = alpha_u * (y_u - u_chosen)
                for t, addr in enumerate(cand["addrs"][best_a]):
                    u[t * w + addr] += delta_u
                terminal_updates += 1
                terminal_next_boards.append(b_next)
                terminal_after_boards.append(after)
                board = b_next
                break
            phi_next = phi_py(b_next, cfg)
            addrs_s = tuple_addresses(b_next, cfg)
            v_next = eval_addresses(v, addrs_s, cfg)  # V~ after update A
            y_u = beta * (gamma * phi_next - phi_after) + gamma * v_next
            delta_u = alpha_u * (y_u - u_chosen)
            for t, addr in enumerate(cand["addrs"][best_a]):
                u[t * w + addr] += delta_u
            board = b_next
            phi_s = phi_next
            v_s = v_next
            best_a, cand = _fill_pbrs_arrays(u, beta, board, phi_s, cfg)
        scores[game] = score
        max_tiles[game] = max_exponent_py(board)
        moves_out[game] = moves

    return {
        "v_weights": v,
        "u_weights": u,
        "rng_state": state,
        "scores": scores,
        "max_tiles": max_tiles,
        "moves": moves_out,
        "terminal_updates": terminal_updates,
        "terminal_next_boards": terminal_next_boards,
        "terminal_after_boards": terminal_after_boards,
    }


def train_asym_coupled_dual_games(
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    rng_state: int,
    n_games: int,
    *,
    cfg: StochasticRewardConfig,
    alpha_v: float | None = None,
    alpha_u: float | None = None,
    gamma: float | None = None,
    lambda_pos: float | None = None,
    lambda_neg: float | None = None,
    empty_count: np.ndarray | None = None,
) -> dict[str, Any]:
    """Mirror ``train_asym_coupled_dual_batch`` for bitwise parity checks."""
    alpha_v = float(cfg.effective_alpha_v if alpha_v is None else alpha_v)
    alpha_u = float(cfg.effective_alpha_u if alpha_u is None else alpha_u)
    gamma = float(cfg.gamma if gamma is None else gamma)
    lam_pos = float(cfg.lambda_pos if lambda_pos is None else lambda_pos)
    lam_neg = float(cfg.lambda_neg if lambda_neg is None else lambda_neg)
    v = np.array(v_weights, dtype=np.float64, copy=True).ravel()
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    if empty_count is None:
        from src.stochastic_reward import tables as sr_tables

        empty_count = sr_tables.get_tables(cfg)["empty_count"]
    state = int(rng_state) & _MASK64
    scores = np.zeros(n_games, dtype=np.int64)
    max_tiles = np.zeros(n_games, dtype=np.int64)
    moves_out = np.zeros(n_games, dtype=np.int64)
    terminal_updates = 0
    terminal_next_boards: list[int] = []
    terminal_after_boards: list[int] = []
    w = cfg.tuple_weights

    for game in range(n_games):
        board = 0
        board, state = _spawn(board, state, empty_count)
        board, state = _spawn(board, state, empty_count)
        score = 0
        moves = 0
        addrs_s = tuple_addresses(board, cfg)
        v_s = eval_addresses(v, addrs_s, cfg)
        best_a, cand = _fill_standard_arrays(u, board, cfg)
        while best_a >= 0:
            rw = cand["rw"][best_a]
            after = cand["b"][best_a]
            q_max = cand["val"][best_a]
            u_chosen = q_max - float(rw)
            score += rw
            moves += 1
            delta_v = alpha_v * (q_max - v_s)
            for t, addr in enumerate(addrs_s):
                v[t * w + addr] += delta_v
            v_s = v_s + delta_v
            b_next, state = _spawn(after, state, empty_count)
            terminal = is_terminal_py(b_next)
            if terminal:
                v_next = 0.0
            else:
                addrs_s = tuple_addresses(b_next, cfg)
                v_next = eval_addresses(v, addrs_s, cfg)
            delta_sto = gamma * v_next - u_chosen
            r_sto = lam_pos * max(0.0, delta_sto) - lam_neg * max(0.0, -delta_sto)
            y_u = r_sto + gamma * v_next
            delta_u = alpha_u * (y_u - u_chosen)
            for t, addr in enumerate(cand["addrs"][best_a]):
                u[t * w + addr] += delta_u
            board = b_next
            if terminal:
                terminal_updates += 1
                terminal_next_boards.append(b_next)
                terminal_after_boards.append(after)
                break
            v_s = v_next
            best_a, cand = _fill_standard_arrays(u, board, cfg)
        scores[game] = score
        max_tiles[game] = max_exponent_py(board)
        moves_out[game] = moves

    return {
        "v_weights": v,
        "u_weights": u,
        "rng_state": state,
        "scores": scores,
        "max_tiles": max_tiles,
        "moves": moves_out,
        "terminal_updates": terminal_updates,
        "terminal_next_boards": terminal_next_boards,
        "terminal_after_boards": terminal_after_boards,
    }


def eval_pbrs_games(
    u_weights: np.ndarray,
    rng_state: int,
    n_games: int,
    *,
    cfg: StochasticRewardConfig,
    beta: float | None = None,
    empty_count: np.ndarray | None = None,
) -> dict[str, Any]:
    """Mirror ``eval_stochastic_batch``: Evaluate = r + beta*Phi(s') + U(s')."""
    beta = float(cfg.eval_beta if beta is None else beta)
    u = np.asarray(u_weights, dtype=np.float64).ravel()
    if empty_count is None:
        from src.stochastic_reward import tables as sr_tables

        empty_count = sr_tables.get_tables(cfg)["empty_count"]
    state = int(rng_state) & _MASK64
    scores = np.zeros(n_games, dtype=np.int64)
    max_tiles = np.zeros(n_games, dtype=np.int64)
    moves_out = np.zeros(n_games, dtype=np.int64)

    for game in range(n_games):
        board = 0
        board, state = _spawn(board, state, empty_count)
        board, state = _spawn(board, state, empty_count)
        score = 0
        moves = 0
        while True:
            best_a = -1
            best_v = -1e300
            best_b = 0
            best_rw = 0
            for a in range(4):
                nb, rw = apply_move_py(board, a)
                if nb != board:
                    value = float(rw) + beta * phi_py(nb, cfg) + eval_table(u, nb, cfg)
                    if value > best_v:
                        best_v = value
                        best_a = a
                        best_b = nb
                        best_rw = int(rw)
            if best_a < 0:
                break
            score += best_rw
            moves += 1
            board, state = _spawn(best_b, state, empty_count)
            if is_terminal_py(board):
                break
        scores[game] = score
        max_tiles[game] = max_exponent_py(board)
        moves_out[game] = moves
    return {
        "scores": scores,
        "max_tiles": max_tiles,
        "moves": moves_out,
        "rng_state": state,
    }


__all__ = [
    "ACTIONS",
    "Candidate",
    "apply_move_py",
    "asym_coupled_dual_step",
    "board_to_grid",
    "eval_addresses",
    "eval_pbrs_games",
    "eval_table",
    "greedy_choice",
    "grid_to_board",
    "is_terminal_py",
    "max_exponent_py",
    "pbrs_candidates",
    "pbrs_coupled_dual_step",
    "pbrs_eval_values",
    "pbrs_td_afterstate_step",
    "phi_board_py",
    "phi_py",
    "standard_candidates",
    "standard_coupled_dual_step",
    "standard_td_afterstate_step",
    "train_asym_coupled_dual_games",
    "train_pbrs_coupled_dual_games",
    "train_pbrs_td_afterstate_games",
    "tuple_addresses",
]
