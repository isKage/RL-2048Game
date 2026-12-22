"""Pure-Python reference for the Coupled Dual-TD update rules (test-only).

The production kernels in ``src.post_decision.kernels`` are Numba-accelerated.
This module is an independent, deliberately literal implementation used by the
tests to check their numerics:

* 2048 moves are recomputed from the pure-Python row helper
  ``src.common.game_rules._move_row_left`` -- not from the lookup tables that
  the kernels index;
* n-tuple addresses are derived directly from ``cfg.tuple_cells`` and the
  positional weights (15**3, 15**2, 15**1, 15**0), not from the kernel
  ``row_index`` / ``square_index`` lookup tables;
* the full-game loop mirrors ``train_coupled_dual_batch`` step by step.

The only thing shared with the kernel is the SplitMix64 tile spawner
(``add_random_tile_nb``): both sides must consume exactly the same random
stream for a bitwise weight comparison to be meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.post_decision import config as pd_config
from src.post_decision import tables as pd_tables
from src.common.game_rules import _move_row_left, add_random_tile_nb

#: Action order used everywhere in the branch: UP, RIGHT, DOWN, LEFT.
ACTIONS: tuple[int, ...] = (0, 1, 2, 3)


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
    """Apply one 2048 move with pure Python; returns ``(new_board, reward)``.

    Same contract as ``src.common.game_rules.apply_move_nb``: an illegal move
    returns the board unchanged with reward 0; actions are 0=UP, 1=RIGHT,
    2=DOWN, 3=LEFT.
    """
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
    """Largest tile exponent on the board (``max_exponent`` of the kernel)."""
    return max(value for row in board_to_grid(board) for value in row)


# ---------------------------------------------------------------------------
# n-tuple addressing / evaluation, derived from the config (not the LUTs)
# ---------------------------------------------------------------------------
def tuple_addresses(board: int, cfg: pd_config.PostDecisionConfig) -> list[int]:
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


def eval_addresses(weights: np.ndarray, addresses: list[int], cfg: pd_config.PostDecisionConfig) -> float:
    """Evaluate one flat weight vector at pre-computed tuple addresses."""
    flat = np.asarray(weights, dtype=np.float64).ravel()
    value = 0.0
    for tuple_index, address in enumerate(addresses):
        value += float(flat[tuple_index * cfg.tuple_weights + address])
    return value


def eval_table(weights: np.ndarray, board: int, cfg: pd_config.PostDecisionConfig) -> float:
    """Evaluate one flat weight vector on a board, summing tuples 0..16 in order."""
    return eval_addresses(weights, tuple_addresses(board, cfg), cfg)


# ---------------------------------------------------------------------------
# Greedy decision (strict >, scanning actions 0..3 -> lowest index wins ties)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    """One legal action of a board: ``q_value = reward + U(afterstate)``."""

    action: int
    after_board: int
    reward: int
    q_value: float


def legal_candidates(u_weights: np.ndarray, board: int, cfg: pd_config.PostDecisionConfig) -> list[Candidate]:
    """All legal actions in canonical order 0..3 with ``q = r + U(f(s, a))``."""
    candidates: list[Candidate] = []
    for action in ACTIONS:
        after_board, reward = apply_move_py(board, action)
        if after_board == board:
            continue
        q_value = float(reward) + eval_table(u_weights, after_board, cfg)
        candidates.append(Candidate(action, after_board, int(reward), q_value))
    return candidates


def greedy_choice(candidates: list[Candidate]) -> Candidate | None:
    """Strict ``>`` scan in action order: the lowest action index wins ties."""
    best: Candidate | None = None
    for candidate in candidates:
        if best is None or candidate.q_value > best.q_value:
            best = candidate
    return best


# ---------------------------------------------------------------------------
# One Coupled Dual-TD step (literal two-stage reference)
# ---------------------------------------------------------------------------
@dataclass
class CoupledDualStep:
    """Everything one coupled-dual step reads, computes and writes."""

    board: int
    next_board: int
    action: int
    after_board: int
    reward: int
    q_values: dict[int, float]
    q_max: float
    v_s_before: float
    delta_v: float
    v_s_after: float
    u_chosen: float
    terminal: bool
    v_next_before: float | None
    v_next_after: float | None
    y_u: float
    delta_u: float
    v_weights: np.ndarray
    u_weights: np.ndarray


def coupled_dual_step(
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    board: int,
    next_board: int,
    *,
    alpha_v: float,
    alpha_u: float,
    cfg: pd_config.PostDecisionConfig,
    terminal: bool | None = None,
) -> CoupledDualStep:
    """One literal Coupled Dual-TD step on copied (V, U) weights.

    * decision:    ``q_cand(a) = r + U(f(s,a))``, strict-``>`` greedy (0..3);
    * update A:    ``V(s)  += alpha_v * (q_max - V(s))``;
    * update B:    ``y_U = 0 if s'' terminal else V(s'')`` (``V`` AFTER update A),
                   ``U(s') += alpha_u * (y_U - U(s'))``.

    ``next_board`` is the observed post-spawn board s''; the caller supplies it
    so the test can exercise any transition deterministically.
    """
    v = np.array(v_weights, dtype=np.float64, copy=True).ravel()
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    if v.size != cfg.total_weights or u.size != cfg.total_weights:
        raise ValueError("weight arrays must match cfg.total_weights")

    candidates = legal_candidates(u, board, cfg)
    chosen = greedy_choice(candidates)
    if chosen is None:
        raise ValueError(f"board {board:#x} has no legal action")

    addrs_s = tuple_addresses(board, cfg)
    v_s_before = eval_addresses(v, addrs_s, cfg)
    delta_v = alpha_v * (chosen.q_value - v_s_before)
    for tuple_index, address in enumerate(addrs_s):
        v[tuple_index * cfg.tuple_weights + address] += delta_v
    v_s_after = v_s_before + delta_v

    u_chosen = chosen.q_value - float(chosen.reward)
    terminal_flag = is_terminal_py(next_board) if terminal is None else bool(terminal)
    if terminal_flag:
        v_next_before: float | None = None
        v_next_after: float | None = None
        y_u = 0.0
    else:
        v_next_before = eval_table(v_weights, next_board, cfg)
        v_next_after = eval_table(v, next_board, cfg)  # updated V table
        y_u = v_next_after

    delta_u = alpha_u * (y_u - u_chosen)
    for tuple_index, address in enumerate(tuple_addresses(chosen.after_board, cfg)):
        u[tuple_index * cfg.tuple_weights + address] += delta_u

    return CoupledDualStep(
        board=int(board),
        next_board=int(next_board),
        action=chosen.action,
        after_board=chosen.after_board,
        reward=chosen.reward,
        q_values={c.action: c.q_value for c in candidates},
        q_max=chosen.q_value,
        v_s_before=v_s_before,
        delta_v=delta_v,
        v_s_after=v_s_after,
        u_chosen=u_chosen,
        terminal=terminal_flag,
        v_next_before=v_next_before,
        v_next_after=v_next_after,
        y_u=y_u,
        delta_u=delta_u,
        v_weights=v,
        u_weights=u,
    )


# ---------------------------------------------------------------------------
# TD-Afterstate terminal-branch reference (baseline)
# ---------------------------------------------------------------------------
@dataclass
class AfterstateTerminalStep:
    """One TD-afterstate terminal step: ``U(s') += alpha * (0 - U(s'))``."""

    action: int
    after_board: int
    reward: int
    q_max: float
    u_after_before: float
    terminal: bool
    y: float
    delta: float
    u_weights: np.ndarray


def afterstate_terminal_step(
    u_weights: np.ndarray,
    board: int,
    next_board: int,
    *,
    alpha: float,
    cfg: pd_config.PostDecisionConfig,
) -> AfterstateTerminalStep:
    """Literal TD-afterstate terminal target: ``y = 0`` (not ``V`` / not a max)."""
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    candidates = legal_candidates(u, board, cfg)
    chosen = greedy_choice(candidates)
    if chosen is None:
        raise ValueError(f"board {board:#x} has no legal action")
    if not is_terminal_py(next_board):
        raise ValueError("afterstate_terminal_step requires a terminal next board")
    u_after = chosen.q_value - float(chosen.reward)
    delta = alpha * (0.0 - u_after)
    for tuple_index, address in enumerate(tuple_addresses(chosen.after_board, cfg)):
        u[tuple_index * cfg.tuple_weights + address] += delta
    return AfterstateTerminalStep(
        action=chosen.action,
        after_board=chosen.after_board,
        reward=chosen.reward,
        q_max=chosen.q_value,
        u_after_before=u_after,
        terminal=True,
        y=0.0,
        delta=delta,
        u_weights=u,
    )


# ---------------------------------------------------------------------------
# Full-game Coupled Dual-TD reference (bitwise parity anchor)
# ---------------------------------------------------------------------------
@dataclass
class CoupledDualGameResult:
    """Result of the pure-Python multi-game reference rollout."""

    v_weights: np.ndarray
    u_weights: np.ndarray
    rng_state: int
    scores: np.ndarray
    max_tiles: np.ndarray
    moves: np.ndarray
    terminal_updates: int
    terminal_next_boards: list[int] = field(default_factory=list)
    terminal_after_boards: list[int] = field(default_factory=list)


def _spawn(board: int, state: int, empty_count: np.ndarray) -> tuple[int, int]:
    """One SplitMix64 spawn via the shared ``add_random_tile_nb`` primitive."""
    new_board, new_state = add_random_tile_nb(np.uint64(board), np.uint64(state), empty_count)
    return int(new_board), int(new_state)


def train_coupled_dual_games(
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    rng_state: int,
    n_games: int,
    *,
    alpha_v: float,
    alpha_u: float,
    cfg: pd_config.PostDecisionConfig,
    empty_count: np.ndarray | None = None,
) -> CoupledDualGameResult:
    """Play ``n_games`` greedy Coupled Dual-TD training games in pure Python.

    Mirrors ``src.post_decision.kernels.train_coupled_dual_batch`` step by step:
    same SplitMix64 spawn stream, same greedy tie-break and the same update
    order (V update -> spawn -> read updated V for the U target).
    """
    v = np.array(v_weights, dtype=np.float64, copy=True).ravel()
    u = np.array(u_weights, dtype=np.float64, copy=True).ravel()
    if v.size != cfg.total_weights or u.size != cfg.total_weights:
        raise ValueError("weight arrays must match cfg.total_weights")
    if empty_count is None:
        empty_count = pd_tables.get_tables()["empty_count"]
    state = int(rng_state) & ((1 << 64) - 1)
    scores = np.zeros(n_games, dtype=np.int64)
    max_tiles = np.zeros(n_games, dtype=np.int64)
    moves_out = np.zeros(n_games, dtype=np.int64)
    terminal_updates = 0
    terminal_next_boards: list[int] = []
    terminal_after_boards: list[int] = []

    for game in range(n_games):
        board = 0
        board, state = _spawn(board, state, empty_count)
        board, state = _spawn(board, state, empty_count)
        score = 0
        moves = 0

        addrs_s = tuple_addresses(board, cfg)
        v_s = eval_addresses(v, addrs_s, cfg)
        chosen = greedy_choice(legal_candidates(u, board, cfg))

        while chosen is not None:
            reward = chosen.reward
            after = chosen.after_board
            q_max = chosen.q_value
            u_chosen = q_max - float(reward)
            score += reward
            moves += 1

            # ---- update A: deterministic stage, reuse q_max ---------------
            delta_v = alpha_v * (q_max - v_s)
            for tuple_index, address in enumerate(addrs_s):
                v[tuple_index * cfg.tuple_weights + address] += delta_v
            v_s = v_s + delta_v

            # ---- random tile spawn -> s'' ---------------------------------
            next_board, state = _spawn(after, state, empty_count)

            if is_terminal_py(next_board):
                # ---- terminal: y_U = 0 exactly ----------------------------
                delta_u = alpha_u * (0.0 - u_chosen)
                for tuple_index, address in enumerate(tuple_addresses(after, cfg)):
                    u[tuple_index * cfg.tuple_weights + address] += delta_u
                terminal_updates += 1
                terminal_next_boards.append(next_board)
                terminal_after_boards.append(after)
                board = next_board
                break

            # ---- update B: target is V(s'') from the UPDATED V table -----
            addrs_s = tuple_addresses(next_board, cfg)
            v_s = eval_addresses(v, addrs_s, cfg)
            delta_u = alpha_u * (v_s - u_chosen)
            for tuple_index, address in enumerate(tuple_addresses(after, cfg)):
                u[tuple_index * cfg.tuple_weights + address] += delta_u
            board = next_board
            chosen = greedy_choice(legal_candidates(u, board, cfg))

        scores[game] = score
        max_tiles[game] = max_exponent_py(board)
        moves_out[game] = moves

    return CoupledDualGameResult(
        v_weights=v,
        u_weights=u,
        rng_state=state,
        scores=scores,
        max_tiles=max_tiles,
        moves=moves_out,
        terminal_updates=terminal_updates,
        terminal_next_boards=terminal_next_boards,
        terminal_after_boards=terminal_after_boards,
    )


__all__ = [
    "ACTIONS",
    "AfterstateTerminalStep",
    "Candidate",
    "CoupledDualGameResult",
    "CoupledDualStep",
    "afterstate_terminal_step",
    "apply_move_py",
    "board_to_grid",
    "coupled_dual_step",
    "eval_addresses",
    "eval_table",
    "greedy_choice",
    "grid_to_board",
    "is_terminal_py",
    "legal_candidates",
    "max_exponent_py",
    "train_coupled_dual_games",
    "tuple_addresses",
]
