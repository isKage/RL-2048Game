"""Slow, literal reference implementation of the three paper TD algorithms.

This module is deliberately written as straightforward Python (lists, loops,
NumPy LUT indexing) and is *independent* of the Numba kernels and of the
``GAME`` engine.  The tests use it as the semantic anchor: the fast kernels
must reproduce exactly the games, scores and weight updates it produces when
given the same SplitMix64 random stream (the kernels and this reference share
the same RNG call sequence, so every random tile and every greedy tie-break is
identical).

Algorithm definitions follow Szubert & Jaskowski (CIG 2014), Figs. 3-6:

* ``q-learning``    : four action networks ``V_a(s)``, Q-learning update (Fig. 4)
* ``td-state``      : one state network, expectation over next states (Fig. 5)
* ``td-afterstate`` : one afterstate network, afterstate TD update (Fig. 6)
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from src.reproduce import config

MASK64: int = (1 << 64) - 1
LUT_W: int = config.TUPLE_WEIGHTS
Q_STRIDE: int = config.TOTAL_WEIGHTS
TUPLES = config.TUPLE_CELLS
PROB_TWO: float = 0.9
PROB_FOUR: float = 0.1


def next_rand(state: int) -> tuple[int, int]:
    """SplitMix64 step, identical to ``src.reproduce.training.kernels._next_rand``."""
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = z ^ (z >> 31)
    return state, z


def move_row(values: Sequence[int]) -> tuple[list[int], int]:
    """2048 LEFT move on one row of exponents -> ``(new_row, reward)``."""
    # Standard 2048 row move: drop zeros first (slide), then merge adjacent equal
    # tiles once from the move side.  [2, 0, 2, 0] LEFT -> [4, 0, 0, 0].
    nonzero = [value for value in values if value != 0]
    merged: list[int] = []
    reward = 0
    index = 0
    while index < len(nonzero):
        value = nonzero[index]
        if index + 1 < len(nonzero) and nonzero[index + 1] == value:
            new_value = value + 1
            merged.append(new_value)
            reward += 1 << new_value
            index += 2
        else:
            merged.append(value)
            index += 1
    merged.extend([0] * (4 - len(merged)))
    return merged, reward


def apply_move(board: tuple[int, ...], action: int) -> tuple[tuple[int, ...], int]:
    """Apply one 2048 move to a 16-tuple of exponents (0=UP,1=RIGHT,2=DOWN,3=LEFT)."""
    grid = [list(board[row * 4:(row + 1) * 4]) for row in range(4)]
    reward = 0
    if action == 3:  # LEFT
        for row in range(4):
            new_row, gained = move_row(grid[row])
            grid[row] = new_row
            reward += gained
    elif action == 1:  # RIGHT
        for row in range(4):
            new_row, gained = move_row(grid[row][::-1])
            grid[row] = new_row[::-1]
            reward += gained
    elif action == 0:  # UP
        for col in range(4):
            new_col, gained = move_row([grid[row][col] for row in range(4)])
            reward += gained
            for row in range(4):
                grid[row][col] = new_col[row]
    elif action == 2:  # DOWN
        for col in range(4):
            new_col, gained = move_row([grid[row][col] for row in range(4)][::-1])
            reward += gained
            new_col = new_col[::-1]
            for row in range(4):
                grid[row][col] = new_col[row]
    else:
        raise ValueError(f"invalid action: {action}")
    return tuple(grid[row][col] for row in range(4) for col in range(4)), reward


def add_tile(board: tuple[int, ...], state: int) -> tuple[tuple[int, ...], int]:
    """Add a random 2 (p=0.9) or 4 (p=0.1) tile on a random empty cell."""
    empty = [index for index, value in enumerate(board) if value == 0]
    state, rnd = next_rand(state)
    cell = empty[rnd % len(empty)]
    state, rnd2 = next_rand(state)
    tile = 2 if rnd2 % 10 == 0 else 1
    new_board = list(board)
    new_board[cell] = tile
    return tuple(new_board), state


def is_terminal(board: tuple[int, ...]) -> bool:
    """True iff no legal move exists."""
    if any(value == 0 for value in board):
        return False
    return all(apply_move(board, action)[0] == board for action in range(4))


def max_exponent(board: tuple[int, ...]) -> int:
    return max(board)


def addresses(board: tuple[int, ...]) -> list[int]:
    """Base-15 addresses of all 17 tuples for ``board`` (values clamped at 14)."""
    result: list[int] = []
    for cells in TUPLES:
        address = 0
        for cell in cells:
            address = address * 15 + min(board[cell], config.MAX_EXPONENT)
        result.append(address)
    return result


def eval_net(flat: np.ndarray, offset: int, board: tuple[int, ...]) -> float:
    """Evaluate one n-tuple network (17 LUTs) on ``board``."""
    addrs = addresses(board)
    return float(sum(flat[offset + tuple_index * LUT_W + addrs[tuple_index]] for tuple_index in range(config.NUM_TUPLES)))


def update_net(flat: np.ndarray, offset: int, board: tuple[int, ...], target: float, alpha: float) -> float:
    """TD update of one network at ``board``: add alpha*(target - V(board)) to all 17 LUTs."""
    addrs = addresses(board)
    value = float(sum(flat[offset + tuple_index * LUT_W + addrs[tuple_index]] for tuple_index in range(config.NUM_TUPLES)))
    delta = alpha * (target - value)
    for tuple_index in range(config.NUM_TUPLES):
        flat[offset + tuple_index * LUT_W + addrs[tuple_index]] += delta
    return value


def legal_actions(board: tuple[int, ...]) -> list[tuple[int, tuple[int, ...], int]]:
    """Legal actions in canonical order ``[UP, RIGHT, DOWN, LEFT]``."""
    result: list[tuple[int, tuple[int, ...], int]] = []
    for action in range(4):
        after, reward = apply_move(board, action)
        if after != board:
            result.append((action, after, reward))
    return result


def _initial_state(state: int) -> tuple[tuple[int, ...], int]:
    board: tuple[int, ...] = tuple([0] * 16)
    board, state = add_tile(board, state)
    board, state = add_tile(board, state)
    return board, state


def _greedy_afterstate(
    flat: np.ndarray, board: tuple[int, ...]
) -> tuple[int, tuple[int, ...], int, float]:
    """Return ``(best_action, afterstate, reward, f(afterstate))`` for TD-afterstate."""
    best_action, best_after, best_reward, best_value, best_f = -1, None, 0, -1e300, 0.0
    for action, after, reward in legal_actions(board):
        f_value = eval_net(flat, 0, after)
        value = reward + f_value
        if value > best_value:
            best_action, best_after, best_reward, best_value, best_f = action, after, reward, value, f_value
    assert best_after is not None
    return best_action, best_after, best_reward, best_f


def _play_afterstate(
    flat: np.ndarray, alpha: float, state: int, learn: bool
) -> tuple[int, int, int, int]:
    """One game of TD-afterstate training (learn=True) or greedy evaluation."""
    board, state = _initial_state(state)
    score = 0
    moves = 0
    while True:
        action, after, reward, f_value = _greedy_afterstate(flat, board)
        if action < 0:
            break
        score += reward
        moves += 1
        next_board, state = add_tile(after, state)
        if learn:
            if is_terminal(next_board):
                target = 0.0
            else:
                _, best_after, best_reward, best_f = _greedy_afterstate(flat, next_board)
                target = best_reward + best_f
            update_net(flat, 0, after, target, alpha)
        if is_terminal(next_board):
            board = next_board
            break
        board = next_board
    return score, max_exponent(board) if board else 0, moves, state


def _play_q(
    flat: np.ndarray, alpha: float, state: int, learn: bool
) -> tuple[int, int, int, int]:
    """One game of Q-learning training (learn=True) or greedy evaluation."""
    board, state = _initial_state(state)
    score = 0
    moves = 0
    while True:
        best_action, best_value = -1, -1e300
        for action, _after, _reward in legal_actions(board):
            value = eval_net(flat, action * Q_STRIDE, board)
            if value > best_value:
                best_action, best_value = action, value
        if best_action < 0:
            break
        old_value = eval_net(flat, best_action * Q_STRIDE, board)
        after, reward = apply_move(board, best_action)
        score += reward
        moves += 1
        next_board, state = add_tile(after, state)
        if learn:
            if is_terminal(next_board):
                target = float(reward)
            else:
                vnext = max(
                    eval_net(flat, action * Q_STRIDE, next_board)
                    for action, _after, _reward in legal_actions(next_board)
                )
                target = reward + vnext
            update = alpha * (target - old_value)
            addrs = addresses(board)
            for tuple_index in range(config.NUM_TUPLES):
                flat[best_action * Q_STRIDE + tuple_index * LUT_W + addrs[tuple_index]] += update
        if is_terminal(next_board):
            board = next_board
            break
        board = next_board
    return score, max_exponent(board) if board else 0, moves, state


def _td_action_value(flat: np.ndarray, board: tuple[int, ...], action: int) -> tuple[float, tuple[int, ...], int]:
    """``r + sum_{s_next} P(s,a,s_next) V(s_next)`` for one legal action."""
    after, reward = apply_move(board, action)
    empties = [index for index, value in enumerate(after) if value == 0]
    empty_count = len(empties)
    total = 0.0
    for cell in empties:
        for tile_exponent, probability in ((1, PROB_TWO), (2, PROB_FOUR)):
            next_board = list(after)
            next_board[cell] = tile_exponent
            next_board_tuple = tuple(next_board)
            # Terminal successors have V = 0 (MDP convention, paper Fig. 5).
            if not is_terminal(next_board_tuple):
                total += probability * eval_net(flat, 0, next_board_tuple)
    return reward + total / empty_count, after, reward


def _play_tdstate(
    flat: np.ndarray, alpha: float, state: int, learn: bool
) -> tuple[int, int, int, int]:
    """One game of TD-state training (learn=True) or greedy evaluation."""
    board, state = _initial_state(state)
    score = 0
    moves = 0
    while True:
        best_action, best_after, best_reward = -1, None, 0
        best_value = -1e300
        for action, _after, _reward in legal_actions(board):
            value, after, reward = _td_action_value(flat, board, action)
            if value > best_value:
                best_action, best_value, best_after, best_reward = action, value, after, reward
        if best_action < 0:
            break
        assert best_after is not None
        score += best_reward
        moves += 1
        next_board, state = add_tile(best_after, state)
        if learn:
            value_current = eval_net(flat, 0, board)
            if is_terminal(next_board):
                target = float(best_reward)
            else:
                target = best_reward + eval_net(flat, 0, next_board)
            update_net(flat, 0, board, target, alpha)
        if is_terminal(next_board):
            board = next_board
            break
        board = next_board
    return score, max_exponent(board) if board else 0, moves, state


_PLAYERS: dict[str, Callable[..., tuple[int, int, int, int]]] = {
    "td-afterstate": _play_afterstate,
    "q-learning": _play_q,
    "td-state": _play_tdstate,
}


def train(
    algorithm: str, flat: np.ndarray, alpha: float, seed: int, num_games: int
) -> list[tuple[int, int, int]]:
    """Literal training loop; mutates ``flat`` in place and returns per-game outcomes."""
    if algorithm not in _PLAYERS:
        raise ValueError(f"unknown algorithm: {algorithm}")
    player = _PLAYERS[algorithm]
    state = int(seed) & MASK64
    outcomes: list[tuple[int, int, int]] = []
    for _ in range(num_games):
        score, max_exp, moves, state = player(flat, float(alpha), state, True)
        outcomes.append((score, max_exp, moves))
    return outcomes


def evaluate(
    algorithm: str, flat: np.ndarray, seed: int, num_games: int
) -> list[tuple[int, int, int]]:
    """Literal greedy evaluation loop (no updates)."""
    if algorithm not in _PLAYERS:
        raise ValueError(f"unknown algorithm: {algorithm}")
    player = _PLAYERS[algorithm]
    state = int(seed) & MASK64
    outcomes: list[tuple[int, int, int]] = []
    for _ in range(num_games):
        score, max_exp, moves, state = player(flat, 0.0, state, False)
        outcomes.append((score, max_exp, moves))
    return outcomes