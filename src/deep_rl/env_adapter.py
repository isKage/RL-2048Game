"""Adapter from the existing 2048 game implementation to the Deep RL ports.

Rules are **not** re-implemented here.  The fast adapter delegates every rule
decision to the already-completed 2014 game kernels in
``src/training/kernels.py`` (``apply_move_nb``, ``add_random_tile_nb``,
``is_terminal_nb``, ``max_exponent``, SplitMix64 ``_next_rand``) which are
themselves cross-checked against the standalone ``GAME/game2048.py`` engine.
The tests replay random boards through both and require identical
``legal_actions`` / afterstate boards / rewards / terminal flags.

Representation: a board is a ``uint64`` with sixteen 4-bit tile exponents
(row-major, cell ``i`` at bits ``4*i``); the same packing as the 2014 trainer.
The Python-facing API uses :class:`BoardObservation` (tuple of exponent rows).

Spawn protocol (identical to the 2048 rules and the 2014 implementation):
uniform random empty cell; tile 2 with probability 0.9, tile 4 with
probability 0.1.  An illegal action is never executed: ``step`` raises
:class:`IllegalActionError` and consumes no RNG.

Two adapters are provided:

* :class:`FastGameEnv` -- single-game ``GameEnvPort`` used for tests, scripted
  checks and any API-level caller;
* the batched rollout kernels live in :mod:`src.deep_rl.rollout` and drive many
  concurrent games for the formal training / evaluation loops while calling
  the same 2014 primitives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from numba import njit

from src.training.kernels import (
    _next_rand as _splitmix64_next_nb,
    add_random_tile_nb,
    apply_move_nb,
    is_terminal_nb,
    max_exponent,
)
from src.training.tables import get_tables

from .interfaces import (
    ACTION_NAMES,
    Action,
    BOARD_SIZE,
    BoardObservation,
    IllegalActionError,
    NUM_CELLS,
    StepResult,
    WIN_EXPONENT,
)
from .rng import u64


class TileOverflowError(RuntimeError):
    """A move would create a tile above 32768 (exponent 16).

    The completed 2014 implementation packs each tile exponent into a 4-bit
    nibble, so a single tile can represent 2^0 .. 2^15 (32768).  Merging two
    32768 tiles into 65536 would overflow that packing; instead of silently
    corrupting the board the adapter detects the overflow (tile sum is not
    conserved by a slide/merge) and raises this error.  The FC-CNN *input*
    encoding itself saturates any exponent > 15 into channel 15 (see
    ``encoding.py``); the packed-board limit only concerns the inherited 2014
    rule kernels.  Reaching 32768 did not happen in the formal runs.
    """


# ---------------------------------------------------------------------------
# Numba primitives (thin wrappers around the existing 2014 rule kernels)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _has_exp15_nb(board):
    """Whether any cell holds exponent 15 (tile 32768); merging those overflows."""
    for i in range(16):
        if ((board >> np.uint64(4 * i)) & np.uint64(15)) == np.uint64(15):
            return True
    return False


@njit(cache=True)
def _tile_sum_nb(board):
    """Sum of tile values on a packed board (slide/merge must preserve it)."""
    total = np.int64(0)
    for i in range(16):
        e = np.int64((board >> np.uint64(4 * i)) & np.uint64(15))
        if e > 0:
            total += np.int64(1) << e
    return total


def _afterstate_overflows(board: int | np.uint64, after: int | np.uint64) -> bool:
    """True if ``after`` cannot be a valid slide+merge of ``board`` (4-bit overflow).

    All scalars passed to Numba kernels are explicitly cast to ``np.uint64``:
    a Python ``int`` argument would otherwise let Numba compile an ``int64``
    overload, silently corrupting SplitMix64 / packed boards above 2**63.
    """
    b = np.uint64(board)
    a = np.uint64(after)
    return bool(_has_exp15_nb(b)) and int(_tile_sum_nb(b)) != int(_tile_sum_nb(a))


@njit(cache=True)
def board_from_exponents_nb(exponents):
    """Pack a 16-cell exponent array (uint8/int8/int64) into a uint64 board."""
    board = np.uint64(0)
    for i in range(16):
        e = np.int64(exponents[i])
        if e < 0 or e > 15:
            raise ValueError("tile exponent must be in 0..15 for the packed board")
        board |= np.uint64(e) << np.uint64(4 * i)
    return board


@njit(cache=True)
def board_to_exponents_nb(board, out):
    """Unpack a uint64 board into ``out[0:16]`` (uint8 row-major exponents)."""
    for i in range(16):
        out[i] = np.uint8((board >> np.uint64(4 * i)) & np.uint64(15))


@njit(cache=True)
def legal_mask_nb(board, row_left, row_right):
    """Return the boolean legal-action mask ``[UP, RIGHT, DOWN, LEFT]``."""
    mask = np.zeros(4, dtype=np.bool_)
    for action in range(4):
        nb, _reward = apply_move_nb(board, action, row_left, row_right)
        mask[action] = nb != board
    return mask


@njit(cache=True)
def afterstate_nb(board, action, row_left, row_right):
    """Deterministic ``(afterstate_board, reward)`` of one action."""
    nb, reward = apply_move_nb(board, action, row_left, row_right)
    return nb, reward


@njit(cache=True)
def initial_board_nb(state, empty_count):
    """Place the two initial random tiles; return ``(board, new_state)``."""
    board = np.uint64(0)
    board, state = add_random_tile_nb(board, state, empty_count)
    board, state = add_random_tile_nb(board, state, empty_count)
    return board, state


# ---------------------------------------------------------------------------
# Python helpers
# ---------------------------------------------------------------------------
def action_to_name(action: int) -> str:
    """Canonical upper-case action name (``UP``/``RIGHT``/``DOWN``/``LEFT``)."""
    if int(action) not in (0, 1, 2, 3):
        raise ValueError(f"unknown action id: {action!r}")
    return ACTION_NAMES[int(action)]


def board_to_observation(board: int | np.uint64) -> BoardObservation:
    """Convert a packed uint64 board to :class:`BoardObservation`."""
    out = np.empty(NUM_CELLS, dtype=np.uint8)
    board_to_exponents_nb(np.uint64(board), out)
    return BoardObservation.from_flat(out.tolist())


def observation_to_board(observation: BoardObservation) -> np.uint64:
    """Pack a :class:`BoardObservation` into a uint64 board."""
    exps = np.asarray(observation.flat(), dtype=np.int64)
    return board_from_exponents_nb(exps)


def board_exponents_flat(board: int | np.uint64) -> np.ndarray:
    """Return the 16 raw exponents (uint8) of a packed board."""
    out = np.empty(NUM_CELLS, dtype=np.uint8)
    board_to_exponents_nb(np.uint64(board), out)
    return out


def legal_actions_from_board(board: int | np.uint64, tables: dict[str, np.ndarray] | None = None) -> list[int]:
    """Legal actions of a packed board in canonical order ``UP,RIGHT,DOWN,LEFT``."""
    tables = get_tables() if tables is None else tables
    mask = legal_mask_nb(np.uint64(board), tables["row_left"], tables["row_right"])
    return [int(a) for a in range(4) if bool(mask[a])]


def board_is_terminal(board: int | np.uint64, tables: dict[str, np.ndarray] | None = None) -> bool:
    """Whether a packed board has no legal move (existing 2014 terminal kernel)."""
    tables = get_tables() if tables is None else tables
    return bool(
        is_terminal_nb(
            np.uint64(board),
            tables["empty_count"],
            tables["row_adjacent_equal"],
        )
    )


def board_max_tile(board: int | np.uint64) -> int:
    """Largest tile value on a packed board."""
    exponent = int(max_exponent(np.uint64(board)))
    return 0 if exponent == 0 else int(1 << exponent)


# ---------------------------------------------------------------------------
# Single-game adapter (GameEnvPort)
# ---------------------------------------------------------------------------
class FastGameEnv:
    """Single-game :class:`GameEnvPort` over the existing 2014 rule kernels.

    ``FastGameEnv(seed)`` starts a fresh game with the SplitMix64 stream seeded
    by ``seed``.  ``reset(seed)`` reseeds; ``reset(None)`` continues the
    current SplitMix64 stream (so consecutive episodes differ but stay
    reproducible).

    The random spawn stream is the *same* SplitMix64 generator as the 2014
    training/evaluation kernels, and the initial two tiles are placed with the
    exact ``add_random_tile_nb`` kernel.
    """

    def __init__(self, seed: int | None = None) -> None:
        self._tables = get_tables()
        self._state: np.uint64 = np.uint64(0x2048 if seed is None else u64(seed))
        self._board: np.uint64 = np.uint64(0)
        self.score: int = 0
        self.moves: int = 0
        self.won: bool = False
        self.over: bool = False
        self.last_spawn: tuple[int, int, int] | None = None
        self._reset_board_and_state(seed)

    # -- lifecycle --------------------------------------------------------- #
    def _reset_board_and_state(self, seed: int | None) -> None:
        if seed is not None:
            self._state = np.uint64(u64(seed))
        board, state = initial_board_nb(
            np.uint64(self._state), self._tables["empty_count"]
        )
        self._board = np.uint64(board)
        self._state = np.uint64(state)
        self.score = 0
        self.moves = 0
        self.won = False
        self.over = False
        self.last_spawn = None

    def reset(self, seed: int | None = None) -> BoardObservation:
        """Start a new game; reseed when ``seed`` is given, else continue stream."""
        self._reset_board_and_state(seed)
        return self.board

    def close(self) -> None:  # pragma: no cover - nothing to release
        return None

    # -- queries ----------------------------------------------------------- #
    @property
    def board(self) -> BoardObservation:
        """Current board as a :class:`BoardObservation`."""
        return board_to_observation(self._board)

    @property
    def packed_board(self) -> int:
        """Current board in the packed uint64 representation."""
        return int(self._board)

    @property
    def rng_state(self) -> int:
        """Current SplitMix64 stream state (uint64 as Python int)."""
        return int(self._state)

    @property
    def max_tile(self) -> int:
        return board_max_tile(self._board)

    def is_terminal(self) -> bool:
        return bool(self.over)

    def legal_actions(self) -> list[int]:
        """Legal actions in canonical order ``UP, RIGHT, DOWN, LEFT``."""
        return legal_actions_from_board(self._board, self._tables)

    def legal_action_mask(self) -> list[bool]:
        mask = legal_mask_nb(
            np.uint64(self._board), self._tables["row_left"], self._tables["row_right"]
        )
        return [bool(v) for v in mask]

    # -- transitions ------------------------------------------------------- #
    def get_afterstate(self, action: int) -> tuple[BoardObservation, float]:
        """Deterministic slide+merge ``(afterstate, reward)``; no RNG consumed.

        For an illegal action the unchanged board and reward 0 are returned
        (matching ``GAME.game2048.Board.afterstate``); ``step`` never accepts
        illegal actions.
        """
        action = _validate_action_id(action)
        nb, reward = afterstate_nb(
            np.uint64(self._board), action, self._tables["row_left"], self._tables["row_right"]
        )
        nb = np.uint64(nb)
        if _afterstate_overflows(self._board, nb):
            raise TileOverflowError(
                f"action {ACTION_NAMES[action]} would merge two 32768 tiles into 65536, "
                "which the inherited 4-bit 2014 board representation cannot hold"
            )
        return board_to_observation(nb), float(reward)

    def step(self, action: int) -> StepResult:
        """Execute one *legal* action: slide+merge, spawn one random tile."""
        action = _validate_action_id(action)
        if self.over:
            raise IllegalActionError(
                f"cannot execute {ACTION_NAMES[action]}: the game is already over"
            )
        after, reward = afterstate_nb(
            np.uint64(self._board), action, self._tables["row_left"], self._tables["row_right"]
        )
        after = np.uint64(after)
        if after == self._board:
            raise IllegalActionError(
                f"action {ACTION_NAMES[action]} does not change the board"
            )
        if _afterstate_overflows(self._board, after):
            raise TileOverflowError(
                f"action {ACTION_NAMES[action]} would merge two 32768 tiles into 65536, "
                "which the inherited 4-bit 2014 board representation cannot hold"
            )
        # Spawn exactly one random tile after the (already applied) move.
        # Scalar args are np.uint64 so Numba resolves the uint64 overload
        # (a Python int would silently compile an int64 SplitMix64 kernel).
        next_board, next_state = add_random_tile_nb(
            np.uint64(after), np.uint64(self._state), self._tables["empty_count"]
        )
        next_board = np.uint64(next_board)
        self._state = np.uint64(next_state)
        self._board = np.uint64(next_board)
        self.score += int(reward)
        self.moves += 1
        terminal = bool(
            is_terminal_nb(
                next_board,
                self._tables["empty_count"],
                self._tables["row_adjacent_equal"],
            )
        )
        self.over = terminal
        max_exp = int(max_exponent(next_board))
        self.won = self.won or (max_exp >= WIN_EXPONENT)
        spawn_position, spawn_value = _spawn_from_change(after, next_board)
        self.last_spawn = (spawn_position[0], spawn_position[1], spawn_value)
        info = {
            "afterstate": board_to_observation(after),
            "afterstate_reward": int(reward),
            "spawn_position": spawn_position,
            "spawn_value": int(spawn_value),
            "score": int(self.score),
            "max_tile": board_max_tile(next_board),
            "max_exponent": max_exp,
            "won": bool(self.won),
            "moves": int(self.moves),
            "moved": True,
        }
        return StepResult(
            next_board=board_to_observation(next_board),
            reward=float(reward),
            terminated=terminal,
            info=info,
        )

    # -- convenience ------------------------------------------------------- #
    @classmethod
    def from_board_observation(
        cls, observation: BoardObservation, *, rng_state: int = 0
    ) -> "FastGameEnv":
        """Build a state view positioned at ``observation`` (no spawn consumed)."""
        env = cls.__new__(cls)
        env._tables = get_tables()
        env._board = np.uint64(observation_to_board(observation))
        env._state = np.uint64(u64(rng_state))
        env.score = 0
        env.moves = 0
        env.won = bool(observation.reached_2048())
        env.over = board_is_terminal(env._board, env._tables)
        env.last_spawn = None
        return env

    def copy(self) -> "FastGameEnv":
        clone = FastGameEnv.__new__(FastGameEnv)
        clone._tables = self._tables
        clone._state = self._state
        clone._board = self._board
        clone.score = self.score
        clone.moves = self.moves
        clone.won = self.won
        clone.over = self.over
        clone.last_spawn = self.last_spawn
        return clone

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"FastGameEnv(score={self.score}, moves={self.moves}, "
            f"max_tile={self.max_tile}, terminal={self.over})"
        )


def _validate_action_id(action: Any) -> int:
    if isinstance(action, Action):
        return int(action)
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
        raise ValueError(f"action must be an integer id 0..3, got {action!r}")
    value = int(action)
    if value not in (0, 1, 2, 3):
        raise ValueError(f"action must be in 0..3, got {value}")
    return value


def _spawn_from_change(before: np.uint64, after: np.uint64) -> tuple[tuple[int, int], int]:
    """Locate the spawned tile by diffing afterstate and next board.

    Returns ``((row, col), tile_value)`` where ``tile_value`` is the actual
    tile value (2 or 4), matching ``GAME.game2048.NewTile.value``.
    """
    before_exps = board_exponents_flat(before)
    after_exps = board_exponents_flat(after)
    diff = np.flatnonzero(before_exps != after_exps)
    if diff.size != 1:
        raise RuntimeError(
            f"expected exactly one spawned cell between afterstate and next state, got {diff.size}"
        )
    cell = int(diff[0])
    exponent = int(after_exps[cell])
    return (cell // BOARD_SIZE, cell % BOARD_SIZE), int(1 << exponent)


__all__ = [
    "FastGameEnv",
    "TileOverflowError",
    "action_to_name",
    "afterstate_nb",
    "board_exponents_flat",
    "board_from_exponents_nb",
    "board_is_terminal",
    "board_max_tile",
    "board_to_exponents_nb",
    "board_to_observation",
    "initial_board_nb",
    "legal_action_mask_from_board",
    "legal_actions_from_board",
    "legal_mask_nb",
    "observation_to_board",
]

# convenience alias used by tests / external callers
def legal_action_mask_from_board(board: int | np.uint64) -> list[bool]:
    tables = get_tables()
    mask = legal_mask_nb(np.uint64(board), tables["row_left"], tables["row_right"])
    return [bool(v) for v in mask]
