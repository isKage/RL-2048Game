"""RL environment adapter around the isolated :mod:`GAME.game2048` engine.

``Game2048Env`` wraps :class:`GAME.game2048.Game2048` / ``Board`` / ``Action``
without duplicating game rules.  It exposes the small interface expected by
the agents and learners:

* ``reset(seed=None)`` -- new game, reseeding when ``seed`` is given;
* ``state()`` / ``board_exponents()`` -- ``(4, 4)`` int8 grid of exponents;
* ``legal_actions()`` -- legal actions in canonical order ``[UP, RIGHT, DOWN, LEFT]``;
* ``afterstate(action)`` -- ``(afterstate Board, reward)``;
* ``possible_next_states(afterstate)`` -- ``[(prob, Board)]`` for the random tile
  (0.9/e for a 2, 0.1/e for a 4, row-major empty cells, 2 before 4);
* ``step(action)`` -- :class:`StepOutcome` (moved, reward, score, win, over,
  board, max_tile, moves, action);
* ``is_terminal()``, ``max_tile()``, ``score``, ``board``.

For the web-UI policy provider, :meth:`Game2048Env.from_board` builds a
read-only view over a copy of a live ``GAME`` board.  It supports every
read-only query (``legal_actions``, ``afterstate``, ``possible_next_states``,
``state``, ``is_terminal``, ``max_tile``) and refuses ``reset``/``step``, so
choosing an action can never mutate the game owned by the server.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Side length of the 2048 board.  Kept local so this shared environment adapter
#: does not depend on either experiment branch's configuration module.
BOARD_SIZE: int = 4

#: Probability of spawning a 2-tile (the remaining 0.1 spawns a 4-tile).
PROB_TWO: float = 0.9
#: Probability of spawning a 4-tile.
PROB_FOUR: float = 0.1
#: Canonical action labels in tie-break order.
CANONICAL_ACTION_NAMES: tuple[str, str, str, str] = ("UP", "RIGHT", "DOWN", "LEFT")

_GAME_MODULE_NAME = "GAME.game2048"
_GAME_MODULE: Any | None = None


def _game_module() -> Any:
    """Import :mod:`GAME.game2048` lazily so model/serving modules load without GAME."""
    global _GAME_MODULE
    if _GAME_MODULE is None:
        try:
            _GAME_MODULE = importlib.import_module(_GAME_MODULE_NAME)
        except Exception as exc:  # pragma: no cover - exercised only without GAME
            raise ImportError(
                "GAME.game2048 is not available; the standalone game under GAME/ "
                "is required for environment/rollout functionality"
            ) from exc
    return _GAME_MODULE


def exponents_from_board(board: Any) -> np.ndarray:
    """Return a board's ``(4, 4)`` tile exponents as an int8 numpy array.

    ``board`` may be a ``GAME.game2048.Board`` or any object exposing
    ``to_exponents()``.  Exponents are raw (0 = empty, k = tile ``2**k``) and
    are *not* clamped to 14; the n-tuple network clamps when encoding.
    """
    if not hasattr(board, "to_exponents"):
        raise TypeError(
            f"expected a board object with to_exponents(), got {type(board).__name__}"
        )
    grid = np.asarray(board.to_exponents(), dtype=np.int8)
    if grid.shape != (BOARD_SIZE, BOARD_SIZE):
        raise ValueError(
            f"board.to_exponents() must return a {BOARD_SIZE}x{BOARD_SIZE} grid, "
            f"got shape {grid.shape}"
        )
    return grid


@dataclass(frozen=True)
class StepOutcome:
    """Result of :meth:`Game2048Env.step` (one applied move + random tile).

    Attributes
    ----------
    moved:
        True when the move changed the board; an illegal/no-op action yields
        ``moved=False`` with no reward and no random tile consumed.
    reward:
        Points gained by this move (sum of newly merged tile values).
    score:
        Cumulative game score after the move.
    win:
        Latched flag: True once a 2048 tile has appeared (also aliased as ``won``).
    over:
        True when the game has ended (no legal moves remain).
    board:
        The new ``GAME.game2048.Board`` after the move (including the random tile).
    max_tile:
        Largest tile value on the new board.
    moves:
        Number of moves played so far.
    action:
        The action that was applied.
    """

    moved: bool
    reward: int
    score: int
    win: bool
    over: bool
    board: Any
    max_tile: int
    moves: int
    action: Any = None

    @property
    def won(self) -> bool:
        """Alias of :attr:`win` (matches ``GAME``'s ``MoveOutcome.won``)."""
        return self.win


class Game2048Env:
    """2048 RL environment wrapping ``GAME.game2048.Game2048``.

    ``Game2048Env(seed)`` already starts an initial game (like ``Game2048``).
    :meth:`reset` starts a new game: with an explicit ``seed`` the game is
    reproducible; with ``seed=None`` the RNG stream continues, so repeated
    resets produce different games.

    Parameters
    ----------
    seed:
        Optional seed for the underlying ``Game2048`` RNG.
    game:
        Optional existing ``Game2048`` instance to wrap (useful for tests or
        preloaded positions); when given, ``seed`` is ignored.
    """

    def __init__(self, seed: int | None = None, *, game: Any | None = None) -> None:
        module = _game_module()
        self._board_cls = module.Board
        self._game: Any | None = game if game is not None else module.Game2048(seed=seed)
        self._view_board: Any | None = None
        self._seed: int | None = seed

    # -- construction of read-only views ----------------------------------
    @classmethod
    def from_board(cls, board: Any) -> "Game2048Env":
        """Build a read-only environment view over a copy of ``board``.

        Only read-only queries are permitted (``state``, ``legal_actions``,
        ``afterstate``, ``possible_next_states``, ``is_terminal``,
        ``max_tile``); ``reset`` and ``step`` raise :class:`RuntimeError`.
        The original board is copied and never mutated, which is what the
        serving policy provider uses to evaluate a live game.
        """
        if not hasattr(board, "copy"):
            raise TypeError(
                f"expected a board object with copy(), got {type(board).__name__}"
            )
        env = cls.__new__(cls)
        env._board_cls = None
        env._game = None
        env._view_board = board.copy()
        env._seed = None
        return env

    # -- properties --------------------------------------------------------
    @property
    def game(self) -> Any | None:
        """The wrapped ``Game2048`` instance, or ``None`` for a read-only view."""
        return self._game

    @property
    def is_view(self) -> bool:
        """True when this env is a read-only view created by :meth:`from_board`."""
        return self._view_board is not None

    @property
    def board(self) -> Any:
        """Current ``GAME.game2048.Board`` (a copy for read-only views)."""
        if self._game is not None:
            return self._game.board
        return self._view_board

    @property
    def score(self) -> int:
        """Current game score (0 for read-only views)."""
        return int(self._game.score) if self._game is not None else 0

    @property
    def moves(self) -> int:
        """Number of moves played in the current game (0 for read-only views)."""
        return int(self._game.moves) if self._game is not None else 0

    @property
    def seed(self) -> int | None:
        """Seed passed to the constructor (``None`` if unseeded or a view)."""
        return self._seed

    # -- state & actions ---------------------------------------------------
    def state(self) -> np.ndarray:
        """Current board exponents as a ``(4, 4)`` int8 array."""
        return exponents_from_board(self.board)

    def board_exponents(self) -> np.ndarray:
        """Alias of :meth:`state`."""
        return self.state()

    def legal_actions(self) -> list[Any]:
        """Legal actions in canonical order ``[UP, RIGHT, DOWN, LEFT]``."""
        actions = list(self.board.legal_actions())
        # GAME's Action is an IntEnum with UP=0, RIGHT=1, DOWN=2, LEFT=3, so
        # sorting by integer value yields the canonical order even if a board
        # implementation returns actions in another order.
        return sorted(set(actions), key=int)

    def afterstate(self, action: Any) -> tuple[Any, int]:
        """Deterministic slide+merge result of ``action``: ``(Board, reward)``.

        The current board is not modified.  For an illegal action the result is
        an equal copy with reward 0 (matching ``Board.afterstate``); callers
        normally only evaluate actions returned by :meth:`legal_actions`.
        """
        board, reward = self.board.afterstate(action)
        return board, int(reward)

    def possible_next_states(self, afterstate: Any) -> list[tuple[float, Any]]:
        """All random-tile successors of ``afterstate``.

        For an afterstate with ``e`` empty cells, returns ``2 * e`` pairs in a
        deterministic order (empty cells in row-major order; for each cell a
        2-tile with probability ``0.9 / e`` followed by a 4-tile with
        probability ``0.1 / e``).  Probabilities sum to 1; a full board yields
        an empty list.
        """
        if self._board_cls is None:
            board_cls = _game_module().Board
        else:
            board_cls = self._board_cls
        exponents = afterstate.to_exponents()
        empty_cells = [
            (row, col)
            for row in range(BOARD_SIZE)
            for col in range(BOARD_SIZE)
            if exponents[row][col] == 0
        ]
        if not empty_cells:
            return []
        count = len(empty_cells)
        prob_two = PROB_TWO / count
        prob_four = PROB_FOUR / count
        next_states: list[tuple[float, Any]] = []
        for row, col in empty_cells:
            for probability, exponent in ((prob_two, 1), (prob_four, 2)):
                grid = [list(exp_row) for exp_row in exponents]
                grid[row][col] = exponent
                next_states.append((probability, board_cls.from_exponents(grid)))
        return next_states

    def is_terminal(self) -> bool:
        """True when the game is over (no legal moves remain)."""
        return bool(self.board.is_terminal())

    def max_tile(self) -> int:
        """Largest tile value currently on the board."""
        return int(self.board.max_tile())

    # -- interaction -------------------------------------------------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        """Start a new game and return the initial state exponents.

        With an explicit ``seed`` the underlying RNG is reseeded, making the
        game reproducible; with ``seed=None`` the current RNG stream continues.
        """
        if self._game is None:
            raise RuntimeError("cannot reset a read-only environment view")
        self._game.reset(seed=seed)
        if seed is not None:
            self._seed = int(seed)
        return self.state()

    def step(self, action: Any) -> StepOutcome:
        """Apply ``action`` and return a :class:`StepOutcome`."""
        if self._game is None:
            raise RuntimeError("cannot step a read-only environment view")
        outcome = self._game.move(action)
        return StepOutcome(
            moved=bool(outcome.moved),
            reward=int(outcome.reward),
            score=int(outcome.score),
            win=bool(outcome.won),
            over=bool(outcome.over),
            board=outcome.board,
            max_tile=int(outcome.max_tile),
            moves=int(outcome.moves),
            action=outcome.action,
        )

    # -- misc --------------------------------------------------------------
    def __repr__(self) -> str:
        kind = "view" if self.is_view else "game"
        return (
            f"Game2048Env({kind}, score={self.score}, moves={self.moves}, "
            f"max_tile={self.max_tile()}, terminal={self.is_terminal()})"
        )


__all__ = [
    "CANONICAL_ACTION_NAMES",
    "PROB_FOUR",
    "PROB_TWO",
    "Game2048Env",
    "StepOutcome",
    "exponents_from_board",
]
