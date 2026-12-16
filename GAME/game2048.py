"""Pure-Python 2048 engine used by the standalone GAME/ UI and the RL environment.

This module is intentionally dependency-free (Python standard library only) and
fully isolated from the RL package under ``src/``.  It implements the exact rules
of the reference implementation in ``2048-master`` (Szubert & Jaskowski, CIG 2014):

* 4x4 board, two random starting tiles, each new tile is 2 (p=0.9) or 4 (p=0.1)
  placed uniformly in an empty cell;
* a move slides every tile in the chosen direction and merges adjacent equal tiles
  at most once per move (processed from the edge inwards), reward = sum of the
  values of the newly created (merged) tiles;
* reaching 2048 wins the game, which then continues; the game is over only when
  no legal move remains.

The public API is stable and is consumed by two independent layers:

* ``src/envs`` (RL environment / model provider): ``Action``, ``Board``, ``Game2048``,
  ``possible_next_states``;
* ``GAME/server.py`` + ``GAME/static`` (web UI): rich ``MoveOutcome`` objects carrying
  per-tile transitions, merges and the spawned tile so the frontend can animate
  slides, merges and new tiles.

Design notes
------------
* ``Board`` is the value object used for states and afterstates.  It is cheap to
  construct and exposes ``.grid`` (a 4x4 list of ints, read-only by convention),
  ``.to_exponents()`` / ``Board.from_exponents()`` and a pure ``afterstate()``.
* ``Game2048`` owns the mutable game state: board, score, move counter, win/over
  flags, a private ``random.Random`` and - for the UI only - stable tile identities.
* ``Game2048.move()`` always commits the final state synchronously (including the
  random tile) and reports every visual transition in its outcome, so the frontend
  never has to guess where a tile came from.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import IntEnum
from operator import index as _as_index
from typing import Any, Callable, Iterable, Sequence

__all__ = [
    "Action",
    "Board",
    "Game2048",
    "MoveOutcome",
    "TileTransition",
    "MergeEvent",
    "NewTile",
    "possible_next_states",
    "action_from_name",
    "action_to_name",
    "BOARD_SIZE",
    "WIN_TILE",
    "NUM_INITIAL_TILES",
    "RANDOM_FOUR_PROB",
    "PROB_TWO",
    "PROB_FOUR",
    "ACTION_NAMES",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

BOARD_SIZE = 4
"""Side length of the board (4x4)."""

WIN_TILE = 2048
"""Tile value that wins the game (play continues afterwards)."""

NUM_INITIAL_TILES = 2
"""Number of random tiles placed when a new game starts."""

RANDOM_FOUR_PROB = 0.1
"""Probability that a spawned tile is a 4 (otherwise it is a 2)."""

PROB_TWO = 1.0 - RANDOM_FOUR_PROB
PROB_FOUR = RANDOM_FOUR_PROB


class Action(IntEnum):
    """The four move directions, with the same integer codes as the reference."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def label(self) -> str:
        """Lower-case name used by the HTTP API and the frontend (``"up"`` ...)."""
        return self.name.lower()

    @classmethod
    def from_label(cls, value: "Action | int | str") -> "Action":
        """Coerce a label, integer code or ``Action`` into an ``Action``."""
        return _coerce_action(value)


ACTION_NAMES: tuple[str, ...] = ("up", "right", "down", "left")
"""Labels indexed by ``Action`` value."""

_NAME_TO_ACTION: dict[str, Action] = {action.label: action for action in Action}
_ACTION_ORDER: tuple[Action, ...] = (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT)


def _coerce_action(value: "Action | int | str") -> Action:
    """Convert ``Action`` / integer code / direction label to ``Action``.

    Raises ``ValueError`` for anything that is not one of the four directions.
    """
    if isinstance(value, Action):
        return value
    if isinstance(value, bool):  # bool is an int subclass; reject explicitly
        raise ValueError(f"Invalid action: {value!r}")
    if isinstance(value, int):
        try:
            return Action(value)
        except ValueError as exc:
            raise ValueError(f"Invalid action: {value!r}") from exc
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _NAME_TO_ACTION:
            return _NAME_TO_ACTION[key]
        raise ValueError(f"Invalid action: {value!r}")
    raise ValueError(f"Invalid action: {value!r}")


def action_to_name(action: "Action | int | str") -> str:
    """Return the canonical lower-case label of ``action``."""
    return _coerce_action(action).label


def action_from_name(name: "Action | int | str") -> Action:
    """Return the ``Action`` for a label (``"up"``, ``"right"`` ...)."""
    return _coerce_action(name)


# --------------------------------------------------------------------------- #
# Line geometry
# --------------------------------------------------------------------------- #

# For each direction, the four lines (rows or columns) each listed from the edge
# the tiles slide towards outwards.  Sliding a line towards its first element is
# therefore the single primitive used by every direction.
_Lines = tuple[tuple[tuple[int, int], ...], ...]


def _build_lines() -> dict[Action, _Lines]:
    n = BOARD_SIZE
    left = tuple(tuple((r, c) for c in range(n)) for r in range(n))
    right = tuple(tuple((r, c) for c in range(n - 1, -1, -1)) for r in range(n))
    up = tuple(tuple((r, c) for r in range(n)) for c in range(n))
    down = tuple(tuple((r, c) for r in range(n - 1, -1, -1)) for c in range(n))
    return {Action.LEFT: left, Action.RIGHT: right, Action.UP: up, Action.DOWN: down}


_LINES: dict[Action, _Lines] = _build_lines()


# --------------------------------------------------------------------------- #
# Grid helpers
# --------------------------------------------------------------------------- #

def _validate_grid(grid: Any, *, source: str = "grid") -> list[list[int]]:
    """Validate and copy a 4x4 grid of tile values (0 or powers of two)."""
    try:
        rows = list(grid)
    except TypeError as exc:
        raise ValueError(f"{source} must be a 4x4 sequence of integers") from exc
    if len(rows) != BOARD_SIZE:
        raise ValueError(
            f"{source} must have {BOARD_SIZE} rows, got {len(rows)}"
        )
    out: list[list[int]] = []
    for r, row in enumerate(rows):
        try:
            values = list(row)
        except TypeError as exc:
            raise ValueError(f"{source}[{r}] must be a sequence of integers") from exc
        if len(values) != BOARD_SIZE:
            raise ValueError(
                f"{source}[{r}] must have {BOARD_SIZE} columns, got {len(values)}"
            )
        clean_row: list[int] = []
        for c, value in enumerate(values):
            if isinstance(value, bool):
                raise ValueError(f"{source}[{r}][{c}] must be an integer, got bool")
            try:
                iv = _as_index(value)
            except TypeError as exc:
                raise ValueError(
                    f"{source}[{r}][{c}] must be an integer tile value, got {value!r}"
                ) from exc
            if iv < 0:
                raise ValueError(f"{source}[{r}][{c}] must be >= 0, got {iv}")
            if iv and (iv < 2 or (iv & (iv - 1))):
                raise ValueError(
                    f"{source}[{r}][{c}] must be 0 or a power of two, got {iv}"
                )
            clean_row.append(iv)
        out.append(clean_row)
    return out


def _validate_exponents(exp_grid: Any, *, source: str = "exp_grid") -> list[list[int]]:
    """Validate and copy a 4x4 grid of exponents (0 = empty, k >= 1 -> 2**k)."""
    try:
        rows = list(exp_grid)
    except TypeError as exc:
        raise ValueError(f"{source} must be a 4x4 sequence of exponents") from exc
    if len(rows) != BOARD_SIZE:
        raise ValueError(f"{source} must have {BOARD_SIZE} rows, got {len(rows)}")
    out: list[list[int]] = []
    for r, row in enumerate(rows):
        try:
            values = list(row)
        except TypeError as exc:
            raise ValueError(f"{source}[{r}] must be a sequence of exponents") from exc
        if len(values) != BOARD_SIZE:
            raise ValueError(
                f"{source}[{r}] must have {BOARD_SIZE} columns, got {len(values)}"
            )
        clean_row: list[int] = []
        for c, value in enumerate(values):
            if isinstance(value, bool):
                raise ValueError(f"{source}[{r}][{c}] must be an integer, got bool")
            try:
                iv = _as_index(value)
            except TypeError as exc:
                raise ValueError(
                    f"{source}[{r}][{c}] must be an integer exponent, got {value!r}"
                ) from exc
            if iv < 0:
                raise ValueError(f"{source}[{r}][{c}] must be >= 0, got {iv}")
            clean_row.append(iv)
        out.append(clean_row)
    return out


def _slide_line_values(values: Sequence[int]) -> tuple[list[int], int]:
    """Slide+merge one edge-ordered line; return (new values, reward)."""
    nz = [v for v in values if v]
    out: list[int] = []
    reward = 0
    i = 0
    n = len(nz)
    while i < n:
        if i + 1 < n and nz[i] == nz[i + 1]:
            merged = nz[i] << 1
            reward += merged
            out.append(merged)
            i += 2
        else:
            out.append(nz[i])
            i += 1
    return out, reward


def _slide_values(grid: list[list[int]], action: Action) -> tuple[list[list[int]], int]:
    """Fast afterstate computation: slide the whole board, return (new grid, reward)."""
    new_grid = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    reward = 0
    for line in _LINES[action]:
        nz = [grid[r][c] for r, c in line if grid[r][c]]
        out_idx = 0
        i = 0
        count = len(nz)
        while i < count:
            r, c = line[out_idx]
            if i + 1 < count and nz[i] == nz[i + 1]:
                merged = nz[i] << 1
                reward += merged
                new_grid[r][c] = merged
                i += 2
            else:
                new_grid[r][c] = nz[i]
                i += 1
            out_idx += 1
    return new_grid, reward


def _line_can_move(values: Sequence[int]) -> bool:
    """Whether a line (edge-ordered) changes when slid towards its first cell."""
    nz = [v for v in values if v]
    if not nz:
        return False
    # Any leading gap means tiles can slide; otherwise only equal neighbours merge.
    if list(values[: len(nz)]) != nz:
        return True
    return any(nz[i] == nz[i + 1] for i in range(len(nz) - 1))


# --------------------------------------------------------------------------- #
# Board (value object)
# --------------------------------------------------------------------------- #


class Board:
    """Immutable-by-convention 4x4 board of tile values (0 or powers of two).

    ``grid`` is exposed as a plain 4x4 list for fast read access (RL feature
    extraction).  Treat it as read-only: every operation that changes the board
    returns a new ``Board`` and never mutates ``self``.
    """

    __slots__ = ("grid",)

    def __init__(self, grid: Sequence[Sequence[int]] | None = None) -> None:
        if grid is None:
            self.grid: list[list[int]] = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        else:
            self.grid = _validate_grid(grid)

    # -- construction helpers ------------------------------------------------ #

    @classmethod
    def _unchecked(cls, grid: list[list[int]]) -> "Board":
        """Internal fast constructor for grids already known to be valid."""
        board = cls.__new__(cls)
        board.grid = grid
        return board

    @classmethod
    def from_exponents(cls, exp_grid: Sequence[Sequence[int]]) -> "Board":
        """Build a board from a 4x4 exponent grid (0 = empty, k = 2**k)."""
        exps = _validate_exponents(exp_grid)
        grid = [[0 if e == 0 else (1 << e) for e in row] for row in exps]
        return cls._unchecked(grid)

    @classmethod
    def from_flat(cls, values: Sequence[int]) -> "Board":
        """Build a board from 16 row-major tile values."""
        flat = list(values)
        if len(flat) != BOARD_SIZE * BOARD_SIZE:
            raise ValueError(f"Expected {BOARD_SIZE * BOARD_SIZE} values, got {len(flat)}")
        return cls([flat[i * BOARD_SIZE : (i + 1) * BOARD_SIZE] for i in range(BOARD_SIZE)])

    # -- conversions --------------------------------------------------------- #

    def copy(self) -> "Board":
        """Return an independent copy of this board."""
        return Board._unchecked([row[:] for row in self.grid])

    def to_exponents(self) -> list[list[int]]:
        """Return a 4x4 grid of exponents (0 = empty, k for 2**k)."""
        return [[0 if v == 0 else v.bit_length() - 1 for v in row] for row in self.grid]

    def flatten(self) -> tuple[int, ...]:
        """Return the 16 tile values in row-major order."""
        return tuple(v for row in self.grid for v in row)

    # -- queries ------------------------------------------------------------- #

    def empty_cells(self) -> list[tuple[int, int]]:
        """Return ``(row, col)`` of every empty cell, in row-major order."""
        return [
            (r, c)
            for r in range(BOARD_SIZE)
            for c in range(BOARD_SIZE)
            if self.grid[r][c] == 0
        ]

    def empty_count(self) -> int:
        """Number of empty cells."""
        return sum(1 for row in self.grid for v in row if v == 0)

    def max_tile(self) -> int:
        """Largest tile value on the board (0 for an empty board)."""
        best = 0
        for row in self.grid:
            for v in row:
                if v > best:
                    best = v
        return best

    def is_terminal(self) -> bool:
        """True when the board is full and no adjacent equal tiles can merge."""
        grid = self.grid
        for r in range(BOARD_SIZE):
            row = grid[r]
            for c in range(BOARD_SIZE):
                value = row[c]
                if value == 0:
                    return False
                if c + 1 < BOARD_SIZE and row[c + 1] == value:
                    return False
                if r + 1 < BOARD_SIZE and grid[r + 1][c] == value:
                    return False
        return True

    def legal_actions(self) -> list[Action]:
        """Return every direction that changes the board, in enum order."""
        grid = self.grid
        actions: list[Action] = []
        for action in _ACTION_ORDER:
            for line in _LINES[action]:
                if _line_can_move([grid[r][c] for r, c in line]):
                    actions.append(action)
                    break
        return actions

    # -- transitions --------------------------------------------------------- #

    def afterstate(self, action: "Action | int | str") -> tuple["Board", int]:
        """Deterministically slide+merge ``action``; return ``(new Board, reward)``.

        Pure: ``self`` is never modified.  The returned board contains no random
        tile.  A direction that does not change the board yields an equal copy and
        reward 0.
        """
        act = _coerce_action(action)
        new_grid, reward = _slide_values(self.grid, act)
        return Board._unchecked(new_grid), reward

    def possible_next_states(self) -> list[tuple[float, "Board"]]:
        """All states reachable by spawning one random tile on this afterstate."""
        return possible_next_states(self)

    # -- dunder -------------------------------------------------------------- #

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Board):
            return NotImplemented
        return self.grid == other.grid

    def __hash__(self) -> int:
        return hash(tuple(self.flatten()))

    def __repr__(self) -> str:
        return f"Board({self.grid!r})"

    def __str__(self) -> str:
        width = max(4, max((len(str(v)) for v in self.flatten()), default=1))
        lines = [" ".join(f"{v:>{width}}" for v in row) for row in self.grid]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Probability model
# --------------------------------------------------------------------------- #


def possible_next_states(
    afterstate: "Board | Sequence[Sequence[int]]",
) -> list[tuple[float, Board]]:
    """Enumerate the random-tile outcomes of an afterstate board.

    For an afterstate with ``e`` empty cells, returns ``2 * e`` pairs
    ``(probability, Board)``: every empty cell (row-major) receives a 2 with
    probability ``0.9 / e`` and a 4 with probability ``0.1 / e``.  Returns an
    empty list when the board is full.
    """
    if isinstance(afterstate, Board):
        grid = afterstate.grid
    else:
        grid = _validate_grid(afterstate, source="afterstate")
    empties = [
        (r, c)
        for r in range(BOARD_SIZE)
        for c in range(BOARD_SIZE)
        if grid[r][c] == 0
    ]
    count = len(empties)
    if count == 0:
        return []
    prob_two = PROB_TWO / count
    prob_four = PROB_FOUR / count
    states: list[tuple[float, Board]] = []
    for r, c in empties:
        grid_two = [row[:] for row in grid]
        grid_two[r][c] = 2
        states.append((prob_two, Board._unchecked(grid_two)))
        grid_four = [row[:] for row in grid]
        grid_four[r][c] = 4
        states.append((prob_four, Board._unchecked(grid_four)))
    return states


# --------------------------------------------------------------------------- #
# Move outcome value objects (rich transitions for the UI)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class TileTransition:
    """Where one pre-move tile ended up during a move.

    Every tile on the board before the move has exactly one ``TileTransition``.
    ``merged`` tiles slide to the target cell and disappear into a new tile whose
    id is ``merge_id``; unmerged tiles keep their identity and value.
    """

    tile_id: int
    value: int
    from_row: int
    from_col: int
    to_row: int
    to_col: int
    merged: bool
    moved: bool
    merge_id: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_id": self.tile_id,
            "value": self.value,
            "from": [self.from_row, self.from_col],
            "to": [self.to_row, self.to_col],
            "moved": self.moved,
            "merged": self.merged,
            "merge_id": self.merge_id,
        }


@dataclass(frozen=True, slots=True)
class MergeEvent:
    """A newly created merged tile and the two tiles that formed it."""

    tile_id: int
    value: int
    row: int
    col: int
    source_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_id": self.tile_id,
            "value": self.value,
            "row": self.row,
            "col": self.col,
            "source_ids": list(self.source_ids),
        }


@dataclass(frozen=True, slots=True)
class NewTile:
    """The random tile spawned after a successful move."""

    tile_id: int
    value: int
    row: int
    col: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_id": self.tile_id,
            "value": self.value,
            "row": self.row,
            "col": self.col,
        }


@dataclass(frozen=True, slots=True)
class MoveOutcome:
    """Result of applying one ``Game2048.move`` call.

    ``board`` is the new board after the move (including the spawned tile) and is
    never a mutated alias of a previous board.  For an illegal/no-op move,
    ``moved`` is False, ``reward`` is 0, ``transitions``/``merges`` are empty and
    ``new_tile`` is None; no RNG state was consumed.
    """

    action: Action
    moved: bool
    reward: int
    score: int
    moves: int
    board: Board
    transitions: tuple[TileTransition, ...]
    merges: tuple[MergeEvent, ...]
    new_tile: NewTile | None
    won: bool
    won_now: bool
    over: bool
    max_tile: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (used by the HTTP server)."""
        return {
            "action": self.action.label,
            "moved": self.moved,
            "reward": self.reward,
            "score": self.score,
            "moves": self.moves,
            "won": self.won,
            "won_now": self.won_now,
            "over": self.over,
            "max_tile": self.max_tile,
            "new_tile": self.new_tile.to_dict() if self.new_tile is not None else None,
            "transitions": [t.to_dict() for t in self.transitions],
            "merges": [m.to_dict() for m in self.merges],
        }


# --------------------------------------------------------------------------- #
# Tracing slide engine (tile identities + transitions)
# --------------------------------------------------------------------------- #


def _slide_with_trace(
    grid: list[list[int]],
    action: Action,
    tile_ids: list[list[int]],
    alloc_id: Callable[[], int],
) -> tuple[
    list[list[int]],
    list[list[int]],
    int,
    list[TileTransition],
    list[MergeEvent],
]:
    """Slide+merge while tracking tile identities and per-tile transitions."""
    new_grid = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    new_ids = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    reward = 0
    transitions: list[TileTransition] = []
    merges: list[MergeEvent] = []
    for line in _LINES[action]:
        tiles: list[tuple[int, int, int, int]] = []
        for r, c in line:
            value = grid[r][c]
            if value:
                tiles.append((r, c, value, tile_ids[r][c]))
        out_idx = 0
        i = 0
        count = len(tiles)
        while i < count:
            r1, c1, v1, id1 = tiles[i]
            tr, tc = line[out_idx]
            if i + 1 < count and tiles[i + 1][2] == v1:
                r2, c2, v2, id2 = tiles[i + 1]
                merged_value = v1 << 1
                merged_id = alloc_id()
                reward += merged_value
                new_grid[tr][tc] = merged_value
                new_ids[tr][tc] = merged_id
                transitions.append(
                    TileTransition(
                        tile_id=id1,
                        value=v1,
                        from_row=r1,
                        from_col=c1,
                        to_row=tr,
                        to_col=tc,
                        merged=True,
                        moved=(r1, c1) != (tr, tc),
                        merge_id=merged_id,
                    )
                )
                transitions.append(
                    TileTransition(
                        tile_id=id2,
                        value=v2,
                        from_row=r2,
                        from_col=c2,
                        to_row=tr,
                        to_col=tc,
                        merged=True,
                        moved=(r2, c2) != (tr, tc),
                        merge_id=merged_id,
                    )
                )
                merges.append(
                    MergeEvent(
                        tile_id=merged_id,
                        value=merged_value,
                        row=tr,
                        col=tc,
                        source_ids=(id1, id2),
                    )
                )
                i += 2
            else:
                new_grid[tr][tc] = v1
                new_ids[tr][tc] = id1
                transitions.append(
                    TileTransition(
                        tile_id=id1,
                        value=v1,
                        from_row=r1,
                        from_col=c1,
                        to_row=tr,
                        to_col=tc,
                        merged=False,
                        moved=(r1, c1) != (tr, tc),
                        merge_id=None,
                    )
                )
                i += 1
            out_idx += 1
    return new_grid, new_ids, reward, transitions, merges


# --------------------------------------------------------------------------- #
# Game2048
# --------------------------------------------------------------------------- #


class Game2048:
    """A single playable 2048 game (board + score + RNG + tile identities).

    Parameters
    ----------
    seed:
        Optional seed for the private ``random.Random``.  With a seed the entire
        game (initial tiles, every spawned tile) is fully deterministic.

    RNG semantics
    -------------
    * ``Game2048(seed=k)`` / ``reset(seed=k)``: reseed a fresh ``Random(k)`` and
      start a new game - identical results every time.
    * ``reset(seed=None)``: start a new game while *continuing* the current RNG
      stream (so repeated resets differ, and a seeded game stays reproducible).
    """

    def __init__(self, seed: Any = None) -> None:
        self.seed: Any = seed
        self.rng: random.Random = random.Random(None)
        self.board: Board = Board()
        self.score: int = 0
        self.moves: int = 0
        self.won: bool = False
        self.over: bool = False
        self.tile_ids: list[list[int]] = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self._next_tile_id: int = 1
        self.reset(seed)

    # -- lifecycle ----------------------------------------------------------- #

    def reset(self, seed: Any = None) -> "Game2048":
        """Start a new game and return ``self``.

        ``seed`` (re)seeds the RNG; ``None`` keeps using the current RNG stream.
        """
        if seed is not None:
            self.seed = seed
            self.rng = random.Random(seed)
        elif not hasattr(self, "rng"):  # defensive; __init__ always sets it
            self.seed = None
            self.rng = random.Random(None)
        self.board = Board()
        self.tile_ids = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self._next_tile_id = 1
        self.score = 0
        self.moves = 0
        self.won = False
        self.over = False
        for _ in range(NUM_INITIAL_TILES):
            self._spawn_random_tile()
        self.won = self.board.max_tile() >= WIN_TILE
        self.over = self.board.is_terminal()
        return self

    @classmethod
    def from_board(
        cls,
        board: "Board | Sequence[Sequence[int]]",
        *,
        score: int = 0,
        moves: int = 0,
        won: bool | None = None,
        seed: Any = None,
    ) -> "Game2048":
        """Create a game from an arbitrary board (tests, demos, resuming).

        Tile identities are assigned row-major; ``over`` is derived from the board
        and ``won`` defaults to whether a 2048 tile is already present.  The next
        spawned tile uses ``seed`` (a fresh ``random.Random(seed)``).
        """
        game = cls.__new__(cls)
        game.seed = seed
        game.rng = random.Random(seed)
        game.board = board.copy() if isinstance(board, Board) else Board(board)
        game.tile_ids = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        next_id = 1
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if game.board.grid[r][c]:
                    game.tile_ids[r][c] = next_id
                    next_id += 1
        game._next_tile_id = next_id
        game.score = int(score)
        game.moves = int(moves)
        game.won = (
            game.board.max_tile() >= WIN_TILE if won is None else bool(won)
        )
        game.over = game.board.is_terminal()
        return game

    def copy(self) -> "Game2048":
        """Return an independent deep copy (including RNG state and tile ids)."""
        clone = Game2048.__new__(Game2048)
        clone.seed = self.seed
        clone.rng = random.Random()
        clone.rng.setstate(self.rng.getstate())
        clone.board = self.board.copy()
        clone.tile_ids = [row[:] for row in self.tile_ids]
        clone._next_tile_id = self._next_tile_id
        clone.score = self.score
        clone.moves = self.moves
        clone.won = self.won
        clone.over = self.over
        return clone

    # -- state queries ------------------------------------------------------- #

    def legal_actions(self) -> list[Action]:
        """Directions that change the current board, in enum order."""
        return self.board.legal_actions()

    def is_terminal(self) -> bool:
        """Whether the game is over (no legal moves remain)."""
        return self.over

    def empty_cells(self) -> list[tuple[int, int]]:
        """Empty cells of the current board, in row-major order."""
        return self.board.empty_cells()

    def max_tile(self) -> int:
        """Largest tile currently on the board."""
        return self.board.max_tile()

    def afterstate(self, action: "Action | int | str") -> tuple[Board, int]:
        """Convenience wrapper for ``self.board.afterstate(action)``."""
        return self.board.afterstate(action)

    def possible_next_states(
        self, afterstate_board: "Board | Sequence[Sequence[int]]"
    ) -> list[tuple[float, Board]]:
        """All random-tile successors of ``afterstate_board`` (see module function)."""
        return possible_next_states(afterstate_board)

    # -- random tile spawning ------------------------------------------------ #

    def _alloc_tile_id(self) -> int:
        tile_id = self._next_tile_id
        self._next_tile_id += 1
        return tile_id

    def _spawn_random_tile(self) -> NewTile | None:
        """Place one random tile (2 with p=0.9, 4 with p=0.1) in a random empty cell."""
        empties = self.board.empty_cells()
        if not empties:
            return None
        row, col = empties[self.rng.randrange(len(empties))]
        value = 4 if self.rng.random() < RANDOM_FOUR_PROB else 2
        tile_id = self._alloc_tile_id()
        self.board.grid[row][col] = value
        self.tile_ids[row][col] = tile_id
        return NewTile(tile_id=tile_id, value=value, row=row, col=col)

    # -- moves --------------------------------------------------------------- #

    def move(self, action: "Action | int | str") -> MoveOutcome:
        """Apply ``action``, spawn a random tile when the board changed, return outcome.

        The returned ``MoveOutcome`` carries the new board plus full transition
        information for the UI.  A move that does not change the board (or any
        move in a finished game) is a no-op: no RNG is consumed, ``moves`` and
        ``score`` are unchanged and ``moved`` is False.
        """
        act = _coerce_action(action)
        if self.over:
            return self._noop_outcome(act)
        prev_won = self.won
        new_grid, new_ids, reward, transitions, merges = _slide_with_trace(
            self.board.grid, act, self.tile_ids, self._alloc_tile_id
        )
        if new_grid == self.board.grid:
            # No tile moved and no merge happened.  (Merges always change the grid,
            # so no tile ids were allocated on this path.)
            return self._noop_outcome(act)
        self.board = Board._unchecked(new_grid)
        self.tile_ids = new_ids
        self.score += reward
        self.moves += 1
        new_tile = self._spawn_random_tile()
        max_tile = self.board.max_tile()
        self.won = self.won or max_tile >= WIN_TILE
        won_now = self.won and not prev_won
        self.over = self.board.is_terminal()
        return MoveOutcome(
            action=act,
            moved=True,
            reward=reward,
            score=self.score,
            moves=self.moves,
            board=self.board,
            transitions=tuple(transitions),
            merges=tuple(merges),
            new_tile=new_tile,
            won=self.won,
            won_now=won_now,
            over=self.over,
            max_tile=max_tile,
        )

    def _noop_outcome(self, action: Action) -> MoveOutcome:
        """Outcome for an illegal/no-op move: nothing changes."""
        return MoveOutcome(
            action=action,
            moved=False,
            reward=0,
            score=self.score,
            moves=self.moves,
            board=self.board,
            transitions=(),
            merges=(),
            new_tile=None,
            won=self.won,
            won_now=False,
            over=self.over,
            max_tile=self.board.max_tile(),
        )

    # -- serialisation ------------------------------------------------------- #

    def snapshot(self) -> dict[str, Any]:
        """JSON-friendly snapshot of the complete game state for the web UI."""
        return {
            "board": [row[:] for row in self.board.grid],
            "tile_ids": [row[:] for row in self.tile_ids],
            "score": self.score,
            "moves": self.moves,
            "won": self.won,
            "over": self.over,
            "max_tile": self.board.max_tile(),
            "legal_actions": [a.label for a in self.board.legal_actions()],
            "next_tile_id": self._next_tile_id,
            "seed": self.seed,
        }

    # -- dunder -------------------------------------------------------------- #

    def __repr__(self) -> str:
        return (
            f"Game2048(score={self.score}, moves={self.moves}, "
            f"max_tile={self.board.max_tile()}, won={self.won}, over={self.over})"
        )


if __name__ == "__main__":  # tiny interactive smoke test: python -m GAME.game2048
    demo = Game2048(seed=2048)
    print(demo.snapshot())
    for step in range(5):
        for candidate in demo.legal_actions():
            result = demo.move(candidate)
            if result.moved:
                print(f"--- move {step + 1}: {candidate.label} reward={result.reward}")
                print(demo.board)
                break
