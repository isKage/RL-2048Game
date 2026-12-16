"""GAME: standalone 2048 engine + glassmorphism web UI (isolated from ``src/``).

Importing this package has no side effects (it never starts a server or binds a
port).  The game core is always available directly; server helpers are loaded
lazily so ``import GAME`` stays cheap and stdlib-only.

Typical use::

    from GAME.game2048 import Action, Board, Game2048
    from GAME.server import create_app, run_server, PolicyProvider
"""

from __future__ import annotations

from .game2048 import (
    ACTION_NAMES,
    BOARD_SIZE,
    NUM_INITIAL_TILES,
    PROB_FOUR,
    PROB_TWO,
    RANDOM_FOUR_PROB,
    WIN_TILE,
    Action,
    Board,
    Game2048,
    MergeEvent,
    MoveOutcome,
    NewTile,
    TileTransition,
    action_from_name,
    action_to_name,
    possible_next_states,
)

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
    "ACTION_NAMES",
    "BOARD_SIZE",
    "WIN_TILE",
    "NUM_INITIAL_TILES",
    "RANDOM_FOUR_PROB",
    "PROB_TWO",
    "PROB_FOUR",
    # Lazily provided by GAME.server:
    "PolicyProvider",
    "GameApplication",
    "create_app",
    "run_server",
]

_SERVER_EXPORTS = frozenset({"PolicyProvider", "GameApplication", "create_app", "run_server"})


def __getattr__(name: str):
    """Lazily expose server symbols without importing HTTP code on ``import GAME``."""
    if name in _SERVER_EXPORTS:
        from . import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
