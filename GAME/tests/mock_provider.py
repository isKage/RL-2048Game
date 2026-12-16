"""Deterministic heuristic PolicyProvider used for GAME/ server + UI tests and demos.

NOT part of the RL project: the real Q-learning / TD-state / TD-afterstate models
live in ``src/`` and are injected through the same duck-typed provider protocol.
This mock exists so the standalone GAME/ package (and the UI screenshots) can
exercise auto-play without importing ``src/``.

Run a demo auto-play server::

    python GAME/tests/mock_provider.py --port 8765 --seed 42

Model metadata below is illustrative demo data for the UI (the real provider
supplies the actual metrics).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from GAME.game2048 import Action, Board, Game2048, possible_next_states  # noqa: E402
from GAME.server import run_server  # noqa: E402

# Snake weight matrix (classic 2048 evaluation): keeps the largest tile cornered.
_SNAKE = (
    (65536.0, 32768.0, 16384.0, 8192.0),
    (512.0, 1024.0, 2048.0, 4096.0),
    (256.0, 128.0, 64.0, 32.0),
    (2.0, 4.0, 8.0, 16.0),
)


def _snake_value(grid: Sequence[Sequence[int]]) -> float:
    """Best snake-chain score over the 8 dihedral orientations of the board."""
    n = 4
    best = 0.0
    # Four rotations, and each with a vertical flip -> 8 symmetric layouts.
    layouts = []
    g = [list(row) for row in grid]
    for _ in range(4):
        layouts.append(g)
        layouts.append(g[::-1])
        g = [[g[n - 1 - c][r] for c in range(n)] for r in range(n)]
    for layout in layouts:
        total = 0.0
        for r in range(n):
            row = layout[r]
            weights = _SNAKE[r]
            for c in range(n):
                total += row[c] * weights[c]
        if total > best:
            best = total
    return best


def _empty_cells(grid: Sequence[Sequence[int]]) -> int:
    return sum(1 for row in grid for v in row if v == 0)


def _smoothness(grid: Sequence[Sequence[int]]) -> float:
    penalty = 0.0
    for r in range(4):
        for c in range(4):
            v = grid[r][c]
            if not v:
                continue
            if c + 1 < 4 and grid[r][c + 1]:
                penalty -= abs(v - grid[r][c + 1])
            if r + 1 < 4 and grid[r + 1][c]:
                penalty -= abs(v - grid[r + 1][c])
    return penalty


def _monotonicity(grid: Sequence[Sequence[int]]) -> float:
    """Penalise rows/columns that are not monotonic (both directions allowed)."""
    total = 0.0
    for r in range(4):
        inc = dec = 0.0
        for c in range(3):
            a, b = grid[r][c], grid[r][c + 1]
            if a > b:
                inc += a - b
            else:
                dec += b - a
        total -= min(inc, dec)
    for c in range(4):
        inc = dec = 0.0
        for r in range(3):
            a, b = grid[r][c], grid[r + 1][c]
            if a > b:
                inc += a - b
            else:
                dec += b - a
        total -= min(inc, dec)
    return total


def _corner_bonus(grid: Sequence[Sequence[int]]) -> float:
    corners = (grid[0][0], grid[0][3], grid[3][0], grid[3][3])
    return float(max(corners)) * 1.5


def _evaluate_afterstate(board: Board) -> float:
    """Static evaluation used by the state-value style models."""
    grid = board.grid
    return (
        _snake_value(grid) * 0.01
        + _empty_cells(grid) * 3.2
        + _smoothness(grid) * 0.08
        + _monotonicity(grid) * 0.12
        + _corner_bonus(grid) * 0.4
    )


def _expectimax_action(game: Game2048) -> Action:
    """1-ply expectimax over afterstates (strong demo player, reaches 2048+)."""
    legal = game.board.legal_actions()
    if not legal:
        raise ValueError("no legal actions available: the game is over")
    best_action = legal[0]
    best_score = float("-inf")
    for action in legal:
        afterstate, reward = game.board.afterstate(action)
        successors = possible_next_states(afterstate)
        expected = 0.0
        if successors:
            for prob, state in successors:
                expected += prob * _evaluate_afterstate(state)
        else:
            expected = _evaluate_afterstate(afterstate)
        score = expected + reward * 0.05
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


def _greedy_snake_action(game: Game2048) -> Action:
    """Greedy afterstate snake evaluation (fast; used for the middle model)."""
    legal = game.board.legal_actions()
    if not legal:
        raise ValueError("no legal actions available: the game is over")
    best_action = legal[0]
    best_score = float("-inf")
    for action in legal:
        afterstate, reward = game.board.afterstate(action)
        score = _snake_value(afterstate.grid) * 0.01 + reward * 0.2 + _empty_cells(afterstate.grid) * 1.5
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


def _greedy_corner_action(game: Game2048) -> Action:
    """Simple corner/empty greedy policy (weakest demo model, Q-learning card)."""
    legal = game.board.legal_actions()
    if not legal:
        raise ValueError("no legal actions available: the game is over")
    best_action = legal[0]
    best_score = float("-inf")
    for action in legal:
        afterstate, reward = game.board.afterstate(action)
        score = (
            reward * 0.5
            + _empty_cells(afterstate.grid) * 2.0
            + _corner_bonus(afterstate.grid)
            + _monotonicity(afterstate.grid) * 0.05
        )
        if score > best_score:
            best_score = score
            best_action = action
    return best_action


#: Illustrative demo metadata (the real RL provider supplies trained metrics).
DEMO_MODELS: list[dict[str, Any]] = [
    {
        "id": "q_learning",
        "name": "Q-Learning",
        "algorithm": "Q-learning",
        "trained_games": 500_000,
        "win_rate": 0.742,
        "mean_score": 11_812,
        "description": "Action-value network; demo policy: corner + empty greedy.",
    },
    {
        "id": "td_state",
        "name": "TD-State",
        "algorithm": "TD(0) state",
        "trained_games": 500_000,
        "win_rate": 0.869,
        "mean_score": 14_607,
        "description": "State-value network; demo policy: greedy snake afterstate.",
    },
    {
        "id": "td_afterstate",
        "name": "TD-Afterstate",
        "algorithm": "TD(0) afterstate",
        "trained_games": 500_000,
        "win_rate": 0.938,
        "mean_score": 18_374,
        "description": "Afterstate-value network; demo policy: 1-ply expectimax.",
    },
]


class MockPolicyProvider:
    """Duck-typed :class:`GAME.server.PolicyProvider` with three demo policies.

    Metadata/badges are demo values chosen to look plausible in the UI; this is
    NOT a trained RL agent.  The real provider is injected by ``main/play.py``.
    """

    def __init__(self, models: Sequence[dict[str, Any]] | None = None) -> None:
        self._models: list[dict[str, Any]] = [dict(m) for m in (models or DEMO_MODELS)]
        self._selected: str = self._models[0]["id"]
        self._policies = {
            "q_learning": _greedy_corner_action,
            "td_state": _greedy_snake_action,
            "td_afterstate": _expectimax_action,
        }
        self.calls: list[str] = []

    def list_models(self) -> list[dict[str, Any]]:
        return [dict(model) for model in self._models]

    def select_model(self, model_id: str) -> dict[str, Any]:
        for model in self._models:
            if model["id"] == model_id:
                self._selected = model_id
                return dict(model)
        raise KeyError(f"unknown model: {model_id!r}")

    def choose_action(self, game: Game2048) -> Action:
        if game.over:
            raise ValueError("no legal actions available: the game is over")
        self.calls.append(self._selected)
        policy = self._policies.get(self._selected)
        if policy is None:
            legal = game.board.legal_actions()
            if not legal:
                raise ValueError("no legal actions available: the game is over")
            return legal[0]
        return policy(game)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the GAME UI with the deterministic mock RL provider (demo/testing).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    provider = MockPolicyProvider()
    return run_server(
        provider=provider,
        host=args.host,
        port=args.port,
        open_browser=args.open_browser,
        seed=args.seed,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    raise SystemExit(main())
