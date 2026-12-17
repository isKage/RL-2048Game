"""Agent abstraction, episode outcomes and the generic greedy rollout loop.

Every agent (random baseline, n-tuple greedy agent, TD learners) implements
:meth:`Agent.choose_action` and may expose :meth:`Agent.action_values`.  The
base class provides :meth:`Agent.play_episode`, a canonical greedy rollout used
for evaluation; learners override it to add the per-move TD update.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from src.reproduce import config
from src.common.envs.base import Environment

#: Keys recorded per step when ``record=True``.
STEP_RECORD_KEYS: tuple[str, ...] = (
    "state",
    "action",
    "action_name",
    "action_index",
    "reward",
    "score",
    "moved",
    "afterstate",
    "next_state",
)


@dataclass
class EpisodeOutcome:
    """Result of playing one complete 2048 episode.

    Attributes
    ----------
    score:
        Total points (sum of merge rewards) collected during the episode.
    max_tile:
        Largest tile value that appeared on the board.
    moves:
        Number of actions taken.
    won:
        True when a 2048 tile was reached (latched; the game continues afterwards).
    max_exponent:
        ``log2(max_tile)`` (0 when no tile is present), i.e. the exponent of the
        largest tile.
    steps:
        Optional per-move record (list of dictionaries with keys
        :data:`STEP_RECORD_KEYS`) when ``record=True``; otherwise ``None``.
    agent_name:
        Name of the agent that played the episode.
    """

    score: int
    max_tile: int
    moves: int
    won: bool
    max_exponent: int
    steps: list[dict[str, Any]] | None = None
    agent_name: str = ""

    @property
    def win(self) -> bool:
        """Alias of :attr:`won` (win = a 2048 tile was reached)."""
        return self.won

    @property
    def episode(self) -> list[dict[str, Any]] | None:
        """Alias of :attr:`steps`: the recorded episode, if any."""
        return self.steps

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary (the full step record is included when present)."""
        data: dict[str, Any] = {
            "agent_name": self.agent_name,
            "score": self.score,
            "max_tile": self.max_tile,
            "max_exponent": self.max_exponent,
            "moves": self.moves,
            "won": self.won,
        }
        if self.steps is not None:
            data["steps"] = [dict(step) for step in self.steps]
        return data


def tile_exponent(tile: int) -> int:
    """Return ``log2(tile)`` for a tile value (0 or a power of two; 0 -> 0)."""
    tile = int(tile)
    if tile <= 0:
        return 0
    return tile.bit_length() - 1


def action_sort_key(action: Any) -> tuple[int, int]:
    """Sort key putting actions in canonical order ``[UP, RIGHT, DOWN, LEFT]``.

    ``GAME``'s ``Action`` is an ``IntEnum`` with ``UP=0, RIGHT=1, DOWN=2,
    LEFT=3``; integer-convertible actions are therefore ordered by value.
    Non-integer actions keep their relative (insertion) order after the
    integer ones, which lets deterministic mock environments use any action
    objects while relying on ``legal_actions()`` order for tie-breaks.
    """
    try:
        return (0, int(action))
    except (TypeError, ValueError):
        return (1, 0)


def greedy_action(action_values: Mapping[Any, float]) -> Any:
    """Return the greedy action with a strict ``>`` tie-break.

    Actions are examined in canonical order ``[UP, RIGHT, DOWN, LEFT]``; the
    first action attaining the maximum value wins (a later action must be
    *strictly* better to replace it), matching DEV_SPEC and the Java reference.
    Raises :class:`ValueError` when there are no actions to choose from.
    """
    if not action_values:
        raise ValueError("no legal actions available (game is over)")
    best_action: Any = None
    best_value = float("-inf")
    for action, value in sorted(action_values.items(), key=lambda item: action_sort_key(item[0])):
        candidate = float(value)
        if best_action is None or candidate > best_value:
            best_action = action
            best_value = candidate
    return best_action


def _outcome_won(outcome: Any) -> bool:
    """Read the latched win flag from a step outcome (``win`` or ``won``)."""
    for attribute in ("win", "won"):
        if hasattr(outcome, attribute):
            return bool(getattr(outcome, attribute))
    return False


def _grid_list(exponents: Any) -> list[list[int]]:
    """Convert an exponent grid (numpy array, nested list, or Board) to plain lists."""
    if hasattr(exponents, "to_exponents"):
        exponents = exponents.to_exponents()
    return np.asarray(exponents, dtype=int).tolist()


def _step_record(
    state: Any,
    action: Any,
    reward: int,
    score: int,
    moved: bool,
    afterstate: Any,
    next_state: Any,
) -> dict[str, Any]:
    """Build one entry of the optional per-step episode record."""
    try:
        action_index: int | None = int(action)
    except (TypeError, ValueError):
        action_index = None
    return {
        "state": _grid_list(state),
        "action": action,
        "action_name": str(getattr(action, "name", action)),
        "action_index": action_index,
        "reward": int(reward),
        "score": int(score),
        "moved": bool(moved),
        "afterstate": _grid_list(afterstate) if afterstate is not None else None,
        "next_state": _grid_list(next_state),
    }


class Agent(ABC):
    """Abstract base class for 2048 agents.

    Subclasses implement :meth:`choose_action` (greedy action selection from the
    current state, never mutating the environment) and may implement
    :meth:`action_values` for diagnostics/inspection.
    """

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("agent name must be a non-empty string")
        self.name = name

    @abstractmethod
    def choose_action(self, env: Environment) -> Any:
        """Return the action to play in the current state of ``env``."""

    def action_values(self, env: Environment) -> dict[Any, float]:
        """Estimated value of every legal action in canonical action order.

        Optional: agents without a value function raise :class:`NotImplementedError`.
        """
        raise NotImplementedError(f"{type(self).__name__} does not expose action values")

    def act(self, env: Environment) -> Any:
        """Alias of :meth:`choose_action`."""
        return self.choose_action(env)

    def play_episode(
        self,
        env: Environment,
        learn: bool = False,
        record: bool = False,
        seed: int | None = None,
        reset: bool = True,
    ) -> EpisodeOutcome:
        """Play one full game in ``env``.

        Parameters
        ----------
        env:
            Environment (or read-only view) exposing the 2048 interface.
        learn:
            When True, the agent updates its value function after each move.
            Plain agents do not support learning and raise
            :class:`NotImplementedError`; the TD learners override this method.
        record:
            When True, attach a per-step record to the returned
            :class:`EpisodeOutcome` (see :data:`STEP_RECORD_KEYS`).
        seed:
            When given, reseed the environment before playing so the episode is
            reproducible.  When ``None`` the environment's RNG stream continues.
        reset:
            When False, skip the reset and play from the environment's current
            state (used by :func:`src.reproduce.utils.evaluation.play_one_game`).
        """
        if learn:
            raise NotImplementedError(f"{type(self).__name__} does not support learning")
        return run_episode(self, env, record=record, seed=seed, reset=reset)


def run_episode(
    agent: Agent,
    env: Environment,
    record: bool = False,
    seed: int | None = None,
    reset: bool = True,
) -> EpisodeOutcome:
    """Play one greedy episode with ``agent`` and return its :class:`EpisodeOutcome`.

    This is the canonical non-learning rollout: reset (optionally seeded), then
    repeatedly choose the agent's action and apply it until the game is over.
    The score is the sum of move rewards; ``won`` latches when a 2048 tile is
    reached (``max_tile >= config.WIN_TILE``).
    """
    if reset:
        if seed is not None:
            env.reset(seed=seed)
        else:
            env.reset()
    steps: list[dict[str, Any]] | None = [] if record else None
    score = 0
    moves = 0
    won = False
    max_tile = 0
    while not env.is_terminal():
        legal = env.legal_actions()
        if not legal:
            break
        state_before = env.state() if record else None
        action = agent.choose_action(env)
        afterstate = env.afterstate(action)[0] if record else None
        outcome = env.step(action)
        reward = int(getattr(outcome, "reward", 0))
        moved = bool(getattr(outcome, "moved", True))
        score += reward
        moves += 1
        max_tile = max(max_tile, int(getattr(outcome, "max_tile", 0)), int(env.max_tile()))
        won = won or _outcome_won(outcome)
        if steps is not None:
            steps.append(
                _step_record(
                    state=state_before,
                    action=action,
                    reward=reward,
                    score=score,
                    moved=moved,
                    afterstate=afterstate,
                    next_state=env.state(),
                )
            )
    if max_tile <= 0:
        max_tile = int(env.max_tile())
    won = won or max_tile >= config.WIN_TILE
    return EpisodeOutcome(
        score=score,
        max_tile=max_tile,
        moves=moves,
        won=won,
        max_exponent=tile_exponent(max_tile),
        steps=steps,
        agent_name=str(getattr(agent, "name", type(agent).__name__)),
    )


__all__ = [
    "Agent",
    "EpisodeOutcome",
    "STEP_RECORD_KEYS",
    "action_sort_key",
    "greedy_action",
    "run_episode",
    "tile_exponent",
]
