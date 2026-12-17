"""Evaluation metrics for 2048 agents (paper performance measures).

``win_rate`` is the fraction of games in which a 2048 tile was reached;
``mean_score`` (\"total score\" in the paper) is the mean final game score;
``std_score`` is the sample standard deviation of game scores; ``max_tile`` is
the largest tile seen across the evaluated games.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping


@dataclass
class EvalResult:
    """Aggregated result of evaluating one agent over ``num_games`` games.

    Attributes
    ----------
    win_rate:
        Fraction of games in which a 2048 tile was reached, in ``[0, 1]``.
    mean_score:
        Mean final game score (sum of merge rewards); the paper's "Total score".
    std_score:
        Sample standard deviation (``ddof=1``) of the game scores (0 for a
        single game).
    max_tile:
        Largest tile value observed across all evaluated games.
    num_games:
        Number of games evaluated.
    mean_moves:
        Mean number of moves per game.
    agent_name:
        Name of the evaluated agent.
    elapsed:
        Wall-clock time spent playing the evaluation games, in seconds.
    seed:
        Base seed used to derive the per-game seeds (``None`` if unknown).
    """

    win_rate: float
    mean_score: float
    std_score: float
    max_tile: int
    num_games: int
    mean_moves: float = 0.0
    agent_name: str = ""
    elapsed: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        self.win_rate = float(self.win_rate)
        self.mean_score = float(self.mean_score)
        self.std_score = float(self.std_score)
        self.max_tile = int(self.max_tile)
        self.num_games = int(self.num_games)
        self.mean_moves = float(self.mean_moves)
        self.agent_name = str(self.agent_name or "")
        self.elapsed = float(self.elapsed)
        self.seed = None if self.seed is None else int(self.seed)

    # -- derived views -----------------------------------------------------
    @property
    def win_rate_percent(self) -> float:
        """Winning rate in percent (``win_rate * 100``)."""
        return 100.0 * self.win_rate

    @property
    def total_score(self) -> float:
        """Alias of :attr:`mean_score` (the paper's "Total score" measure)."""
        return self.mean_score

    # -- construction ------------------------------------------------------
    @classmethod
    def from_outcomes(
        cls,
        outcomes: Iterable[Any],
        *,
        agent_name: str = "",
        elapsed: float = 0.0,
        seed: int | None = None,
    ) -> "EvalResult":
        """Summarise a sequence of :class:`~src.reproduce.agents.base.EpisodeOutcome` objects.

        ``win_rate`` counts outcomes with ``won`` (or ``win``) true;
        ``std_score`` uses the sample standard deviation (0 for one game);
        ``max_tile`` is the maximum over all games.
        """
        items = list(outcomes)
        if not items:
            raise ValueError("cannot build an EvalResult from zero outcomes")
        scores = [int(outcome.score) for outcome in items]
        moves = [int(getattr(outcome, "moves", 0)) for outcome in items]
        wins = 0
        for outcome in items:
            if hasattr(outcome, "won"):
                wins += 1 if bool(outcome.won) else 0
            elif hasattr(outcome, "win"):
                wins += 1 if bool(outcome.win) else 0
        count = len(items)
        return cls(
            win_rate=wins / count,
            mean_score=sum(scores) / count,
            std_score=statistics.stdev(scores) if count > 1 else 0.0,
            max_tile=max(int(getattr(outcome, "max_tile", 0)) for outcome in items),
            num_games=count,
            mean_moves=sum(moves) / count,
            agent_name=agent_name,
            elapsed=float(elapsed),
            seed=seed,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalResult":
        """Build an :class:`EvalResult` from a dictionary, tolerating missing keys.

        Unknown keys are ignored.  Common aliases are accepted: ``eval_games``
        for ``num_games``, ``agent`` for ``agent_name`` and ``total_score`` for
        ``mean_score``.  Missing numeric fields default to 0.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"EvalResult.from_dict expects a mapping, got {type(data).__name__}")
        num_games = data.get("num_games", data.get("eval_games", 0))
        mean_score = data.get("mean_score", data.get("total_score", 0.0))
        agent_name = data.get("agent_name", data.get("agent", data.get("name", "")))
        return cls(
            win_rate=float(data.get("win_rate", 0.0) or 0.0),
            mean_score=float(mean_score if mean_score is not None else 0.0),
            std_score=float(data.get("std_score", 0.0) or 0.0),
            max_tile=int(data.get("max_tile", 0) or 0),
            num_games=int(num_games or 0),
            mean_moves=float(data.get("mean_moves", 0.0) or 0.0),
            agent_name=str(agent_name or ""),
            elapsed=float(data.get("elapsed", 0.0) or 0.0),
            seed=None if data.get("seed") is None else int(data["seed"]),
        )

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dictionary with every field of the result."""
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def save_json(self, path: str | Path, *, indent: int = 2) -> Path:
        """Write :meth:`to_dict` as UTF-8 JSON to ``path``; return the path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=indent) + "\n",
            encoding="utf-8",
        )
        return target

    def summary(self) -> str:
        """One-line human-readable summary of the evaluation metrics."""
        name = self.agent_name or "agent"
        return (
            f"{name} | games={self.num_games} | win_rate={self.win_rate:.4f} "
            f"({self.win_rate_percent:.2f}%) | mean_score={self.mean_score:.2f} "
            f"+/- {self.std_score:.2f} | max_tile={self.max_tile} | "
            f"mean_moves={self.mean_moves:.1f} | elapsed={self.elapsed:.2f}s"
        )

    def __str__(self) -> str:
        return self.summary()


__all__ = ["EvalResult"]
