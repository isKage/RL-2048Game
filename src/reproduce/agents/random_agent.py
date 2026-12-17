"""Uniform random baseline agent."""

from __future__ import annotations

import random
from typing import Any

from src.common.envs.base import Environment
from .base import Agent


class RandomAgent(Agent):
    """Agent that picks a uniformly random legal action.

    Useful as an evaluation/UI baseline and for deterministic smoke tests of
    the environment and evaluation pipeline.  The RNG is independent of the
    environment RNG, so a seeded ``RandomAgent`` is reproducible.
    """

    def __init__(self, seed: int | None = None, name: str = "random") -> None:
        super().__init__(name=name)
        self.seed: int | None = None if seed is None else int(seed)
        self._rng = random.Random(seed)

    def choose_action(self, env: Environment) -> Any:
        """Return a uniformly random legal action (raises if the game is over)."""
        legal = list(env.legal_actions())
        if not legal:
            raise ValueError("no legal actions available (game is over)")
        return self._rng.choice(legal)

    def __repr__(self) -> str:
        return f"RandomAgent(name={self.name!r}, seed={self.seed!r})"


__all__ = ["RandomAgent"]
