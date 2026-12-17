"""Rollout evaluation of 2048 agents with reproducible per-game seeds.

``evaluate_agent`` plays ``num_games`` fresh games, each reset with a seed
derived deterministically from the base ``seed`` (SplitMix64 mixing), so the
whole evaluation is reproducible: the same agent and base seed always produce
the same games and metrics.  Evaluation is always greedy (``choose_action``),
never learning.
"""

from __future__ import annotations

import random
import sys
import time
from typing import Any

from ..agents.base import Agent, EpisodeOutcome, run_episode
from src.common.envs.base import Environment
from .metrics import EvalResult

_MASK64 = (1 << 64) - 1


def derive_game_seed(seed: int, index: int) -> int:
    """Derive the 31-bit seed of evaluation game ``index`` from base ``seed``.

    Uses SplitMix64 mixing so that consecutive games get well-separated seeds
    (rather than correlated consecutive RNG seeds).  Deterministic for a given
    ``(seed, index)`` pair.
    """
    x = (int(seed) + 0x9E3779B97F4A7C15 * (int(index) + 1)) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    x ^= x >> 31
    return int(x & 0x7FFFFFFF)


def play_one_game(
    agent: Agent,
    env: Environment,
    record: bool = False,
    seed: int | None = None,
) -> EpisodeOutcome:
    """Play one greedy game in ``env`` and return its :class:`EpisodeOutcome`.

    The environment is reset first; when ``seed`` is given, it is reset with
    that seed so the game is reproducible.  No learning takes place.  With
    ``record=True`` the returned outcome carries the full per-step trajectory.
    """
    return run_episode(agent, env, record=record, seed=seed, reset=True)


def evaluate_agent(
    agent: Agent,
    env: Environment,
    num_games: int,
    seed: int | None = None,
    progress: bool = False,
) -> EvalResult:
    """Evaluate ``agent`` greedily over ``num_games`` fresh games.

    Parameters
    ----------
    agent:
        Any object with a ``choose_action(env)`` method (and optional ``name``).
    env:
        Environment supporting ``reset(seed=...)`` and the read-only game API.
    num_games:
        Number of games to play (must be >= 1).
    seed:
        Base seed; game ``i`` is reset with :func:`derive_game_seed` ``(seed, i)``.
        When ``None``, a random 31-bit base seed is drawn and recorded in the
        result so the evaluation can still be reproduced from ``result.seed``.
    progress:
        When True, print a progress line roughly every 10% of the games.

    Returns
    -------
    EvalResult
        Win rate, mean/std score, max tile, mean moves, elapsed time and seed.
    """
    count = int(num_games)
    if count < 1:
        raise ValueError(f"num_games must be >= 1, got {num_games!r}")
    base_seed = int(seed) if seed is not None else random.SystemRandom().randrange(0, 2**31 - 1)
    agent_name = str(getattr(agent, "name", type(agent).__name__))
    outcomes: list[EpisodeOutcome] = []
    progress_interval = max(1, count // 10)
    start = time.perf_counter()
    for index in range(count):
        game_seed = derive_game_seed(base_seed, index)
        outcomes.append(play_one_game(agent, env, seed=game_seed))
        if progress and ((index + 1) % progress_interval == 0 or index + 1 == count):
            partial = EvalResult.from_outcomes(
                outcomes, agent_name=agent_name, elapsed=time.perf_counter() - start, seed=base_seed
            )
            print(
                f"[evaluate] {index + 1}/{count} games | win_rate={partial.win_rate:.4f} "
                f"| mean_score={partial.mean_score:.1f} | max_tile={partial.max_tile}",
                file=sys.stdout,
                flush=True,
            )
    elapsed = time.perf_counter() - start
    return EvalResult.from_outcomes(
        outcomes, agent_name=agent_name, elapsed=elapsed, seed=base_seed
    )


__all__ = ["derive_game_seed", "evaluate_agent", "play_one_game"]
