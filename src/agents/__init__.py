"""Agents and reference TD learners for 2048.

- :class:`Agent` / :class:`EpisodeOutcome` -- agent interface and episode result.
- :class:`RandomAgent` -- uniform random baseline.
- :class:`NtupleAgent` -- greedy 1-ply agent implementing the three paper
  EVALUATE functions (``mode`` = ``"afterstate"`` / ``"state"`` / ``"q"``).
- :class:`QLearner`, :class:`TDStateLearner`, :class:`TDAfterstateLearner` --
  reference TD learners matching paper Figs 4-6.
- :class:`QValueFunctions` -- re-exported here for convenience.
"""

from __future__ import annotations

from .base import (
    STEP_RECORD_KEYS,
    Agent,
    EpisodeOutcome,
    action_sort_key,
    greedy_action,
    run_episode,
    tile_exponent,
)
from .ntuple_agent import (
    ALGORITHM_BY_MODE,
    MODE_AFTERSTATE,
    MODE_BY_ALGORITHM,
    MODE_Q,
    MODE_STATE,
    MODES,
    NtupleAgent,
    QValueFunctions,
    action_values_for_mode,
    algorithm_for_mode,
    evaluate_afterstate_action,
    evaluate_q_action,
    evaluate_state_action,
    mode_for_algorithm,
    normalize_mode,
)
from .random_agent import RandomAgent
from .td import QLearner, TDAfterstateLearner, TDLearner, TDStateLearner

__all__ = [
    "ALGORITHM_BY_MODE",
    "MODE_AFTERSTATE",
    "MODE_BY_ALGORITHM",
    "MODE_Q",
    "MODE_STATE",
    "MODES",
    "STEP_RECORD_KEYS",
    "Agent",
    "EpisodeOutcome",
    "NtupleAgent",
    "QLearner",
    "QValueFunctions",
    "RandomAgent",
    "TDAfterstateLearner",
    "TDLearner",
    "TDStateLearner",
    "action_sort_key",
    "action_values_for_mode",
    "algorithm_for_mode",
    "evaluate_afterstate_action",
    "evaluate_q_action",
    "evaluate_state_action",
    "greedy_action",
    "mode_for_algorithm",
    "normalize_mode",
    "run_episode",
    "tile_exponent",
]
