"""Greedy n-tuple agents implementing the three paper EVALUATE functions.

The paper (Figs. 4-6) evaluates every legal action ``a`` of the current state
``s`` in one of three ways:

* ``mode="afterstate"`` (Fig. 6, TD-afterstate):
  ``EVALUATE(s, a) = r + V(T(s, a))`` -- the deterministic afterstate value;
* ``mode="state"`` (Fig. 5, TD-state):
  ``EVALUATE(s, a) = r + sum_{s''} P(s, a, s'') V(s'')`` with ``V(terminal) = 0``,
  using the full random-tile transition model;
* ``mode="q"`` (Fig. 4, Q-learning):
  ``EVALUATE(s, a) = V_a(s)`` -- the action network evaluated on ``s`` itself.

Actions are considered in canonical order ``[UP, RIGHT, DOWN, LEFT]``; greedy
selection uses a strict ``>`` comparison so ties go to the first action.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np

from src.reproduce import config
from src.common.envs.base import Environment
from src.common.envs.game2048_env import exponents_from_board
from ..models import NTupleNetwork, QValueFunctions, load_checkpoint
from ..models.q_functions import normalize_action
from .base import Agent, EpisodeOutcome, greedy_action, run_episode

#: Evaluation modes understood by :class:`NtupleAgent`.
MODE_AFTERSTATE = "afterstate"
MODE_STATE = "state"
MODE_Q = "q"
MODES: tuple[str, ...] = (MODE_AFTERSTATE, MODE_STATE, MODE_Q)

#: Metadata ``algorithm`` name -> evaluation mode.
MODE_BY_ALGORITHM: dict[str, str] = {
    "q-learning": MODE_Q,
    "td-state": MODE_STATE,
    "td-afterstate": MODE_AFTERSTATE,
}
#: Evaluation mode -> canonical algorithm name.
ALGORITHM_BY_MODE: dict[str, str] = {mode: algorithm for algorithm, mode in MODE_BY_ALGORITHM.items()}


def normalize_mode(mode: str) -> str:
    """Normalise a mode or algorithm name to ``"afterstate"`` / ``"state"`` / ``"q"``.

    Accepts the three short mode names as well as the algorithm names
    ``"td-afterstate"``, ``"td-state"`` and ``"q-learning"`` (case/hyphen
    insensitive).  Raises :class:`ValueError` for anything else.
    """
    if not isinstance(mode, str):
        raise TypeError(f"mode must be a string, got {type(mode).__name__}")
    key = mode.strip().lower().replace("_", "-").replace(" ", "-")
    if key in MODE_BY_ALGORITHM:
        return MODE_BY_ALGORITHM[key]
    if key in MODES:
        return key
    accepted = ", ".join((*MODES, *MODE_BY_ALGORITHM))
    raise ValueError(f"unknown mode {mode!r}; accepted: {accepted}")


def mode_for_algorithm(algorithm: str) -> str:
    """Map a checkpoint metadata algorithm name to its evaluation mode."""
    if not isinstance(algorithm, str):
        raise TypeError(f"algorithm must be a string, got {type(algorithm).__name__}")
    key = algorithm.strip().lower().replace("_", "-")
    if key not in MODE_BY_ALGORITHM:
        known = ", ".join(MODE_BY_ALGORITHM)
        raise ValueError(f"unknown algorithm {algorithm!r}; expected one of: {known}")
    return MODE_BY_ALGORITHM[key]


def algorithm_for_mode(mode: str) -> str:
    """Map an evaluation mode to its canonical algorithm name."""
    return ALGORITHM_BY_MODE[normalize_mode(mode)]


# --------------------------------------------------------------------------- #
# The three EVALUATE functions (paper Figs 4-6)
# --------------------------------------------------------------------------- #


def evaluate_afterstate_action(env: Environment, action: Any, value_fn: Any) -> float:
    """Paper Fig. 6: ``EVALUATE(s, a) = r + V(T(s, a))``.

    The afterstate ``T(s, a)`` is deterministic (slide + merge, no random tile),
    so only one value-function evaluation is needed per action.
    """
    afterstate, reward = env.afterstate(action)
    return float(reward) + float(value_fn.evaluate(exponents_from_board(afterstate)))


def evaluate_state_action(env: Environment, action: Any, value_fn: Any) -> float:
    """Paper Fig. 5: ``EVALUATE(s, a) = r + sum_{s''} P(s, a, s'') V(s'')``.

    Enumerates every random-tile successor ``s''`` of the afterstate with its
    probability (0.9/e for a 2-tile, 0.1/e for a 4-tile per empty cell).
    Terminal successors contribute ``V(terminal) = 0``.
    """
    afterstate, reward = env.afterstate(action)
    expected = 0.0
    for probability, next_board in env.possible_next_states(afterstate):
        if next_board.is_terminal():
            continue  # V(terminal state) = 0
        expected += float(probability) * float(value_fn.evaluate(exponents_from_board(next_board)))
    return float(reward) + expected


def evaluate_q_action(env: Environment, action: Any, value_fn: Any) -> float:
    """Paper Fig. 4: ``EVALUATE(s, a) = V_a(s)`` on the *current* state ``s``."""
    state = env.state()
    index = normalize_action(action)
    evaluate_action = getattr(value_fn, "evaluate_action", None)
    if callable(evaluate_action):
        return float(evaluate_action(index, state))
    values = np.asarray(value_fn.evaluate(state), dtype=float).reshape(-1)
    if values.size != 4:
        raise ValueError(f"mode 'q' needs four action values, got array of shape {values.shape}")
    return float(values[index])


def action_values_for_mode(env: Environment, value_fn: Any, mode: str) -> dict[Any, float]:
    """Return ``{action: EVALUATE(s, action)}`` for every legal action of ``env``.

    The returned dictionary preserves the environment's canonical action order
    ``[UP, RIGHT, DOWN, LEFT]``.  Returns an empty dictionary when the game is
    over (no legal actions).
    """
    resolved_mode = normalize_mode(mode)
    actions = list(env.legal_actions())
    if not actions:
        return {}
    if resolved_mode == MODE_Q:
        # Evaluate all four action networks on s once (same semantics as
        # evaluate_q_action, one address computation for all actions).
        values = np.asarray(value_fn.evaluate(env.state()), dtype=float).reshape(-1)
        if values.size != 4:
            raise ValueError(f"mode 'q' needs four action values, got array of shape {values.shape}")
        return {action: float(values[normalize_action(action)]) for action in actions}
    result: dict[Any, float] = {}
    for action in actions:
        if resolved_mode == MODE_AFTERSTATE:
            result[action] = evaluate_afterstate_action(env, action, value_fn)
        else:  # MODE_STATE
            result[action] = evaluate_state_action(env, action, value_fn)
    return result


class NtupleAgent(Agent):
    """Greedy 1-ply agent backed by an n-tuple value function.

    Parameters
    ----------
    value_fn:
        ``QValueFunctions`` (four networks) when ``mode="q"``, otherwise an
        ``NTupleNetwork`` (single network).  Any object exposing ``evaluate``
        with the same semantics is accepted for testing.
    mode:
        ``"afterstate"`` (default, paper Fig. 6), ``"state"`` (Fig. 5) or
        ``"q"`` (Fig. 4).  The algorithm names ``"td-afterstate"``,
        ``"td-state"`` and ``"q-learning"`` are accepted as aliases.
    name:
        Display name; defaults to ``"ntuple-<mode>"``.
    alpha, epsilon, seed:
        Learning rate, exploration rate and RNG seed used when
        :meth:`play_episode` is called with ``learn=True`` (``epsilon=0`` is
        the paper setting).  :meth:`choose_action` is always greedy.
    """

    def __init__(
        self,
        value_fn: Any,
        mode: str = MODE_AFTERSTATE,
        *,
        name: str | None = None,
        alpha: float = config.ALPHA,
        epsilon: float = config.EPSILON,
        seed: int | None = None,
    ) -> None:
        resolved_mode = normalize_mode(mode)
        if not callable(getattr(value_fn, "evaluate", None)):
            raise TypeError(
                "value_fn must provide an evaluate(...) method "
                "(NTupleNetwork or QValueFunctions)"
            )
        if resolved_mode == MODE_Q and isinstance(value_fn, NTupleNetwork):
            raise TypeError("mode 'q' requires QValueFunctions (four action networks), got NTupleNetwork")
        if resolved_mode != MODE_Q and isinstance(value_fn, QValueFunctions):
            raise TypeError(
                f"mode={resolved_mode!r} requires a single NTupleNetwork, "
                "got QValueFunctions (use mode='q')"
            )
        alpha = float(alpha)
        epsilon = float(epsilon)
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        self.value_fn = value_fn
        self.mode = resolved_mode
        self.alpha = alpha
        self.epsilon = epsilon
        self.seed: int | None = None if seed is None else int(seed)
        self.metadata: dict[str, Any] = {}
        self._rng = random.Random(self.seed)
        self._learner: Any | None = None
        super().__init__(name=name if name is not None else f"ntuple-{resolved_mode}")

    # -- metadata ----------------------------------------------------------
    @property
    def algorithm(self) -> str:
        """Canonical algorithm name for this agent's mode."""
        return ALGORITHM_BY_MODE[self.mode]

    # -- evaluation --------------------------------------------------------
    def action_values(self, env: Environment) -> dict[Any, float]:
        """Return ``{action: EVALUATE(s, action)}`` for legal actions (canonical order)."""
        return action_values_for_mode(env, self.value_fn, self.mode)

    def choose_action(self, env: Environment) -> Any:
        """Greedy action under the configured EVALUATE function (strict ``>`` tie-break)."""
        return greedy_action(self.action_values(env))

    # -- rollouts ----------------------------------------------------------
    def play_episode(
        self,
        env: Environment,
        learn: bool = False,
        record: bool = False,
        seed: int | None = None,
        reset: bool = True,
    ) -> EpisodeOutcome:
        """Play one episode with the greedy policy; optionally learn after each move.

        With ``learn=False`` this is a plain greedy rollout.  With ``learn=True``
        the agent delegates to the reference learner matching its mode
        (:class:`~src.reproduce.agents.td.TDAfterstateLearner`, ``TDStateLearner`` or
        ``QLearner``), which updates the shared ``value_fn`` in place.
        """
        if not learn:
            return run_episode(self, env, record=record, seed=seed, reset=reset)
        return self._learner_for_mode().play_episode(
            env, learn=True, record=record, seed=seed, reset=reset
        )

    def _learner_for_mode(self) -> Any:
        """Lazily build the reference learner matching ``self.mode`` (shared ``value_fn``)."""
        if self._learner is None:
            from .td import QLearner, TDAfterstateLearner, TDStateLearner

            learner_cls = {
                MODE_Q: QLearner,
                MODE_STATE: TDStateLearner,
                MODE_AFTERSTATE: TDAfterstateLearner,
            }[self.mode]
            self._learner = learner_cls(
                self.value_fn,
                alpha=self.alpha,
                epsilon=self.epsilon,
                seed=self.seed,
                name=self.name,
            )
        return self._learner

    # -- checkpoint loading ------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        mode: str | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> "NtupleAgent":
        """Build an agent from an ``ntuple-v1`` checkpoint.

        The evaluation mode is taken from the checkpoint metadata ``algorithm``
        (``q-learning`` -> ``"q"``, ``td-state`` -> ``"state"``, ``td-afterstate``
        -> ``"afterstate"``), falling back to the file name and finally to the
        value-function type (``QValueFunctions`` -> ``"q"``, otherwise
        ``"afterstate"``).  Pass ``mode`` explicitly to override.  The loaded
        metadata dictionary is available as ``agent.metadata``.
        """
        value_fn, metadata = load_checkpoint(path)
        resolved_mode: str | None = None if mode is None else normalize_mode(mode)
        if resolved_mode is None:
            algorithm = metadata.get("algorithm")
            if isinstance(algorithm, str):
                try:
                    resolved_mode = mode_for_algorithm(algorithm)
                except ValueError:
                    resolved_mode = None
            if resolved_mode is None:
                stem = Path(path).stem.lower()
                if stem in MODE_BY_ALGORITHM:
                    resolved_mode = MODE_BY_ALGORITHM[stem]
            if resolved_mode is None:
                resolved_mode = MODE_Q if isinstance(value_fn, QValueFunctions) else MODE_AFTERSTATE
        if name is None:
            algorithm = metadata.get("algorithm")
            if isinstance(algorithm, str) and algorithm:
                name = algorithm
            else:
                name = ALGORITHM_BY_MODE[resolved_mode]
        agent = cls(value_fn, mode=resolved_mode, name=name, **kwargs)
        agent.metadata = metadata
        return agent

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, mode={self.mode!r}, "
            f"value_fn={getattr(self.value_fn, 'describe', lambda: type(self.value_fn).__name__)()})"
        )


__all__ = [
    "ALGORITHM_BY_MODE",
    "MODE_AFTERSTATE",
    "MODE_BY_ALGORITHM",
    "MODE_Q",
    "MODE_STATE",
    "MODES",
    "NtupleAgent",
    "QValueFunctions",
    "action_values_for_mode",
    "algorithm_for_mode",
    "evaluate_afterstate_action",
    "evaluate_q_action",
    "evaluate_state_action",
    "mode_for_algorithm",
    "normalize_mode",
]
