"""Reference temporal-difference learners for 2048 (paper Figs 4-6).

The three classes in this module are the reference implementation of the
learning algorithms of Szubert & Jaskowski (CIG 2014) and the semantic anchor
for the accelerated Numba trainer in :mod:`src.reproduce.training`:

* :class:`QLearner` -- Q-learning with four n-tuple networks ``V_a(s)``
  (paper Fig. 4, Java ``TDLGame2048``): after a move ``(s, a, r, s'')``,
  ``V_a(s) <- V_a(s) + alpha * (r + v_next - V_a(s))`` where
  ``v_next = max_{a' in A(s'')} V_{a'}(s'')``, or ``0`` when ``s''`` is terminal.
* :class:`TDStateLearner` -- TD(0) on state values ``V(s)`` (paper Fig. 5):
  ``V(s) <- V(s) + alpha * (r + V(s'') - V(s))`` with ``V(terminal) = 0``.
* :class:`TDAfterstateLearner` -- TD(0) on afterstate values ``V(s')``
  (paper Fig. 6, Java ``TDAfterstateLearn``): with the greedy next action
  ``a_next = argmax_{a' in A(s'')} [r' + V(T(s'', a'))]``, the target is
  ``0`` if ``s''`` is terminal, otherwise ``r_next + V(T(s'', a_next))``; then
  ``V(s') <- V(s') + alpha * (target - V(s'))``.

All three learners:

* learn after every move of an episode, with ``V(terminal) = 0``;
* act epsilon-greedily inside :meth:`play_episode` (``epsilon = 0``, pure
  greedy, is the paper setting; no exploration was used in the paper);
* expose a greedy :meth:`choose_action` / :meth:`action_values` (inherited from
  :class:`~src.reproduce.agents.ntuple_agent.NtupleAgent`), which is what evaluation uses;
* expose ``learn_transition(...)`` implementing the single-step update equation
  and returning ``(old_value, delta)`` for direct unit testing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.reproduce import config
from src.common.envs.base import Environment
from ..models import QValueFunctions
from ..models.q_functions import normalize_action
from .base import (
    EpisodeOutcome,
    _outcome_won,
    _step_record,
    greedy_action,
    tile_exponent,
)
from .ntuple_agent import (
    ALGORITHM_BY_MODE,
    MODE_AFTERSTATE,
    MODE_Q,
    MODE_STATE,
    NtupleAgent,
    normalize_mode,
)


class TDLearner(NtupleAgent):
    """Shared episode loop of the three reference TD learners.

    Subclasses set :attr:`_mode`, :attr:`_needs_afterstate`, implement
    :meth:`learn_transition` (the single-step update equation) and
    :meth:`_learn_after_move` (which extracts the transition from the
    environment and calls :meth:`learn_transition`).
    """

    _mode: str = ""
    _needs_afterstate: bool = False

    def __init__(
        self,
        value_fn: Any,
        alpha: float = config.ALPHA,
        epsilon: float = config.EPSILON,
        seed: int | None = None,
        name: str | None = None,
    ) -> None:
        if not callable(getattr(value_fn, "update", None)):
            raise TypeError(
                f"{type(self).__name__} requires a learnable value function "
                "with an update(...) method (NTupleNetwork or QValueFunctions)"
            )
        mode = normalize_mode(type(self)._mode)
        super().__init__(
            value_fn,
            mode=mode,
            name=name if name is not None else ALGORITHM_BY_MODE[mode],
            alpha=alpha,
            epsilon=epsilon,
            seed=seed,
        )

    # -- action selection --------------------------------------------------
    def _select_action(self, env: Environment, legal_actions: list[Any] | None = None) -> Any:
        """Epsilon-greedy action selection used inside :meth:`play_episode`.

        With ``epsilon = 0`` this is exactly greedy selection (and consumes no
        RNG).  The ``epsilon``-greedy choice affects only the actions explored
        while learning; the targets are always computed greedily, as in the
        Java reference (``TDAfterstateLearn`` uses ``getBestValueAction``).
        """
        actions = list(legal_actions) if legal_actions is not None else list(env.legal_actions())
        if not actions:
            raise ValueError("no legal actions available (game is over)")
        if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
            return self._rng.choice(actions)
        return greedy_action(self.action_values(env))

    # -- update helpers ----------------------------------------------------
    def _apply_update(self, state: Any, target: float) -> tuple[float, float]:
        """Apply ``V(state) <- V(state) + alpha * (target - V(state))``."""
        value_and_update = getattr(self.value_fn, "value_and_update", None)
        if callable(value_and_update):
            old_value, delta = value_and_update(state, target, self.alpha)
            return float(old_value), float(delta)
        old_value = float(self.value_fn.evaluate(state))
        delta = float(self.alpha) * (float(target) - old_value)
        self.value_fn.update(state, target, self.alpha)
        return old_value, delta

    # -- episode loop ------------------------------------------------------
    def play_episode(
        self,
        env: Environment,
        learn: bool = True,
        record: bool = False,
        seed: int | None = None,
        reset: bool = True,
    ) -> EpisodeOutcome:
        """Play one episode, learning after each move when ``learn=True``.

        The loop mirrors the paper's game engine (Fig. 3): reset, then while the
        game is not terminal choose an action, apply it, observe
        ``(s, a, r, s', s'')`` and update the value function.  ``record=True``
        attaches the per-step trajectory (states, actions, rewards, afterstates).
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
        need_afterstate = bool(record or (learn and self._needs_afterstate))
        while not env.is_terminal():
            legal = env.legal_actions()
            if not legal:
                break
            action = self._select_action(env, legal)
            state_before = env.state()
            afterstate_board = None
            if need_afterstate:
                afterstate_board, _ = env.afterstate(action)
            outcome = env.step(action)
            reward = int(getattr(outcome, "reward", 0))
            moved = bool(getattr(outcome, "moved", True))
            score += reward
            moves += 1
            max_tile = max(max_tile, int(getattr(outcome, "max_tile", 0)), int(env.max_tile()))
            won = won or _outcome_won(outcome)
            terminal = bool(env.is_terminal())
            if learn:
                self._learn_after_move(env, state_before, action, reward, afterstate_board, terminal)
            if steps is not None:
                steps.append(
                    _step_record(
                        state=state_before,
                        action=action,
                        reward=reward,
                        score=score,
                        moved=moved,
                        afterstate=afterstate_board,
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
            agent_name=self.name,
        )

    def _learn_after_move(
        self,
        env: Environment,
        state_before: Any,
        action: Any,
        reward: int,
        afterstate_board: Any,
        terminal: bool,
    ) -> None:
        """Learn from one transition; implemented by each algorithm below."""
        raise NotImplementedError

    def learn_transition(self, *args: Any, **kwargs: Any) -> tuple[float, float]:
        """Apply the single-step update equation of the algorithm."""
        raise NotImplementedError


class QLearner(TDLearner):
    """Q-learning with four action networks ``V_a(s)`` (paper Fig. 4).

    Update equation (DEV_SPEC):

    ``V_a(s) <- V_a(s) + alpha * (r + v_next - V_a(s))`` with
    ``v_next = 0`` if ``s''`` is terminal, otherwise
    ``v_next = max_{a' in A(s'')} V_{a'}(s'')`` (legal next actions only).
    Only the chosen action network is updated, evaluated on the *current* state
    ``s`` (not on the afterstate).
    """

    _mode = MODE_Q
    _needs_afterstate = False

    def _value_of_action(self, action: Any, state: Any) -> float:
        """Return ``V_a(state)`` for one action index (``evaluate_action`` if available)."""
        index = normalize_action(action)
        evaluate_action = getattr(self.value_fn, "evaluate_action", None)
        if callable(evaluate_action):
            return float(evaluate_action(index, state))
        values = np.asarray(self.value_fn.evaluate(state), dtype=float).reshape(-1)
        if values.size != 4:
            raise ValueError(f"Q value function must return four action values, got shape {values.shape}")
        return float(values[index])

    def _apply_update(self, action: Any, state: Any, target: float) -> tuple[float, float]:  # type: ignore[override]
        """Apply ``V_action(state) <- V_action(state) + alpha * (target - V_action(state))``."""
        index = normalize_action(action)
        value_and_update = getattr(self.value_fn, "value_and_update", None)
        if callable(value_and_update):
            old_value, delta = value_and_update(index, state, target, self.alpha)
            return float(old_value), float(delta)
        old_value = self._value_of_action(index, state)
        delta = float(self.alpha) * (float(target) - old_value)
        self.value_fn.update(index, state, target, self.alpha)
        return old_value, delta

    def learn_transition(
        self,
        state: Any,
        action: Any,
        reward: float,
        next_state: Any = None,
        next_legal_actions: Any = (),
        *,
        next_terminal: bool = False,
    ) -> tuple[float, float]:
        """Apply one Q-learning update for ``(s, a, r, s'')``; return ``(old_q, delta)``.

        Parameters
        ----------
        state:
            Current state ``s`` (4x4 exponent grid, flat 16, or Board).
        action:
            Chosen action (``Action``, integer code, or name).
        reward:
            Immediate reward ``r`` of the move.
        next_state:
            Next state ``s''`` (required unless ``next_terminal``).
        next_legal_actions:
            Legal actions ``A(s'')`` (required unless ``next_terminal``).
        next_terminal:
            True when ``s''`` is terminal, in which case ``v_next = 0`` and the
            target is exactly ``r``.

        Returns
        -------
        tuple[float, float]
            ``(old_q, delta)`` where ``delta = alpha * (target - old_q)`` is the
            increment added to every addressed weight of the chosen action network.
        """
        index = normalize_action(action)
        if next_terminal:
            target = float(reward)
        else:
            if next_state is None:
                raise ValueError("next_state is required when next_terminal is False")
            legal = list(next_legal_actions)
            if not legal:
                raise ValueError("next_legal_actions must be non-empty when next_terminal is False")
            q_next = np.asarray(self.value_fn.evaluate(next_state), dtype=float).reshape(-1)
            if q_next.size != 4:
                raise ValueError(
                    f"Q value function must return four action values, got shape {q_next.shape}"
                )
            best_next = max(float(q_next[normalize_action(a)]) for a in legal)
            target = float(reward) + best_next
        return self._apply_update(index, state, target)

    def _learn_after_move(
        self,
        env: Environment,
        state_before: Any,
        action: Any,
        reward: int,
        afterstate_board: Any,
        terminal: bool,
    ) -> None:
        """Extract ``(s, a, r, s'')`` and apply the Q-learning update."""
        next_state = env.state()
        next_legal = () if terminal else tuple(env.legal_actions())
        self.learn_transition(
            state_before,
            action,
            reward,
            next_state,
            next_legal,
            next_terminal=terminal,
        )


class TDStateLearner(TDLearner):
    """TD(0) on state values ``V(s)`` (paper Fig. 5).

    Update equation (DEV_SPEC):

    ``V(s) <- V(s) + alpha * (r + V(s'') - V(s))`` with ``V(s'') = 0`` when
    ``s''`` is terminal.  Action selection requires the transition model:
    ``EVALUATE(s, a) = r + sum_{s''} P(s, a, s'') V(s'')``.
    """

    _mode = MODE_STATE
    _needs_afterstate = False

    def learn_transition(
        self,
        state: Any,
        reward: float,
        next_state: Any = None,
        *,
        next_terminal: bool = False,
    ) -> tuple[float, float]:
        """Apply one TD(0) state update for ``(s, r, s'')``; return ``(old_v, delta)``.

        When ``next_terminal`` is True, ``V(s'') = 0`` so the target is exactly
        ``r``; otherwise the target is ``r + V(s'')``.  Returns
        ``(old_v, delta)`` where ``delta = alpha * (target - old_v)``.
        """
        if next_terminal:
            target = float(reward)
        else:
            if next_state is None:
                raise ValueError("next_state is required when next_terminal is False")
            target = float(reward) + float(self.value_fn.evaluate(next_state))
        return self._apply_update(state, target)

    def _learn_after_move(
        self,
        env: Environment,
        state_before: Any,
        action: Any,
        reward: int,
        afterstate_board: Any,
        terminal: bool,
    ) -> None:
        """Extract ``(s, r, s'')`` and apply the TD(0) state update."""
        self.learn_transition(state_before, reward, env.state(), next_terminal=terminal)


class TDAfterstateLearner(TDLearner):
    """TD(0) on afterstate values ``V(s')`` (paper Fig. 6).

    Update equation (DEV_SPEC): for the observed afterstate ``s' = T(s, a)``,

    * if the next state ``s''`` is terminal: ``target = 0``;
    * otherwise let ``a_next = argmax_{a' in A(s'')} [r' + V(T(s'', a'))]`` (the
      greedy policy, strict ``>`` tie-break); ``target = r_next + V(T(s'', a_next))``;
    * then ``V(s') <- V(s') + alpha * (target - V(s'))``.

    Move evaluation is ``EVALUATE(s, a) = r + V(T(s, a))``; the transition
    probabilities are not needed, which is why this method is the fastest and
    best-performing of the three in the paper.
    """

    _mode = MODE_AFTERSTATE
    _needs_afterstate = True

    def learn_transition(
        self,
        afterstate: Any,
        next_afterstate: Any = None,
        next_reward: float = 0.0,
        *,
        next_terminal: bool = False,
    ) -> tuple[float, float]:
        """Apply one afterstate TD update; return ``(old_v, delta)``.

        Parameters
        ----------
        afterstate:
            The afterstate ``s'`` to update (Board or exponent grid).
        next_afterstate:
            ``s'_next = T(s'', a_next)`` following the greedy next action
            (required unless ``next_terminal``).
        next_reward:
            Reward ``r_next`` of that greedy next action.
        next_terminal:
            True when the next state ``s''`` is terminal; the target is then 0.

        Returns
        -------
        tuple[float, float]
            ``(old_v, delta)`` where ``delta = alpha * (target - old_v)``.
        """
        if next_terminal:
            target = 0.0
        else:
            if next_afterstate is None:
                raise ValueError("next_afterstate is required when next_terminal is False")
            target = float(next_reward) + float(self.value_fn.evaluate(next_afterstate))
        return self._apply_update(afterstate, target)

    def _learn_after_move(
        self,
        env: Environment,
        state_before: Any,
        action: Any,
        reward: int,
        afterstate_board: Any,
        terminal: bool,
    ) -> None:
        """Compute the greedy next transition and update ``V(s')``."""
        if afterstate_board is None:
            raise RuntimeError("afterstate is required for TD-afterstate learning")
        if terminal:
            self.learn_transition(afterstate_board, next_terminal=True)
            return
        next_action = self.choose_action(env)
        next_afterstate, next_reward = env.afterstate(next_action)
        self.learn_transition(
            afterstate_board, next_afterstate, next_reward, next_terminal=False
        )


__all__ = [
    "QLearner",
    "QValueFunctions",
    "TDAfterstateLearner",
    "TDLearner",
    "TDStateLearner",
]
