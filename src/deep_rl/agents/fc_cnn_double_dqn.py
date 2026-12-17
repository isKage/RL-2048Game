"""Inference / greedy 1-ply policy for FC-CNN + Double DQN.

The shared network outputs ``[Q(s, UP), Q(s, RIGHT), Q(s, DOWN), Q(s, LEFT)]``.
Action selection masks illegal actions and takes the argmax over the legal
subset; exact ties use a seeded SplitMix64 stream.  The target network is kept
only for training bookkeeping; evaluation and UI inference use the online
network with ``epsilon = 0``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from ..encoding import encode_exponents_flat, encode_observations
from ..interfaces import (
    BoardObservation,
    NUM_POSITION_CHANNELS,
    NUM_VALUE_CHANNELS,
    PlayerPort,
)
from ..models import FCCNNGlobal
from ..rng import splitmix64_next, uniform_unit_float, u64
from .common import load_inference_state, select_best_action, stable_board_seed, validate_legal_actions

DEFAULT_MODEL_KWARGS: dict[str, Any] = {
    "output_dim": 4,
    "tile_channels": NUM_VALUE_CHANNELS,
    "position_channels": NUM_POSITION_CHANNELS,
    "global_fc_dims": (32, 128),
    "conv_channels": (256, 512),
    "dense_dims": (1024, 256),
}


class FCCNNDoubleDQNAgent(PlayerPort):
    """Four-action Q network with masked greedy (or epsilon-greedy) selection."""

    method = "fc_cnn_double_dqn"
    algorithm = "double_dqn"

    def __init__(
        self,
        model: FCCNNGlobal | None = None,
        *,
        target_model: FCCNNGlobal | None = None,
        device: str | torch.device = "cpu",
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        kwargs = dict(DEFAULT_MODEL_KWARGS)
        if model_kwargs:
            kwargs.update(model_kwargs)
        self.online: FCCNNGlobal = model if model is not None else FCCNNGlobal(**kwargs)
        if int(self.online.output_dim) != 4:
            raise ValueError("FCCNNDoubleDQNAgent requires a four-action (output_dim=4) network")
        self.target: FCCNNGlobal | None = target_model
        if self.target is not None and self.target.output_dim != 4:
            raise ValueError("target network must also have output_dim=4")
        self.device = torch.device(device)
        self.online.to(self.device)
        if self.target is not None:
            self.target.to(self.device)
        self.online.eval()
        if self.target is not None:
            self.target.eval()

    # -- construction ------------------------------------------------------ #
    @classmethod
    def from_checkpoint(
        cls, path: str, *, device: str | torch.device = "cpu", load_target: bool = False
    ) -> "FCCNNDoubleDQNAgent":
        """Build an inference-only policy from a checkpoint (weights only)."""
        state = load_inference_state(path)
        method = state.get("method")
        if method not in (None, cls.method):
            raise ValueError(
                f"checkpoint {path!s} is a {method!r} checkpoint, not {cls.method!r}"
            )
        online = FCCNNGlobal(**DEFAULT_MODEL_KWARGS)
        try:
            online.load_state_dict(state["model_state"], strict=True)
        except Exception as exc:
            raise ValueError(f"failed to load FC-CNN weights from {path!s}: {exc}") from exc
        target = None
        if load_target:
            target = FCCNNGlobal(**DEFAULT_MODEL_KWARGS)
            tstate = state.get("target_model_state")
            if tstate is not None:
                target.load_state_dict(tstate, strict=True)
        agent = cls(online, target_model=target, device=device)
        agent.checkpoint_path = str(path)
        agent.checkpoint_meta = {k: v for k, v in state.items() if k not in ("model_state", "target_model_state")}
        return agent

    def to(self, device: str | torch.device) -> "FCCNNDoubleDQNAgent":
        self.device = torch.device(device)
        self.online.to(self.device)
        if self.target is not None:
            self.target.to(self.device)
        return self

    # -- Q values ---------------------------------------------------------- #
    @torch.inference_mode()
    def q_values_observations(self, boards: Sequence[BoardObservation]) -> np.ndarray:
        """Return ``(B, 4)`` Q values for raw state boards (not afterstates)."""
        if not boards:
            return np.zeros((0, 4), dtype=np.float64)
        value, position = encode_observations(boards)
        v = torch.from_numpy(value).to(self.device)
        p = torch.from_numpy(position).to(self.device)
        out = self.online(v, p)
        return out.detach().to("cpu", dtype=torch.float64).numpy()

    @torch.inference_mode()
    def q_values_exponents(self, exponents: np.ndarray) -> np.ndarray:
        """Return ``(B, 4)`` Q values for ``(B, 4, 4)`` raw exponent grids."""
        arr = np.asarray(exponents)
        if arr.ndim == 2:
            arr = arr[None, ...]
        value, position = encode_exponents_flat(arr.reshape(-1, 16))
        v = torch.from_numpy(value).to(self.device)
        p = torch.from_numpy(position).to(self.device)
        out = self.online(v, p)
        return out.detach().to("cpu", dtype=torch.float64).numpy()

    # -- selection --------------------------------------------------------- #
    def select_action_with_tie_state(
        self,
        board: BoardObservation,
        legal_actions: Sequence[int],
        *,
        epsilon: float = 0.0,
        policy_state: int | None = None,
        tie_state: int | None = None,
    ) -> tuple[int, int | None, int | None]:
        """Masked epsilon-greedy selection.

        Returns ``(action, new_policy_state, new_tie_state)``.  With
        ``epsilon == 0`` (evaluation / UI) no exploration draw is made.
        """
        actions = validate_legal_actions(legal_actions)
        q = self.q_values_observations([board])[0]
        scores = [float(q[a]) for a in actions]
        new_policy = policy_state
        if epsilon > 0.0:
            state = u64(policy_state if policy_state is not None else stable_board_seed(board))
            state, rnd = splitmix64_next(state)
            new_policy = state if policy_state is not None else None
            if uniform_unit_float(rnd) < float(epsilon):
                state, rnd2 = splitmix64_next(state)
                new_policy = state if policy_state is not None else None
                return int(actions[rnd2 % len(actions)]), new_policy, tie_state
        action, new_tie = select_best_action(
            scores,
            actions,
            tie_state=tie_state,
            fallback_seed=stable_board_seed(board),
        )
        return int(action), new_policy, new_tie

    def select_action(self, board: BoardObservation, legal_actions: list[int]) -> int:
        """``PlayerPort`` implementation (greedy, ``epsilon = 0``)."""
        if not isinstance(board, BoardObservation):
            board = BoardObservation.from_game_board(board)
        action, _, _ = self.select_action_with_tie_state(board, legal_actions, epsilon=0.0)
        return int(action)


__all__ = ["DEFAULT_MODEL_KWARGS", "FCCNNDoubleDQNAgent"]
