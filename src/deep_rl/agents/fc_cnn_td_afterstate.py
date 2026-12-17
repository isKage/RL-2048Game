"""Inference / greedy 1-ply policy for FC-CNN + TD-afterstate.

The network outputs a scalar ``V(z)`` for an afterstate.  Greedy 1-ply action
selection evaluates every legal action by ``r(s, a) + V(f(s, a))`` and takes
the maximum; exact ties are broken by a seeded SplitMix64 stream (never a fixed
direction preference).  No Expectimax / MCTS / search is involved.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from ..encoding import encode_exponents_flat, encode_observations, position_channels
from ..interfaces import (
    Action,
    BoardObservation,
    NUM_POSITION_CHANNELS,
    NUM_VALUE_CHANNELS,
    PlayerPort,
)
from ..models import FCCNNGlobal
from .common import load_inference_state, select_best_action, stable_board_seed, validate_legal_actions

DEFAULT_MODEL_KWARGS: dict[str, Any] = {
    "output_dim": 1,
    "tile_channels": NUM_VALUE_CHANNELS,
    "position_channels": NUM_POSITION_CHANNELS,
    "global_fc_dims": (32, 128),
    "conv_channels": (256, 512),
    "dense_dims": (1024, 256),
}


class FCCNNTDAfterstateAgent(PlayerPort):
    """Scalar afterstate-value network ``V_theta(z)`` with greedy 1-ply selection."""

    method = "fc_cnn_td_afterstate"
    algorithm = "td_afterstate"

    def __init__(
        self,
        model: FCCNNGlobal | None = None,
        *,
        device: str | torch.device = "cpu",
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        kwargs = dict(DEFAULT_MODEL_KWARGS)
        if model_kwargs:
            kwargs.update(model_kwargs)
        self.model: FCCNNGlobal = model if model is not None else FCCNNGlobal(**kwargs)
        if int(self.model.output_dim) != 1:
            raise ValueError("FCCNNTDAfterstateAgent requires a scalar (output_dim=1) network")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    # -- construction ------------------------------------------------------ #
    @classmethod
    def from_checkpoint(
        cls, path: str, *, device: str | torch.device = "cpu"
    ) -> "FCCNNTDAfterstateAgent":
        """Build an inference-only policy from a checkpoint (weights only)."""
        state = load_inference_state(path)
        method = state.get("method")
        if method not in (None, cls.method):
            raise ValueError(
                f"checkpoint {path!s} is a {method!r} checkpoint, not {cls.method!r}"
            )
        model = FCCNNGlobal(**DEFAULT_MODEL_KWARGS)
        try:
            model.load_state_dict(state["model_state"], strict=True)
        except Exception as exc:
            raise ValueError(f"failed to load FC-CNN weights from {path!s}: {exc}") from exc
        agent = cls(model, device=device)
        agent.checkpoint_path = str(path)
        agent.checkpoint_meta = {k: v for k, v in state.items() if k not in ("model_state", "target_model_state")}
        return agent

    def to(self, device: str | torch.device) -> "FCCNNTDAfterstateAgent":
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    # -- value evaluation -------------------------------------------------- #
    @torch.inference_mode()
    def evaluate_observations(self, boards: Sequence[BoardObservation]) -> np.ndarray:
        """Return ``V(z)`` for a batch of :class:`BoardObservation` afterstates."""
        if not boards:
            return np.zeros((0,), dtype=np.float64)
        value, position = encode_observations(boards)
        v = torch.from_numpy(value).to(self.device)
        p = torch.from_numpy(position).to(self.device)
        out = self.model(v, p).reshape(-1)
        return out.detach().to("cpu", dtype=torch.float64).numpy()

    @torch.inference_mode()
    def evaluate_exponent_grids(self, exponents: np.ndarray) -> np.ndarray:
        """Return ``V`` for ``(B, 4, 4)`` raw exponent arrays."""
        arr = np.asarray(exponents)
        if arr.ndim == 2:
            arr = arr[None, ...]
        value, position = encode_exponents_flat(arr.reshape(-1, 16))
        v = torch.from_numpy(value).to(self.device)
        p = torch.from_numpy(position).to(self.device)
        out = self.model(v, p).reshape(-1)
        return out.detach().to("cpu", dtype=torch.float64).numpy()

    # -- greedy 1-ply selection -------------------------------------------- #
    def action_scores(
        self, board: BoardObservation, legal_actions: Sequence[int]
    ) -> tuple[list[int], list[float], list[BoardObservation]]:
        """Compute ``r(s,a) + V(z)`` for every legal action using the GAME rules."""
        actions = validate_legal_actions(legal_actions)
        game_board = board.to_game_board()
        after_boards: list[BoardObservation] = []
        rewards: list[float] = []
        for action in actions:
            z_board, reward = game_board.afterstate(action)
            after_boards.append(BoardObservation.from_game_board(z_board))
            rewards.append(float(reward))
        values = self.evaluate_observations(after_boards)
        scores = [rewards[i] + float(values[i]) for i in range(len(actions))]
        return actions, scores, after_boards

    def select_action_with_tie_state(
        self,
        board: BoardObservation,
        legal_actions: Sequence[int],
        tie_state: int | None = None,
    ) -> tuple[int, int | None]:
        """Greedy 1-ply action; returns ``(action, new_tie_state)``."""
        actions, scores, _ = self.action_scores(board, legal_actions)
        return select_best_action(
            scores,
            actions,
            tie_state=tie_state,
            fallback_seed=stable_board_seed(board),
        )

    def select_action(self, board: BoardObservation, legal_actions: list[int]) -> int:
        """``PlayerPort`` implementation: always returns an action in ``legal_actions``."""
        if not isinstance(board, BoardObservation):
            board = BoardObservation.from_game_board(board)
        action, _ = self.select_action_with_tie_state(board, legal_actions, tie_state=None)
        return int(action)


__all__ = ["DEFAULT_MODEL_KWARGS", "FCCNNTDAfterstateAgent"]
