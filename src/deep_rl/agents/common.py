"""Small inference-policy helpers shared by both Deep RL agents."""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

from ..checkpoint import load_checkpoint
from ..interfaces import LEGAL_ACTIONS
from ..rng import splitmix64_next, u64


def load_inference_state(path: str) -> dict:
    """Load only the inference-relevant fields of a Deep RL checkpoint.

    The UI adapter must never need the trainer, optimizer or replay buffer;
    this helper reads the checkpoint file but returns only the model weights,
    method name, config and a few metadata fields.
    """
    payload = load_checkpoint(path, map_location="cpu")
    if "model_state" not in payload:
        raise ValueError(f"checkpoint {path!s} has no 'model_state' entry")
    state = {
        "method": payload.get("method"),
        "algorithm": payload.get("algorithm"),
        "training_games": payload.get("training_games"),
        "eval_games": payload.get("eval_games"),
        "env_steps": payload.get("env_steps"),
        "created_at": payload.get("created_at"),
        "saved_at": payload.get("saved_at"),
        "config": payload.get("config"),
        "model_state": payload["model_state"],
        "target_model_state": payload.get("target_model_state"),
        "summary": payload.get("final_metrics") or payload.get("extra", {}).get("final_metrics"),
        "path": str(path),
    }
    return state


def validate_legal_actions(legal_actions: Iterable[int]) -> list[int]:
    """Return a clean list of legal action ids, raising on malformed input."""
    actions = [int(a) for a in legal_actions]
    if not actions:
        raise ValueError("legal_actions must not be empty when selecting an action")
    if len(set(actions)) != len(actions):
        raise ValueError(f"legal_actions contains duplicates: {actions!r}")
    for action in actions:
        if action not in LEGAL_ACTIONS:
            raise ValueError(f"illegal action id in legal_actions: {action!r}")
    return actions


def stable_board_seed(board: object) -> int:
    """Deterministic 64-bit seed derived from a board (independent of PYTHONHASHSEED)."""
    if hasattr(board, "flat"):
        payload = repr(tuple(board.flat())).encode("ascii")
    else:  # pragma: no cover - defensive
        payload = repr(board).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return u64(int.from_bytes(digest[:8], "little"))


def select_best_action(
    scores: Sequence[float],
    legal_actions: Sequence[int],
    *,
    tie_state: int | None = None,
    fallback_seed: int | None = None,
) -> tuple[int, int | None]:
    """Pick the argmax action; exact ties are broken with a seeded SplitMix64 draw.

    Parameters
    ----------
    scores:
        One score per entry of ``legal_actions``.
    legal_actions:
        Legal action ids (same order as ``scores``).
    tie_state:
        Current uint64 tie-break RNG state; advanced only when a tie occurs.
    fallback_seed:
        Seed used to initialise a local tie-break stream when ``tie_state`` is
        ``None`` (UI inference path: deterministic per board, never a fixed
        direction bias).

    Returns ``(chosen_action, new_tie_state)``.
    """
    actions = validate_legal_actions(legal_actions)
    if len(scores) != len(actions):
        raise ValueError("scores and legal_actions must have the same length")
    best = max(scores)
    tied = [action for action, score in zip(actions, scores) if score == best]
    if len(tied) == 1:
        return int(tied[0]), tie_state
    state = u64(tie_state) if tie_state is not None else u64(fallback_seed if fallback_seed is not None else 0)
    state, rnd = splitmix64_next(state)
    return int(tied[rnd % len(tied)]), (state if tie_state is not None else None)


def masked_argmax_scores(q_values: Sequence[float], legal_actions: Sequence[int]) -> list[float]:
    """Return scores aligned with ``legal_actions`` from a 4-action Q vector."""
    return [float(q_values[int(action)]) for action in legal_actions]


__all__ = [
    "masked_argmax_scores",
    "select_best_action",
    "stable_board_seed",
    "validate_legal_actions",
]
