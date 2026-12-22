"""GAME PolicyProvider for the two post_decision checkpoints.

This provider is wired into the unified seven-model registry under the group
"Post-Decision TD (500k)", so the default ``python -m main.play --port 8000``
lists both post_decision models alongside the five reproduce / Deep RL models.
It can still be used standalone via:

    python -m main.play --port 8000 --provider src.post_decision.serving:create_provider

The provider reads the two latest checkpoints
(outputs/checkpoints/post_decision_td_afterstate.npz and
outputs/checkpoints/post_decision_td_coupled_dual.npz), exposes them as the
group "Post-Decision TD (500k)", and returns the greedy action
argmax_a [r(s, a) + U(f(s, a))] evaluated with the checkpoint's U table.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from . import config, tables
from .checkpoint import read_metadata
from .tables import LUT_W, NUM_TUPLES

GROUP: str = "Post-Decision TD (500k)"
GROUP_ORDER: int = 2

#: UI model id -> post_decision method.
MODEL_ID_BY_METHOD: dict[str, str] = {
    "td_afterstate": "post_decision_td_afterstate",
    "td_coupled_dual": "post_decision_td_coupled_dual",
}
METHOD_BY_MODEL_ID: dict[str, str] = {v: k for k, v in MODEL_ID_BY_METHOD.items()}

DISPLAY_NAMES: dict[str, str] = {
    "td_afterstate": "Post-Decision TD-Afterstate",
    "td_coupled_dual": "Post-Decision Coupled Dual-TD",
}
ALGORITHM_LABELS: dict[str, str] = {
    "td_afterstate": "TD-Afterstate (500k)",
    "td_coupled_dual": "Coupled Dual-TD (500k)",
}


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return result


def board_to_int(exponents: Any) -> int:
    """Pack a 4x4 exponent grid (nested list or 16-flat) into a uint64 board."""
    if hasattr(exponents, "to_exponents"):
        exponents = exponents.to_exponents()
    flat = np.asarray(exponents).reshape(-1)
    if flat.size != 16:
        raise ValueError(f"expected a 4x4 board / 16 exponents, got shape {np.asarray(exponents).shape}")
    value = 0
    for index in range(16):
        value |= int(flat[index]) << (4 * index)
    return value


def _greedy_action_from_u(board_int: int, u_flat: np.ndarray) -> int:
    """argmax_a [r + U(afterstate)] over legal actions, strict > tie-break."""
    from src.common.game_rules import apply_move_nb

    tabs = tables.get_tables()
    row_left = tabs["row_left"]
    row_right = tabs["row_right"]
    row_index = tabs["row_index"]
    square_index = tabs["square_index"]
    addrs = np.empty(NUM_TUPLES, dtype=np.int64)

    from .kernels import _fill_addrs

    best_a = -1
    best_v = float("-inf")
    for action in range(4):
        after, reward = apply_move_nb(np.uint64(board_int), action, row_left, row_right)
        after_int = int(after)
        if after_int == int(board_int):
            continue
        # tuple addresses of the afterstate (same layout the kernels use)
        _fill_addrs(np.uint64(after), row_index, square_index, addrs)
        value = float(reward)
        for t in range(NUM_TUPLES):
            value += float(u_flat[t * LUT_W + int(addrs[t])])
        if value > best_v:
            best_v = value
            best_a = action
    if best_a < 0:
        raise ValueError("no legal actions available (game is over)")
    return int(best_a)


class PostDecisionModelProvider:
    """GAME PolicyProvider exposing the two post_decision checkpoints."""

    def __init__(self, checkpoint_paths: dict[str, str | Path] | None = None) -> None:
        self.checkpoint_paths: dict[str, Path] = {
            method: Path(checkpoint_paths[method])
            if checkpoint_paths is not None and method in checkpoint_paths
            else config.latest_checkpoint_path(method)
            for method in config.METHODS
        }
        self._lock = threading.RLock()
        self._selected_id: str | None = None
        self._selected_model: dict[str, Any] | None = None
        self._u_flat: dict[str, np.ndarray] = {}
        self.skipped: list[dict[str, str]] = []

    # -- discovery ---------------------------------------------------------
    def _descriptor(self, method: str) -> dict[str, Any]:
        model_id = MODEL_ID_BY_METHOD[method]
        path = self.checkpoint_paths[method]
        base: dict[str, Any] = {
            "id": model_id,
            "name": DISPLAY_NAMES[method],
            "group": GROUP,
            "group_order": GROUP_ORDER,
            "algorithm": model_id,
            "algorithm_label": ALGORITHM_LABELS[method],
            "method": method,
            "description": (
                f"Post-decision preliminary experiment: {config.METHOD_LABELS[method]} "
                f"(17 x 4-tuple n-tuple, 500,000 games, alpha=0.0025)."
            ),
            "checkpoint": str(path),
            "path": str(path),
            "trained_games": None,
            "eval_games": None,
            "win_rate": None,
            "mean_score": None,
            "std_score": None,
            "max_tile": None,
            "mean_moves": None,
            "cpu_time_seconds": None,
            "available": False,
        }
        if not path.is_file():
            base["error"] = f"checkpoint not found: {path}"
            return base
        try:
            meta = read_metadata(path)
        except Exception as exc:  # unreadable -> unavailable, never fall back
            base["error"] = f"cannot read checkpoint metadata: {type(exc).__name__}: {exc}"
            return base
        if meta.get("method") != method:
            base["error"] = f"checkpoint method mismatch: {meta.get('method')!r}"
            return base
        base.update(
            {
                "available": True,
                "trained_games": _optional_int(meta.get("trained_games")),
                "eval_games": _optional_int(meta.get("eval_games")),
                "win_rate": _optional_float(meta.get("win_rate")),
                "mean_score": _optional_float(meta.get("mean_score")),
                "std_score": _optional_float(meta.get("std_score")),
                "max_tile": _optional_int(meta.get("max_tile")),
                "mean_moves": _optional_float(meta.get("mean_moves")),
                "cpu_time_seconds": _optional_float(meta.get("cpu_time_seconds")),
            }
        )
        return base

    def list_models(self) -> list[dict[str, Any]]:
        """Return the two post_decision model descriptors (in report order)."""
        with self._lock:
            models = [self._descriptor(method) for method in config.METHODS]
            self.skipped = [
                {"path": m["path"], "reason": str(m.get("error", "unavailable"))}
                for m in models
                if not m.get("available", True)
            ]
            return models

    # -- selection ---------------------------------------------------------
    def _load_weights(self, method: str) -> np.ndarray:
        path = self.checkpoint_paths[method]
        from .checkpoint import load_checkpoint

        data = load_checkpoint(path)
        if data["method"] != method:
            raise RuntimeError(f"checkpoint method mismatch: {data['method']!r} != {method!r}")
        weights = data["weights"] if data["weights"] is not None else data["u_weights"]
        return np.ascontiguousarray(weights, dtype=np.float64).ravel()

    def select_model(self, model_id: str) -> dict[str, Any]:
        """Select one of the two post_decision models, loading its U table."""
        with self._lock:
            if model_id not in METHOD_BY_MODEL_ID:
                raise ValueError(
                    f"unknown model id {model_id!r}; available: {list(METHOD_BY_MODEL_ID)}"
                )
            method = METHOD_BY_MODEL_ID[model_id]
            descriptor = self._descriptor(method)
            if not descriptor.get("available", True):
                raise RuntimeError(f"model {model_id!r} is unavailable: {descriptor.get('error')}")
            if method not in self._u_flat:
                self._u_flat[method] = self._load_weights(method)
            self._selected_id = model_id
            self._selected_model = dict(descriptor)
            return dict(descriptor)

    @property
    def selected_id(self) -> str | None:
        return self._selected_id

    @property
    def selected_model(self) -> dict[str, Any] | None:
        return dict(self._selected_model) if self._selected_model is not None else None

    # -- acting ------------------------------------------------------------
    def choose_action(self, game: Any) -> Any:
        """Return the greedy action for the current board of game.

        The game is only read: if it exposes a Board via .board (or is a Board),
        its exponents are packed into a local integer and no game state is
        mutated.  The action object returned is one of the game's own legal
        Action values.
        """
        with self._lock:
            if self._selected_id is None:
                models = [m for m in self.list_models() if m.get("available", True)]
                if not models:
                    raise RuntimeError("no post_decision models are available")
                self.select_model(models[0]["id"])
            method = METHOD_BY_MODEL_ID[self._selected_id]
            u_flat = self._u_flat[method]

            board = getattr(game, "board", None)
            if board is None:
                board = game
            exponents = board.to_exponents() if hasattr(board, "to_exponents") else board
            board_int = board_to_int(exponents)
            action_int = _greedy_action_from_u(board_int, u_flat)

            # Prefer the game's own Action enum member so the server can serialise it.
            legal = board.legal_actions() if hasattr(board, "legal_actions") else []
            for action in legal:
                if int(action) == action_int:
                    return action
            return action_int


def create_provider() -> PostDecisionModelProvider:
    """Factory for the standalone main.play --provider src.post_decision.serving:create_provider."""
    return PostDecisionModelProvider()


def get_provider() -> PostDecisionModelProvider:
    return PostDecisionModelProvider()


__all__ = [
    "GROUP",
    "GROUP_ORDER",
    "METHOD_BY_MODEL_ID",
    "MODEL_ID_BY_METHOD",
    "PostDecisionModelProvider",
    "board_to_int",
    "create_provider",
    "get_provider",
]
