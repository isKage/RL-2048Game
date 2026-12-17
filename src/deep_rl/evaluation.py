"""Greedy 1,000-game evaluation on the fixed evaluation seed list.

Evaluation is completely side-effect free with respect to training:

* epsilon = 0 (pure greedy, seeded tie-break only);
* 1,000 independent games seeded by the fixed list ``eval_seed_base + i``
  (the same list for both new methods, independent of the training RNG);
* ``torch.inference_mode`` / no optimizer, no replay write, no parameter update;
* the evaluation env is a separate set of arrays with its own SplitMix64 states.

The 2014 baseline was evaluated with one SplitMix64 stream seed (21240617) for
its 1,000 sequential games rather than a per-game seed list; the Deep RL
evaluation reuses that base seed as the first per-game seed of the new fixed
list.  The report states this explicitly (not strictly paired with 2014).
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import torch

from .metrics import compute_evaluation_metrics
from .rng import seeds_for_evaluation
from .rollout import evaluate_double_dqn, evaluate_td_afterstate
from .torch_engine import GraphForward

EVALUATION_EPISODE_COLUMNS: tuple[str, ...] = (
    "checkpoint_game",
    "eval_seed",
    "score",
    "max_tile",
    "reached_2048",
    "steps",
)


def build_evaluation_seeds(base_seed: int, num_games: int = 1000) -> np.ndarray:
    """Fixed per-episode evaluation seed list (``base + i``)."""
    return np.asarray(seeds_for_evaluation(base_seed, num_games), dtype=np.int64)


def seed_list_sha256(seeds: Sequence[int]) -> str:
    """Stable hash of the evaluation seed list (for run_summary.json)."""
    text = ",".join(str(int(s)) for s in seeds)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def evaluation_seeds_csv_text(seeds: Sequence[int]) -> str:
    lines = ["index,eval_seed"]
    lines.extend(f"{i},{int(seed)}" for i, seed in enumerate(seeds))
    return "\n".join(lines) + "\n"


def evaluation_episode_rows(checkpoint_game: int, result: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Flatten an evaluation result into the ``evaluation_episodes.csv`` schema."""
    n = int(np.asarray(result["scores"]).shape[0])
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "checkpoint_game": int(checkpoint_game),
                "eval_seed": int(np.asarray(result["eval_seeds"])[i]),
                "score": int(np.asarray(result["scores"])[i]),
                "max_tile": int(np.asarray(result["max_tiles"])[i]),
                "reached_2048": int(bool(np.asarray(result["reached_2048"])[i])),
                "steps": int(np.asarray(result["steps"])[i]),
            }
        )
    return rows


def metrics_from_result(
    result: dict[str, np.ndarray],
    *,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 20261216,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Evaluation-game-level metrics + Wilson / bootstrap 95% CIs."""
    return compute_evaluation_metrics(
        result["scores"],
        result["max_tiles"],
        result["steps"],
        reached_2048=result["reached_2048"],
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        confidence=confidence,
    )


class GreedyEvaluator:
    """Reusable greedy evaluator for either Deep RL method."""

    def __init__(
        self,
        model: torch.nn.Module,
        method: str,
        eval_seeds: Sequence[int] | np.ndarray,
        *,
        device: str | torch.device = "cuda",
        use_graph: bool = True,
        gamma: float = 1.0,
    ) -> None:
        if method not in ("fc_cnn_td_afterstate", "fc_cnn_double_dqn"):
            raise ValueError(f"unknown method for evaluator: {method!r}")
        self.model = model
        self.method = method
        self.eval_seeds = np.asarray(eval_seeds, dtype=np.int64)
        self.gamma = float(gamma)
        n = int(self.eval_seeds.shape[0])
        if n <= 0:
            raise ValueError("evaluation seed list must not be empty")
        max_batch = 4 * n if method == "fc_cnn_td_afterstate" else n
        self.forward = GraphForward(model, max_batch, device=device, use_graph=use_graph)

    def evaluate(self) -> dict[str, np.ndarray]:
        """Run all evaluation games greedily (no grad, no state mutation)."""
        self.model.eval()
        with torch.inference_mode():
            if self.method == "fc_cnn_td_afterstate":
                result = evaluate_td_afterstate(
                    self.forward.forward_values, self.eval_seeds, gamma=self.gamma
                )
            else:
                result = evaluate_double_dqn(self.forward.forward, self.eval_seeds)
        return result


__all__ = [
    "EVALUATION_EPISODE_COLUMNS",
    "GreedyEvaluator",
    "build_evaluation_seeds",
    "evaluation_episode_rows",
    "evaluation_seeds_csv_text",
    "metrics_from_result",
    "seed_list_sha256",
]
