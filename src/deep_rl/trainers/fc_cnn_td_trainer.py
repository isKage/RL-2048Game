"""Formal trainer for FC-CNN + Global Embedding + TD-afterstate (method A).

Fixed protocol (task specification v2.0):

* 1 training run x 500,000 training games; every 10,000 games a 1,000-game
  greedy evaluation; final model = checkpoint at 500,000 games;
* FC-CNN Global Embedding, scalar ``V(z)`` over afterstates;
* Adam (lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-7, MSE with unscaled target),
  batch = 1024 *consecutive* FIFO afterstate transitions, no shuffle, no
  priority, no recall;
* 5 deterministic generator streams (each owning ``games_per_worker`` slot
  games in lock-step for batched GPU inference), 1 trainer updating the single
  model; weight snapshot = current published weights, updated between rounds;
* no restart / S-jump / symmetry augmentation.

Per round:
    rollout emits up to G transitions ``(z_t, r_{t+1}, z_{t+1}, terminal)``
    -> appended to the FIFO queue
    -> while the queue holds >= 1024 transitions: pop the oldest 1024 and do
       one Adam update on ``0.5 * mean((V(z_t) - sg(y_t))^2)`` with
       ``y_t = 0`` if terminal else ``r_{t+1} + gamma V(z_{t+1})``.
"""

from __future__ import annotations

from typing import Any

import torch

from ..buffers import AfterstateFIFOQueue
from ..config_io import get_in
from ..evaluation import GreedyEvaluator
from ..models import FCCNNGlobal
from ..rng import mix_seed
from ..rollout import TDAfterstateRollout
from ..torch_engine import GraphForward, TDAfterstateTrainStep
from .base import DeepRLTrainerBase


class FCCNNTDAfterstateTrainer(DeepRLTrainerBase):
    method = "fc_cnn_td_afterstate"
    algorithm = "td_afterstate"

    # ------------------------------------------------------------------ #
    def _build_components(self) -> None:
        cfg = self.cfg
        train = cfg["training"]
        model_cfg = cfg["model"]

        # Deterministic weight initialisation (own sub-stream, independent of
        # the environment RNG streams).  Resumes overwrite the weights anyway.
        torch.manual_seed(mix_seed(self.train_seed, 0x71DA))
        self.model = FCCNNGlobal(
            output_dim=int(model_cfg["output_dim"]),
            tile_channels=int(model_cfg["tile_one_hot_channels"]),
            position_channels=int(model_cfg["position_channels"]),
            global_fc_dims=tuple(model_cfg["global_fc_dims"]),
            conv_channels=tuple(model_cfg["conv_channels"]),
            dense_dims=tuple(model_cfg["dense_dims"]),
            init_mean=float(model_cfg["init_mean"]),
            init_std=float(model_cfg["init_std"]),
            init_truncate_sigma=float(model_cfg["init_truncate_sigma"]),
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(train["learning_rate"]),
            betas=(float(train["beta1"]), float(train["beta2"])),
            eps=float(train["epsilon"]),
            capturable=self.use_graph,
        )

        # CUDA-graph captured 1024-transition Adam step (eager fallback on CPU).
        self.train_step = TDAfterstateTrainStep(
            self.model,
            self.optimizer,
            batch_size=int(train["batch_size"]),
            gamma=self.gamma,
            device=self.device,
            use_graph=self.use_graph,
        )

        # Reusable greedy evaluator: fixed 1,000-game seed list, 4*n candidate
        # afterstates per lock-step round; weights are read in place so the
        # graph always evaluates the current model.
        self.evaluator = GreedyEvaluator(
            self.model,
            self.method,
            self.eval_seeds,
            device=self.device,
            use_graph=self.use_graph,
            gamma=self.gamma,
        )

        # Batched greedy rollout: G slots x up to 4 candidate afterstates.
        self.infer_forward = GraphForward(
            self.model,
            max_batch=self.games * 4,
            device=self.device,
            use_graph=self.use_graph,
        )
        self.rollout = TDAfterstateRollout(
            num_workers=self.num_workers,
            games_per_worker=self.games_per_worker,
            train_seed=self.train_seed,
            forward_values=self.infer_forward.forward_values,
            gamma=self.gamma,
        )

        self.queue = AfterstateFIFOQueue(capacity=int(train["queue_capacity"]))
        self.model.train()

    # ------------------------------------------------------------------ #
    def _process_round(self, batch: Any, records: list[dict[str, Any]]) -> None:
        """Append transitions to the FIFO queue and run every due Adam update."""
        self.queue.push_batch(batch)
        batch_size = int(self.cfg["training"]["batch_size"])
        while len(self.queue) >= batch_size:
            qbatch = self.queue.pop(batch_size)
            loss = self.train_step.update(
                qbatch.current_exponents,
                qbatch.next_exponents,
                qbatch.next_rewards,
                qbatch.terminal,
            )
            self.optimizer_updates += 1
            self.loss_stats["sum"] += float(loss)
            self.loss_stats["count"] += 1

    # ------------------------------------------------------------------ #
    def _algorithm_checkpoint_state(self) -> dict[str, Any]:
        return {"queue_state": self.queue.state_dict()}

    def _load_algorithm_checkpoint_state(self, ckpt: dict[str, Any]) -> None:
        self.queue.load_state_dict(ckpt["queue_state"])

    # ------------------------------------------------------------------ #
    def _algorithm_details(self) -> dict[str, Any]:
        train = self.cfg["training"]
        return {
            "optimizer": {
                "name": "Adam",
                "learning_rate": float(train["learning_rate"]),
                "beta1": float(train["beta1"]),
                "beta2": float(train["beta2"]),
                "epsilon": float(train["epsilon"]),
                "capturable_cuda_graph": bool(self.use_graph),
            },
            "loss": "0.5 * mean((V(z_t) - stopgrad(y_t))^2); y = 0 if terminal else r_{t+1} + gamma * V(z_{t+1})",
            "batch_size_afterstates": int(train["batch_size"]),
            "sample_source": "FIFO queue, consecutive 1024 positions, no shuffle, no priority, no recall",
            "fifo_queue_capacity": int(train["queue_capacity"]),
            "weight_snapshot": "single-process lock-step: all slots in a round use the current published weights; optimizer updates happen between rounds and are immediately visible to subsequent rounds",
            "restart": False,
            "jump_start": False,
            "symmetry_augmentation": False,
            "tie_break": "seeded SplitMix64 per slot (only advanced on exact ties)",
        }

    def _algorithm_summary(self) -> dict[str, Any]:
        return {
            "optimizer": "Adam",
            "queue_capacity": int(self.cfg["training"]["queue_capacity"]),
            "queue_length_at_end": int(len(self.queue)),
            "td_loss_mean": (
                float(self.loss_stats["sum"]) / float(self.loss_stats["count"])
                if self.loss_stats["count"]
                else None
            ),
        }


__all__ = ["FCCNNTDAfterstateTrainer"]
