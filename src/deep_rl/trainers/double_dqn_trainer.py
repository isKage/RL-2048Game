"""Formal trainer for FC-CNN + Global Embedding + Double DQN (method B).

Fixed protocol (task specification v2.0, sourced from van Hasselt et al. 2016
for the Double DQN target and Mnih et al. 2015 for the stabilisation settings,
with explicit 2048 adaptations gamma=1.0 / no reward clipping / epsilon=0 eval):

* online network = target network architecture = FC-CNN Global Embedding with a
  shared 4-action Q head; target initialised from online, hard-synced every
  10,000 optimizer updates;
* replay buffer capacity 1,000,000 transitions, uniform sampling, batch 32;
* replay warm-up 50,000 transitions; then one RMSprop update every 4 valid
  environment actions (lr=2.5e-4, alpha=0.95, eps=0.01, momentum=0.0);
* epsilon: 1.0 -> 0.1 linearly over the first 1,000,000 valid environment
  actions, then constant 0.1; epsilon is keyed on env steps, not episodes;
  illegal actions are always excluded from both greedy and random choices;
* target: a* = argmax_{a' in A(s')} Q_online(s', a'); y = r + gamma Q_target(s', a*),
  y = r for terminal transitions (no argmax on terminal next masks);
* 1 training run x 500,000 games; 1,000-game greedy (epsilon=0) evaluation every
  10,000 games; final model = 500,000-game checkpoint.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..buffers import UniformReplayBuffer
from ..evaluation import GreedyEvaluator
from ..models import FCCNNGlobal
from ..rollout import DoubleDQNRollout
from ..rng import mix_seed
from ..torch_engine import DDQNTrainStep, GraphForward
from .base import DeepRLTrainerBase


class FCCNNDoubleDQNTrainer(DeepRLTrainerBase):
    method = "fc_cnn_double_dqn"
    algorithm = "double_dqn"

    # ------------------------------------------------------------------ #
    def _build_components(self) -> None:
        cfg = self.cfg
        train = cfg["training"]
        model_cfg = cfg["model"]

        # Deterministic initialisation (own sub-stream, independent of env RNG).
        torch.manual_seed(mix_seed(self.train_seed, 0xD0B1E))
        model_kwargs = dict(
            output_dim=int(model_cfg["output_dim"]),
            tile_channels=int(model_cfg["tile_one_hot_channels"]),
            position_channels=int(model_cfg["position_channels"]),
            global_fc_dims=tuple(model_cfg["global_fc_dims"]),
            conv_channels=tuple(model_cfg["conv_channels"]),
            dense_dims=tuple(model_cfg["dense_dims"]),
            init_mean=float(model_cfg["init_mean"]),
            init_std=float(model_cfg["init_std"]),
            init_truncate_sigma=float(model_cfg["init_truncate_sigma"]),
        )
        self.model = FCCNNGlobal(**model_kwargs).to(self.device)
        self.target = FCCNNGlobal(**model_kwargs).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        for param in self.target.parameters():
            param.requires_grad_(False)
        self.target.eval()

        self.optimizer = torch.optim.RMSprop(
            self.model.parameters(),
            lr=float(train["learning_rate"]),
            alpha=float(train["alpha"]),
            eps=float(train["epsilon"]),
            momentum=float(train["momentum"]),
            capturable=self.use_graph,
            foreach=bool(self.use_graph),
        )

        # CUDA-graph captured 32-transition Double DQN update.
        self.train_step = DDQNTrainStep(
            self.model,
            self.target,
            self.optimizer,
            batch_size=int(train["batch_size"]),
            gamma=self.gamma,
            device=self.device,
            use_graph=self.use_graph,
        )

        self.evaluator = GreedyEvaluator(
            self.model,
            self.method,
            self.eval_seeds,
            device=self.device,
            use_graph=self.use_graph,
            gamma=self.gamma,
        )

        # One Q(s, .) forward per active slot per round (batch = G slots).
        self.infer_forward = GraphForward(
            self.model,
            max_batch=self.games,
            device=self.device,
            use_graph=self.use_graph,
        )
        self.rollout = DoubleDQNRollout(
            num_workers=self.num_workers,
            games_per_worker=self.games_per_worker,
            train_seed=self.train_seed,
            forward_q=self.infer_forward.forward,
            gamma=self.gamma,
            epsilon_start=float(train["epsilon_start"]),
            epsilon_end=float(train["epsilon_end"]),
            epsilon_decay_env_steps=int(train["epsilon_decay_env_steps"]),
        )

        self.replay = UniformReplayBuffer(capacity=int(train["replay_capacity"]))
        self.sample_rng = np.random.Generator(np.random.PCG64(mix_seed(self.train_seed, 0x5A11)))
        self.model.train()

    # ------------------------------------------------------------------ #
    def _process_round(self, batch: Any, records: list[dict[str, Any]]) -> None:
        """Store transitions into replay, then run every due optimizer update."""
        train = self.cfg["training"]
        self.replay.add_batch(batch)
        warmup = int(train["replay_warmup_transitions"])
        every = int(train["train_every_env_steps"])
        due = (self.env_steps - warmup) // every if self.env_steps >= warmup else 0
        target_every = int(train["target_update_every_optimizer_steps"])
        batch_size = int(train["batch_size"])
        updates_before = self.optimizer_updates
        while self.optimizer_updates < due:
            sample = self.replay.sample(batch_size, self.sample_rng)
            # queue the CUDA-graph replays without a per-update host sync;
            # the loss of the last update of the round is sampled below.
            self.train_step.update(
                sample.states,
                sample.actions,
                sample.rewards,
                sample.next_states,
                sample.dones,
                sample.next_legal_masks,
                return_loss=False,
            )
            self.optimizer_updates += 1
            if self.optimizer_updates % target_every == 0:
                # hard target sync: copy online -> target in place (graphs read it)
                self.target.load_state_dict(self.model.state_dict())
                self.target_sync_count += 1
        n_new = self.optimizer_updates - updates_before
        if n_new > 0:
            loss = self.train_step.read_loss()
            self.loss_stats["sum"] += float(loss) * float(n_new)
            self.loss_stats["count"] += int(n_new)

    # ------------------------------------------------------------------ #
    def _current_epsilon(self) -> float:
        return float(self.rollout.epsilon())

    def _buffer_size(self) -> int:
        return int(len(self.replay))

    # ------------------------------------------------------------------ #
    def _algorithm_checkpoint_state(self) -> dict[str, Any]:
        return {
            "target_model_state": {k: v.detach().to("cpu").clone() for k, v in self.target.state_dict().items()},
            "replay_state": self.replay.state_dict(),
            "replay_sample_rng_state": self.sample_rng.bit_generator.state,
        }

    def _load_algorithm_checkpoint_state(self, ckpt: dict[str, Any]) -> None:
        target_state = ckpt.get("target_model_state")
        if target_state is not None:
            self.target.load_state_dict(target_state)
        self.replay.load_state_dict(ckpt["replay_state"])
        rng_state = ckpt.get("replay_sample_rng_state")
        if rng_state is not None:
            self.sample_rng.bit_generator.state = rng_state

    # ------------------------------------------------------------------ #
    def _algorithm_details(self) -> dict[str, Any]:
        train = self.cfg["training"]
        return {
            "optimizer": {
                "name": "RMSprop",
                "learning_rate": float(train["learning_rate"]),
                "alpha": float(train["alpha"]),
                "epsilon": float(train["epsilon"]),
                "momentum": float(train["momentum"]),
                "capturable_cuda_graph": bool(self.use_graph),
                "foreach": bool(self.use_graph),
            },
            "loss": "mean((Q_online(s,a) - y)^2); a* = argmax_{a' in A(s')} Q_online(s',a'); y = r + gamma*Q_target(s',a*), y=r if terminal",
            "gamma": float(self.gamma),
            "gamma_adaptation": "overrides the Atari 0.99 to the undiscounted 2048 objective; explicitly disclosed in the report",
            "reward_clipping": False,
            "replay_capacity": int(train["replay_capacity"]),
            "replay_sampling": "uniform with replacement; numpy PCG64 stream seeded from train_seed",
            "batch_size": int(train["batch_size"]),
            "replay_warmup_transitions": int(train["replay_warmup_transitions"]),
            "train_every_env_steps": int(train["train_every_env_steps"]),
            "target_update": "hard copy online -> target every 10,000 optimizer updates",
            "target_update_every_optimizer_steps": int(train["target_update_every_optimizer_steps"]),
            "epsilon_schedule": {
                "start": float(train["epsilon_start"]),
                "end": float(train["epsilon_end"]),
                "decay_env_steps": int(train["epsilon_decay_env_steps"]),
                "keyed_on": "valid environment actions (not episodes)",
            },
            "evaluation_epsilon": 0.0,
            "use_prioritized_replay": False,
            "use_dueling": False,
            "double_dqn": True,
            "n_step": 1,
            "snapshot": "single-process lock-step: all slots in a round use the current online weights; updates happen between rounds",
            "tie_break": "seeded SplitMix64 per slot (only advanced on exact ties)",
        }

    def _algorithm_summary(self) -> dict[str, Any]:
        return {
            "optimizer": "RMSprop",
            "replay_size_at_end": int(len(self.replay)),
            "dq_loss_mean": (
                float(self.loss_stats["sum"]) / float(self.loss_stats["count"])
                if self.loss_stats["count"]
                else None
            ),
        }


__all__ = ["FCCNNDoubleDQNTrainer"]
