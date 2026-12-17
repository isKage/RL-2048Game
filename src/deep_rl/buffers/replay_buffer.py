"""Uniform experience replay for FC-CNN + Double DQN.

Capacity ``1,000,000`` transitions (Mnih et al., 2015).  Transitions are stored
in a compact ring buffer (raw exponent grids as ``uint8[16]``, small integer /
boolean fields, float32 reward) rather than as pre-expanded float32 one-hot
tensors, so the whole buffer is ~42 MB instead of many GB.  One-hot tensors are
materialised only for the sampled minibatch.

Transition tuple: ``(s, a, r, s', done, next_legal_mask)`` where ``s`` / ``s'``
are real states *after* the random spawn, and ``next_legal_mask[a']`` marks the
legal actions of ``s'`` (all False for terminal ``s'``).

Sampling is uniform with replacement from a caller-provided
``numpy.random.Generator`` (PCG64, seeded from the run seed).  The RNG state and
the ring buffer are saved in checkpoints so that a resumed run replays exactly
the same sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

N_CELLS = 16
N_ACTIONS = 4


@dataclass
class ReplayBufferSample:
    """A sampled minibatch of transitions (numpy, compact)."""

    states: np.ndarray  # (B, 16) uint8
    actions: np.ndarray  # (B,) int64
    rewards: np.ndarray  # (B,) float32
    next_states: np.ndarray  # (B, 16) uint8
    dones: np.ndarray  # (B,) bool
    next_legal_masks: np.ndarray  # (B, 4) bool


class UniformReplayBuffer:
    """FIFO ring buffer with uniform random sampling."""

    def __init__(self, capacity: int = 1_000_000) -> None:
        if int(capacity) < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = int(capacity)
        self.states = np.zeros((self.capacity, N_CELLS), dtype=np.uint8)
        self.next_states = np.zeros((self.capacity, N_CELLS), dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.uint8)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.bool_)
        self.next_masks = np.zeros((self.capacity, N_ACTIONS), dtype=np.bool_)
        self.write_pos = 0
        self.size = 0

    def __len__(self) -> int:
        return int(self.size)

    @property
    def transitions_seen(self) -> int:
        return int(self.write_pos)

    def add_batch(self, batch: Any) -> None:
        """Append a :class:`DoubleDQNBatch` (or duck-typed arrays)."""
        states = np.asarray(batch.states, dtype=np.uint8).reshape(-1, N_CELLS)
        actions = np.asarray(batch.actions, dtype=np.uint8).reshape(-1)
        rewards = np.asarray(batch.rewards, dtype=np.float32).reshape(-1)
        next_states = np.asarray(batch.next_states, dtype=np.uint8).reshape(-1, N_CELLS)
        dones = np.asarray(batch.dones, dtype=np.bool_).reshape(-1)
        next_masks = np.asarray(batch.next_legal_masks, dtype=np.bool_).reshape(-1, N_ACTIONS)
        n = states.shape[0]
        if n == 0:
            return
        if actions.shape[0] != n or rewards.shape[0] != n or next_states.shape[0] != n or dones.shape[0] != n or next_masks.shape[0] != n:
            raise ValueError("inconsistent replay batch lengths")
        cap = self.capacity
        if n > cap:
            # keep only the newest `cap` transitions
            states, actions, rewards, next_states, dones, next_masks = (
                states[-cap:],
                actions[-cap:],
                rewards[-cap:],
                next_states[-cap:],
                dones[-cap:],
                next_masks[-cap:],
            )
            n = cap
        end = self.write_pos + n
        if end <= cap:
            self._write(self.write_pos, end, states, actions, rewards, next_states, dones, next_masks)
        else:
            first = cap - self.write_pos
            self._write(self.write_pos, cap, states[:first], actions[:first], rewards[:first], next_states[:first], dones[:first], next_masks[:first])
            rest = n - first
            self._write(0, rest, states[first:], actions[first:], rewards[first:], next_states[first:], dones[first:], next_masks[first:])
        self.write_pos = end % cap
        self.size = min(self.size + n, cap)

    def _write(self, start, end, states, actions, rewards, next_states, dones, next_masks) -> None:
        self.states[start:end] = states
        self.actions[start:end] = actions
        self.rewards[start:end] = rewards
        self.next_states[start:end] = next_states
        self.dones[start:end] = dones
        self.next_masks[start:end] = next_masks

    def sample(self, batch_size: int, rng: np.random.Generator) -> ReplayBufferSample:
        """Uniformly sample ``batch_size`` transitions with replacement."""
        batch_size = int(batch_size)
        if self.size <= 0:
            raise ValueError("cannot sample from an empty replay buffer")
        indices = rng.integers(0, self.size, size=batch_size)
        return ReplayBufferSample(
            states=self.states[indices].copy(),
            actions=self.actions[indices].astype(np.int64),
            rewards=self.rewards[indices].copy(),
            next_states=self.next_states[indices].copy(),
            dones=self.dones[indices].copy(),
            next_legal_masks=self.next_masks[indices].copy(),
        )

    # -- persistence -------------------------------------------------------- #
    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": int(self.capacity),
            "states": self.states.copy(),
            "next_states": self.next_states.copy(),
            "actions": self.actions.copy(),
            "rewards": self.rewards.copy(),
            "dones": self.dones.copy(),
            "next_masks": self.next_masks.copy(),
            "write_pos": int(self.write_pos),
            "size": int(self.size),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError(
                f"replay state capacity {state['capacity']} != configured {self.capacity}"
            )
        self.states[:] = np.asarray(state["states"], dtype=np.uint8)
        self.next_states[:] = np.asarray(state["next_states"], dtype=np.uint8)
        self.actions[:] = np.asarray(state["actions"], dtype=np.uint8)
        self.rewards[:] = np.asarray(state["rewards"], dtype=np.float32)
        self.dones[:] = np.asarray(state["dones"], dtype=np.bool_)
        self.next_masks[:] = np.asarray(state["next_masks"], dtype=np.bool_)
        self.write_pos = int(state["write_pos"])
        self.size = int(state["size"])
        if not (0 <= self.write_pos < self.capacity and 0 <= self.size <= self.capacity):
            raise ValueError("corrupt replay buffer state")


__all__ = ["ReplayBufferSample", "UniformReplayBuffer"]
