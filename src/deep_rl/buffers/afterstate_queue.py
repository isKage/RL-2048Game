"""FIFO afterstate queue for FC-CNN + TD-afterstate.

The 2048 value-network literature uses a **FIFO queue without shuffling**: each
optimizer update consumes the next 1024 consecutive TD transitions in the order
the generators produced them (``batch1K`` rather than ``shuffle1K``).  No
priority, no random replay, no augmentation.

Each item is a compact TD transition ``(z_t, r_{t+1}, z_{t+1}, terminal)``:

* ``current_exponents``: 16 uint8 tile exponents of the afterstate ``z_t``;
* ``next_rewards``: float32 reward of the *next* action ``r_{t+1}``;
* ``next_exponents``: 16 uint8 exponents of ``z_{t+1}`` (zeros if terminal);
* ``terminal``: bool, True when the spawned state after ``z_t`` is terminal.

The trainer reconstructs the TD target from ``next_exponents`` / ``next_rewards``
under ``torch.no_grad()`` (``y = r_{t+1} + gamma V(z_{t+1})``, or 0 if terminal).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

N_CELLS = 16


@dataclass
class AfterstateQueueBatch:
    """Batch popped from the FIFO queue (contiguous, order preserved)."""

    current_exponents: np.ndarray  # (B, 16) uint8
    next_exponents: np.ndarray  # (B, 16) uint8
    next_rewards: np.ndarray  # (B,) float32
    terminal: np.ndarray  # (B,) bool


class AfterstateFIFOQueue:
    """Fixed-capacity ring buffer with strict FIFO order."""

    def __init__(self, capacity: int = 16384) -> None:
        if int(capacity) < 1024:
            raise ValueError("queue capacity must be at least one training batch (1024)")
        self.capacity = int(capacity)
        self.current = np.zeros((self.capacity, N_CELLS), dtype=np.uint8)
        self.next = np.zeros((self.capacity, N_CELLS), dtype=np.uint8)
        self.next_rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminal = np.zeros(self.capacity, dtype=np.bool_)
        self.head = 0  # read position
        self.tail = 0  # write position
        self.count = 0

    def __len__(self) -> int:
        return int(self.count)

    def clear(self) -> None:
        self.head = 0
        self.tail = 0
        self.count = 0

    # -- writing ----------------------------------------------------------- #
    def push_batch(self, batch: Any) -> None:
        """Append a :class:`TDAfterstateBatch` (or duck-typed arrays) to the FIFO."""
        cur = np.asarray(batch.current_exponents, dtype=np.uint8).reshape(-1, N_CELLS)
        nxt = np.asarray(batch.next_exponents, dtype=np.uint8).reshape(-1, N_CELLS)
        rew = np.asarray(batch.next_rewards, dtype=np.float32).reshape(-1)
        term = np.asarray(batch.terminal, dtype=np.bool_).reshape(-1)
        n = cur.shape[0]
        if n == 0:
            return
        if nxt.shape[0] != n or rew.shape[0] != n or term.shape[0] != n:
            raise ValueError("inconsistent transition batch lengths")
        if self.count + n > self.capacity:
            raise OverflowError(
                f"afterstate FIFO queue would overflow ({self.count} + {n} > {self.capacity}); "
                "the trainer must pop batches before pushing"
            )
        end = self.tail + n
        if end <= self.capacity:
            self.current[self.tail : end] = cur
            self.next[self.tail : end] = nxt
            self.next_rewards[self.tail : end] = rew
            self.terminal[self.tail : end] = term
        else:
            first = self.capacity - self.tail
            self.current[self.tail :] = cur[:first]
            self.next[self.tail :] = nxt[:first]
            self.next_rewards[self.tail :] = rew[:first]
            self.terminal[self.tail :] = term[:first]
            rest = n - first
            self.current[:rest] = cur[first:]
            self.next[:rest] = nxt[first:]
            self.next_rewards[:rest] = rew[first:]
            self.terminal[:rest] = term[first:]
        self.tail = end % self.capacity
        self.count += n

    # -- reading ----------------------------------------------------------- #
    def pop(self, n: int = 1024) -> AfterstateQueueBatch:
        """Pop the next ``n`` consecutive transitions in FIFO order."""
        n = int(n)
        if n <= 0:
            raise ValueError("pop size must be positive")
        if self.count < n:
            raise IndexError(f"queue has {self.count} transitions, cannot pop {n}")
        end = self.head + n
        if end <= self.capacity:
            cur = self.current[self.head : end].copy()
            nxt = self.next[self.head : end].copy()
            rew = self.next_rewards[self.head : end].copy()
            term = self.terminal[self.head : end].copy()
        else:
            first = self.capacity - self.head
            cur = np.concatenate([self.current[self.head :], self.current[: n - first]])
            nxt = np.concatenate([self.next[self.head :], self.next[: n - first]])
            rew = np.concatenate([self.next_rewards[self.head :], self.next_rewards[: n - first]])
            term = np.concatenate([self.terminal[self.head :], self.terminal[: n - first]])
        self.head = end % self.capacity
        self.count -= n
        return AfterstateQueueBatch(
            current_exponents=cur.astype(np.uint8, copy=False),
            next_exponents=nxt.astype(np.uint8, copy=False),
            next_rewards=rew.astype(np.float32, copy=False),
            terminal=term.astype(np.bool_, copy=False),
        )

    # -- persistence -------------------------------------------------------- #
    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": int(self.capacity),
            "current": self.current.copy(),
            "next": self.next.copy(),
            "next_rewards": self.next_rewards.copy(),
            "terminal": self.terminal.copy(),
            "head": int(self.head),
            "tail": int(self.tail),
            "count": int(self.count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError(
                f"queue state capacity {state['capacity']} != configured {self.capacity}"
            )
        self.current[:] = np.asarray(state["current"], dtype=np.uint8)
        self.next[:] = np.asarray(state["next"], dtype=np.uint8)
        self.next_rewards[:] = np.asarray(state["next_rewards"], dtype=np.float32)
        self.terminal[:] = np.asarray(state["terminal"], dtype=np.bool_)
        self.head = int(state["head"])
        self.tail = int(state["tail"])
        self.count = int(state["count"])
        if not (0 <= self.head < self.capacity and 0 <= self.tail <= self.capacity and 0 <= self.count <= self.capacity):
            raise ValueError("corrupt afterstate queue state")


__all__ = ["AfterstateFIFOQueue", "AfterstateQueueBatch"]
