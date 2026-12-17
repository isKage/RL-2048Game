"""Torch / CUDA-graph execution helpers for the Deep RL trainers.

The two training loops are GPU-bound but consist of many small kernels.  To get
acceptable throughput on a single consumer GPU while keeping the *exact*
algorithm and hyper-parameters of the specification, this module captures the
frozen-shape computations as CUDA graphs:

* ``GraphForward`` -- batched inference (greedy rollouts / evaluation) on a
  fixed ``max_batch`` buffer; accepts the Numba-encoded one-hot value buffer.
* ``TDAfterstateTrainStep`` -- one Adam update on a 1024-transition FIFO batch:
  ``V(z_t)`` forward, ``no_grad`` target forward on ``z_{t+1}``, MSE loss,
  backward, Adam step.
* ``DDQNTrainStep`` -- one RMSprop update on a 32-transition replay batch:
  online forward on ``s`` and ``s'``, ``no_grad`` target forward on ``s'``,
  masked online argmax + target gather, MSE loss, backward, RMSprop step.

Capturing a *training* graph needs the optimizer state tensors to exist first.
We initialise them with one zero-gradient step, snapshot parameters and
optimizer state, run the eager warm-up steps, restore the snapshot **in place**
(so captured tensor addresses stay valid), capture, and restore again.  The
captured graph therefore starts from exactly the state the eager training loop
would have been in.  On CPU (or if graph capture is unavailable) the same
computation runs eagerly through the same static buffers.
"""

from __future__ import annotations

import copy
import gc
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from .encoding import position_channels
from .interfaces import NUM_POSITION_CHANNELS

N_CELLS = 16
N_VALUE_CHANNELS = 16


# ---------------------------------------------------------------------------
# Global torch configuration
# ---------------------------------------------------------------------------
def configure_torch(
    *,
    tf32: bool = True,
    cudnn_benchmark: bool = True,
    num_threads: int = 1,
) -> dict[str, Any]:
    """Configure deterministic-ish, fast torch execution; return the settings."""
    if int(num_threads) > 0:
        torch.set_num_threads(int(num_threads))
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    return {
        "tf32": bool(tf32),
        "cudnn_benchmark": bool(cudnn_benchmark),
        "torch_num_threads": int(torch.get_num_threads()),
    }


# ---------------------------------------------------------------------------
# State snapshot / restore helpers
# ---------------------------------------------------------------------------
def clone_parameters(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


@torch.no_grad()
def restore_parameters(model: torch.nn.Module, snapshot: list[torch.Tensor]) -> None:
    for param, saved in zip(model.parameters(), snapshot):
        param.copy_(saved)


def clone_optimizer_state(optimizer: torch.optim.Optimizer) -> list[dict[str, Any]]:
    """Deep-copy every per-parameter state entry (aligned with ``opt.state`` order)."""
    snap: list[dict[str, Any]] = []
    for _param, state in optimizer.state.items():
        entry: dict[str, Any] = {}
        for name, value in state.items():
            if torch.is_tensor(value):
                entry[name] = value.detach().clone()
            else:
                entry[name] = copy.deepcopy(value)
        snap.append(entry)
    return snap


def restore_optimizer_state(optimizer: torch.optim.Optimizer, snapshot: list[dict[str, Any]]) -> None:
    """Restore optimizer state *in place* (keeps tensor addresses for graphs)."""
    for (_param, state), saved in zip(optimizer.state.items(), snapshot):
        for name, value in state.items():
            if name not in saved:
                continue
            target_value = saved[name]
            if torch.is_tensor(value) and torch.is_tensor(target_value):
                value.copy_(target_value)
            else:
                state[name] = copy.deepcopy(target_value)


def load_optimizer_state_dict_inplace(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any],
    *,
    device: str | torch.device | None = None,
) -> None:
    """Load a standard ``optimizer.state_dict()`` *in place*.

    ``optimizer.load_state_dict`` replaces the state tensors with new objects;
    that would break CUDA graphs captured against the existing optimizer-state
    buffers.  This helper copies every saved value into the already-existing
    state tensors instead (creating them only if absent), so captured training
    graphs stay valid after a resume.
    """
    params = [p for group in optimizer.param_groups for p in group["params"]]
    saved_state = state_dict.get("state", {})
    for idx, saved in saved_state.items():
        param = params[int(idx)]
        current = optimizer.state.get(param)
        if current is None:
            current = {}
            optimizer.state[param] = current
        for name, value in saved.items():
            if torch.is_tensor(value):
                tensor = value
                if device is not None:
                    tensor = tensor.to(device=device)
                if name in current and torch.is_tensor(current[name]) and current[name].shape == tensor.shape:
                    current[name].copy_(tensor)
                else:
                    current[name] = tensor.detach().clone()
            else:
                current[name] = copy.deepcopy(value)
    for group, saved_group in zip(optimizer.param_groups, state_dict.get("param_groups", [])):
        for key, value in saved_group.items():
            if key != "params":
                group[key] = copy.deepcopy(value)


def _zero_optimizer_step_counts(optimizer: torch.optim.Optimizer) -> None:
    """After a zero-gradient state-initialisation step, reset capturable step counters."""
    for state in optimizer.state.values():
        step = state.get("step")
        if torch.is_tensor(step):
            step.zero_()
        elif isinstance(step, int):
            state["step"] = 0


def initialise_optimizer_state(optimizer: torch.optim.Optimizer, params: list[torch.nn.Parameter]) -> None:
    """Create optimizer state tensors with a zero-gradient step (weights unchanged).

    Adam/RMSprop with zero gradients produce exactly zero updates, so parameter
    values do not move.  Capturable ``step`` counters are then reset to 0 so
    the first real update has the same bias-correction as a fresh optimizer.
    """
    for p in params:
        p.grad = torch.zeros_like(p)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    _zero_optimizer_step_counts(optimizer)


# ---------------------------------------------------------------------------
# Graph capture helper
# ---------------------------------------------------------------------------
def capture_cuda_graph(fn: Callable[[], None], *, warmup: int = 2) -> "torch.cuda.CUDAGraph":
    """Warm up ``fn`` on a side stream, then capture it into a CUDA graph."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(int(warmup)):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    return graph


def one_hot_value(exponents: torch.Tensor) -> torch.Tensor:
    """``(B, 16)`` integer exponents -> ``(B, 16, 4, 4)`` float32 one-hot value tensor."""
    onehot = F.one_hot(exponents.long(), N_VALUE_CHANNELS)  # (B, 16, 16) cell-major
    return onehot.permute(0, 2, 1).reshape(exponents.shape[0], N_VALUE_CHANNELS, 4, 4).float()


def _position_tensor(batch_size: int, device: torch.device) -> torch.Tensor:
    pos = torch.from_numpy(position_channels(batch_size))
    return pos.to(device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Inference graph
# ---------------------------------------------------------------------------
class GraphForward:
    """Fixed-batch inference wrapper around an FC-CNN (CUDA graph or eager)."""

    def __init__(
        self,
        model: torch.nn.Module,
        max_batch: int,
        *,
        device: str | torch.device = "cuda",
        use_graph: bool = True,
    ) -> None:
        self.model = model
        self.max_batch = int(max_batch)
        self.device = torch.device(device)
        self.use_graph = bool(use_graph) and self.device.type == "cuda"
        self.value_buf = torch.zeros(self.max_batch, 16, 4, 4, device=self.device, dtype=torch.float32)
        self.pos_buf = _position_tensor(self.max_batch, self.device)
        self._out: torch.Tensor | None = None
        self._graph: Any = None
        self.model.eval()
        if self.use_graph:
            with torch.inference_mode():
                for _ in range(3):
                    self._out = self.model(self.value_buf, self.pos_buf)
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._out = self.model(self.value_buf, self.pos_buf)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    self._out = self.model(self.value_buf, self.pos_buf)
                torch.cuda.synchronize()
                self._graph = graph

    def forward(self, value_np: np.ndarray, n: int) -> np.ndarray:
        """Run the network on the first ``n`` rows of the encoded value buffer."""
        n = int(n)
        src = np.ascontiguousarray(value_np, dtype=np.float32)
        if src.shape[0] not in (self.max_batch, n):
            if src.shape[0] < n:
                raise ValueError("value buffer has fewer rows than n")
        rows = src.shape[0] if src.shape[0] <= self.max_batch else self.max_batch
        self.value_buf[:rows].copy_(torch.from_numpy(src[:rows]))
        if self.use_graph:
            self._graph.replay()
        else:
            with torch.inference_mode():
                self._out = self.model(self.value_buf, self.pos_buf)
        out = self._out.detach().reshape(self.max_batch, -1)[:n].to("cpu", dtype=torch.float32).numpy()
        return out.copy()

    def forward_values(self, value_np: np.ndarray, n: int) -> np.ndarray:
        """Convenience for scalar V heads: returns shape ``(n,)``."""
        return self.forward(value_np, n).reshape(-1)


# ---------------------------------------------------------------------------
# TD-afterstate training step
# ---------------------------------------------------------------------------
class TDAfterstateTrainStep:
    """One Adam update on a 1024-transition afterstate batch (TD-afterstate)."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        batch_size: int = 1024,
        gamma: float = 1.0,
        device: str | torch.device = "cuda",
        use_graph: bool = True,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.device = torch.device(device)
        self.use_graph = bool(use_graph) and self.device.type == "cuda"
        b = self.batch_size
        self.cur_exps = torch.zeros(b, N_CELLS, dtype=torch.long, device=self.device)
        self.next_exps = torch.zeros(b, N_CELLS, dtype=torch.long, device=self.device)
        self.next_rewards = torch.zeros(b, dtype=torch.float32, device=self.device)
        self.terminal = torch.zeros(b, dtype=torch.bool, device=self.device)
        self.pos = _position_tensor(b, self.device)
        self._loss: torch.Tensor | None = None
        self._graph: Any = None
        self._warmed = False
        self._prepare_and_capture()

    def _compute(self) -> torch.Tensor:
        self.optimizer.zero_grad(set_to_none=True)
        cur_value = one_hot_value(self.cur_exps)
        next_value = one_hot_value(self.next_exps)
        current = self.model(cur_value, self.pos).reshape(-1)
        with torch.no_grad():
            nxt = self.model(next_value, self.pos).reshape(-1)
            y = self.next_rewards + self.gamma * nxt
            y = torch.where(self.terminal, torch.zeros_like(y), y)
        loss = 0.5 * torch.mean((current - y) ** 2)
        loss.backward()
        self.optimizer.step()
        return loss

    def _prepare_and_capture(self) -> None:
        self.model.train()
        params = list(self.model.parameters())
        initialise_optimizer_state(self.optimizer, params)
        param_snap = clone_parameters(self.model)
        state_snap = clone_optimizer_state(self.optimizer)
        if self.use_graph:
            # Warm up ONLY on the side stream that feeds the capture; mixing in
            # default-stream autograd warm-ups leaves stale AccumulateGrad
            # references that invalidate the capture (PyTorch raises here).
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._loss = self._compute()
            torch.cuda.current_stream().wait_stream(stream)
            restore_parameters(self.model, param_snap)
            restore_optimizer_state(self.optimizer, state_snap)
            self._loss = None
            gc.collect()
            torch.cuda.synchronize()
            try:  # torch >= 2.8: allow stale autograd stream references during capture
                torch.autograd.graph.set_override_stale_capture_stream(True)
            except AttributeError:  # pragma: no cover
                pass
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._loss = self._compute()
            torch.cuda.synchronize()
            restore_parameters(self.model, param_snap)
            restore_optimizer_state(self.optimizer, state_snap)
            self._graph = graph
        else:
            self._loss = self._compute()  # touch the path once
            restore_parameters(self.model, param_snap)
            restore_optimizer_state(self.optimizer, state_snap)
        self._warmed = True

    def update(
        self,
        cur_exponents: np.ndarray,
        next_exponents: np.ndarray,
        next_rewards: np.ndarray,
        terminal: np.ndarray,
    ) -> float:
        """Perform one optimizer update; return the mean loss (before the step)."""
        if cur_exponents.shape[0] != self.batch_size:
            raise ValueError(f"expected batch size {self.batch_size}, got {cur_exponents.shape[0]}")
        self.cur_exps.copy_(torch.from_numpy(np.ascontiguousarray(cur_exponents, dtype=np.int64)))
        self.next_exps.copy_(torch.from_numpy(np.ascontiguousarray(next_exponents, dtype=np.int64)))
        self.next_rewards.copy_(torch.from_numpy(np.ascontiguousarray(next_rewards, dtype=np.float32)))
        self.terminal.copy_(torch.from_numpy(np.ascontiguousarray(terminal, dtype=np.bool_)))
        if self.use_graph:
            self._graph.replay()
        else:
            self._loss = self._compute()
        return float(self._loss.detach().item())


# ---------------------------------------------------------------------------
# Double DQN training step
# ---------------------------------------------------------------------------
class DDQNTrainStep:
    """One RMSprop update on a 32-transition replay batch (Double DQN)."""

    def __init__(
        self,
        online: torch.nn.Module,
        target: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        batch_size: int = 32,
        gamma: float = 1.0,
        device: str | torch.device = "cuda",
        use_graph: bool = True,
    ) -> None:
        self.online = online
        self.target = target
        self.optimizer = optimizer
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.device = torch.device(device)
        self.use_graph = bool(use_graph) and self.device.type == "cuda"
        b = self.batch_size
        self.s_exps = torch.zeros(b, N_CELLS, dtype=torch.long, device=self.device)
        self.n_exps = torch.zeros(b, N_CELLS, dtype=torch.long, device=self.device)
        self.actions = torch.zeros(b, dtype=torch.long, device=self.device)
        self.rewards = torch.zeros(b, dtype=torch.float32, device=self.device)
        self.dones = torch.zeros(b, dtype=torch.bool, device=self.device)
        self.next_mask = torch.zeros(b, 4, dtype=torch.bool, device=self.device)
        self.pos = _position_tensor(b, self.device)
        self._loss: torch.Tensor | None = None
        self._graph: Any = None
        self._prepare_and_capture()

    def _compute(self) -> torch.Tensor:
        self.optimizer.zero_grad(set_to_none=True)
        s_val = one_hot_value(self.s_exps)
        n_val = one_hot_value(self.n_exps)
        stacked = torch.cat([s_val, n_val], dim=0)
        pos2 = torch.cat([self.pos, self.pos], dim=0)
        online_all = self.online(stacked, pos2)  # (2B, 4)
        q_s = online_all[: self.batch_size]
        q_next_online = online_all[self.batch_size :]
        with torch.no_grad():
            q_next_target = self.target(n_val, self.pos)  # (B, 4)
            masked = q_next_online.masked_fill(~self.next_mask, torch.finfo(q_next_online.dtype).min)
            a_star = masked.argmax(dim=1)
            a_star = torch.where(self.dones, torch.zeros_like(a_star), a_star)
            q_next = q_next_target.gather(1, a_star.unsqueeze(1)).squeeze(1)
            q_next = torch.where(self.dones, torch.zeros_like(q_next), q_next)
            y = self.rewards + self.gamma * q_next
        q_sa = q_s.gather(1, self.actions.unsqueeze(1)).squeeze(1)
        loss = torch.mean((q_sa - y) ** 2)
        loss.backward()
        self.optimizer.step()
        return loss

    def _prepare_and_capture(self) -> None:
        self.online.train()
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)
        params = list(self.online.parameters())
        initialise_optimizer_state(self.optimizer, params)
        param_snap = clone_parameters(self.online)
        state_snap = clone_optimizer_state(self.optimizer)
        if self.use_graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._loss = self._compute()
            torch.cuda.current_stream().wait_stream(stream)
            restore_parameters(self.online, param_snap)
            restore_optimizer_state(self.optimizer, state_snap)
            self._loss = None
            gc.collect()
            torch.cuda.synchronize()
            try:  # torch >= 2.8: allow stale autograd stream references during capture
                torch.autograd.graph.set_override_stale_capture_stream(True)
            except AttributeError:  # pragma: no cover
                pass
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._loss = self._compute()
            torch.cuda.synchronize()
            restore_parameters(self.online, param_snap)
            restore_optimizer_state(self.optimizer, state_snap)
            self._graph = graph
        else:
            self._loss = self._compute()
            restore_parameters(self.online, param_snap)
            restore_optimizer_state(self.optimizer, state_snap)

    def update(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        next_legal_masks: np.ndarray,
        *,
        return_loss: bool = True,
    ) -> float | None:
        """Perform one optimizer update; optionally return the mean squared TD loss.

        ``return_loss=False`` skips the host synchronisation of the loss value
        so that several graph replays can be queued back-to-back; the caller can
        read the last loss later with :meth:`read_loss`.
        """
        if states.shape[0] != self.batch_size:
            raise ValueError(f"expected batch size {self.batch_size}, got {states.shape[0]}")
        mask = np.asarray(next_legal_masks, dtype=np.bool_)
        done_arr = np.asarray(dones, dtype=np.bool_)
        nonterm = ~done_arr
        if np.any(nonterm) and np.any(mask[nonterm].sum(axis=1) == 0):
            raise ValueError(
                "environment consistency error: non-terminal next state without legal actions"
            )
        self.s_exps.copy_(torch.from_numpy(np.ascontiguousarray(states, dtype=np.int64)))
        self.n_exps.copy_(torch.from_numpy(np.ascontiguousarray(next_states, dtype=np.int64)))
        self.actions.copy_(torch.from_numpy(np.ascontiguousarray(actions, dtype=np.int64)))
        self.rewards.copy_(torch.from_numpy(np.ascontiguousarray(rewards, dtype=np.float32)))
        self.dones.copy_(torch.from_numpy(np.ascontiguousarray(done_arr, dtype=np.bool_)))
        self.next_mask.copy_(torch.from_numpy(np.ascontiguousarray(mask, dtype=np.bool_)))
        if self.use_graph:
            self._graph.replay()
        else:
            self._loss = self._compute()
        if not return_loss:
            return None
        return float(self._loss.detach().item())

    def read_loss(self) -> float:
        """Host-synchronise and return the loss of the most recent update."""
        return float(self._loss.detach().item())


__all__ = [
    "DDQNTrainStep",
    "GraphForward",
    "TDAfterstateTrainStep",
    "capture_cuda_graph",
    "clone_optimizer_state",
    "clone_parameters",
    "configure_torch",
    "initialise_optimizer_state",
    "load_optimizer_state_dict_inplace",
    "one_hot_value",
    "restore_optimizer_state",
    "restore_parameters",
]
