"""Pure TD target / loss helpers for the two Deep RL methods.

Kept free of environment and trainer state so that unit tests can verify the
exact target semantics in isolation (and so the trainers cannot drift):

* **TD-afterstate** (method A): the value network is ``V(z)`` over *afterstates*.
  For an afterstate ``z_t`` reached by action ``a_t`` from ``s_t`` the target is

      y_t = 0                                  if s_{t+1} is terminal
      y_t = r(s_{t+1}, a_{t+1}) + gamma V(z_{t+1})   otherwise

  where ``a_{t+1}`` is the greedy action at the spawned state ``s_{t+1}`` and
  ``z_{t+1}`` its deterministic afterstate.  The reward ``r_t`` of the *current*
  action is **not** part of ``V(z_t)`` (it is only used when selecting ``a_t``).
  ``V(z_t)`` is the prediction and ``y_t`` is the (stop-gradient) target.

* **Double DQN** (method B): online network selects ``a*`` at ``s'`` among the
  legal next actions; the target network evaluates it:

      a* = argmax_{a' in A(s')} Q_online(s', a')
      y  = r + gamma * Q_target(s', a*),   y = r if terminal

  Terminal transitions never run argmax; non-terminal transitions must carry at
  least one legal next action or an environmental consistency error is raised.
"""

from __future__ import annotations

from typing import Any

import torch


def td_afterstate_target(
    next_values: torch.Tensor,
    next_rewards: torch.Tensor,
    terminal: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Stop-gradient TD-afterstate target ``y`` (shape ``(B,)``).

    ``next_values`` is ``V(z_{t+1})``; ``next_rewards`` is the reward of the
    *next* action ``r(s_{t+1}, a_{t+1})``; terminal rows are set to exactly 0.
    """
    if next_values.shape != next_rewards.shape:
        raise ValueError("next_values and next_rewards must have the same shape")
    if terminal.shape != next_values.shape:
        raise ValueError("terminal mask must match next_values shape")
    next_values = next_values.reshape(-1)
    next_rewards = next_rewards.reshape(-1).to(next_values.dtype)
    terminal = terminal.reshape(-1).to(torch.bool)
    y = next_rewards + float(gamma) * next_values
    y = torch.where(terminal, torch.zeros_like(y), y)
    return y.detach()


def td_afterstate_loss(
    current_values: torch.Tensor,
    next_values: torch.Tensor,
    next_rewards: torch.Tensor,
    terminal: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Mean squared TD-afterstate loss ``0.5 * mean((V(z_t) - sg(y_t))^2)``."""
    current = current_values.reshape(-1)
    y = td_afterstate_target(next_values, next_rewards, terminal, gamma=gamma)
    if current.shape != y.shape:
        raise ValueError("current_values and target shapes differ")
    return 0.5 * torch.mean((current - y) ** 2)


def validate_next_legal_mask(
    next_legal_mask: torch.Tensor,
    done: torch.Tensor,
) -> None:
    """Raise if any non-terminal transition has no legal next action.

    ``next_legal_mask`` is a bool / 0-1 tensor of shape ``(B, 4)``; ``done`` is
    a bool tensor of shape ``(B,)``.  Terminal rows are allowed to have an
    all-false mask (the target never performs argmax on them).
    """
    mask = next_legal_mask.to(torch.bool)
    if mask.ndim != 2 or mask.shape[1] != 4:
        raise ValueError(f"next_legal_mask must be (B, 4), got {tuple(mask.shape)}")
    done_bool = done.to(torch.bool).reshape(-1)
    if done_bool.shape[0] != mask.shape[0]:
        raise ValueError("done and next_legal_mask batch sizes differ")
    non_terminal = ~done_bool
    if non_terminal.any():
        counts = mask[non_terminal].sum(dim=1)
        if (counts == 0).any():
            bad = int((counts == 0).sum().item())
            raise ValueError(
                f"environment consistency error: {bad} non-terminal next state(s) have no legal action"
            )


def double_dqn_target(
    q_next_online: torch.Tensor,
    q_next_target: torch.Tensor,
    rewards: torch.Tensor,
    done: torch.Tensor,
    next_legal_mask: torch.Tensor,
    gamma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Double DQN target and selected next actions.

    Returns ``(y, a_star)`` shape ``(B,)`` each.  ``a_star`` is the online
    network's greedy legal action for non-terminal rows and a placeholder ``0``
    for terminal rows (where no argmax is performed).  All target arithmetic is
    done inside ``torch.no_grad()`` and the returned ``y`` is detached.
    """
    if q_next_online.ndim != 2 or q_next_online.shape[1] != 4:
        raise ValueError(f"q_next_online must be (B, 4), got {tuple(q_next_online.shape)}")
    if q_next_target.shape != q_next_online.shape:
        raise ValueError("q_next_target shape must match q_next_online")
    batch = q_next_online.shape[0]
    rewards = rewards.reshape(-1).to(q_next_online.dtype)
    done_bool = done.to(torch.bool).reshape(-1)
    if rewards.shape[0] != batch or done_bool.shape[0] != batch:
        raise ValueError("rewards/done batch sizes differ from q tensors")
    mask = next_legal_mask.to(torch.bool).reshape(batch, 4)
    validate_next_legal_mask(mask, done_bool)

    with torch.no_grad():
        a_star = torch.zeros(batch, dtype=torch.long, device=q_next_online.device)
        non_terminal = ~done_bool
        if bool(non_terminal.any()):
            masked = q_next_online[non_terminal].masked_fill(
                ~mask[non_terminal], torch.finfo(q_next_online.dtype).min
            )
            a_star[non_terminal] = masked.argmax(dim=1)
        q_next = q_next_target.gather(1, a_star.unsqueeze(1)).squeeze(1)
        q_next = torch.where(non_terminal, q_next, torch.zeros_like(q_next))
        y = rewards + float(gamma) * q_next
    return y.detach(), a_star


def double_dqn_loss(
    q_sa: torch.Tensor,
    q_next_online: torch.Tensor,
    q_next_target: torch.Tensor,
    rewards: torch.Tensor,
    done: torch.Tensor,
    next_legal_mask: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Mean squared Double DQN loss for the taken actions ``q_sa``."""
    y, _ = double_dqn_target(q_next_online, q_next_target, rewards, done, next_legal_mask, gamma)
    q_sa = q_sa.reshape(-1)
    if q_sa.shape != y.shape:
        raise ValueError("q_sa and target shapes differ")
    return torch.mean((q_sa - y) ** 2)


def epsilon_for_env_steps(
    env_steps: int,
    *,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.1,
    decay_env_steps: int = 1_000_000,
) -> float:
    """Linear epsilon annealing on *valid environment actions* (not episodes)."""
    if decay_env_steps <= 0:
        return float(epsilon_end)
    frac = min(1.0, max(0.0, float(env_steps) / float(decay_env_steps)))
    return float(epsilon_start + (epsilon_end - epsilon_start) * frac)


__all__ = [
    "double_dqn_loss",
    "double_dqn_target",
    "epsilon_for_env_steps",
    "td_afterstate_loss",
    "td_afterstate_target",
    "validate_next_legal_mask",
]
