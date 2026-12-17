"""Deep RL extensions for the completed 2014 2048 n-tuple reproduction.

This package is *add-only*: nothing here modifies the original 2014 project
(``config.py``, ``src/reproduce/agents``, ``src/reproduce/training``, ``GAME/`` ...).  It implements
two new methods on top of the existing game engine / public interfaces:

* ``fc_cnn_td_afterstate`` -- Wang & Matsuzaki (2022) FC-CNN + Global Embedding
  value network trained with the 2048 value-network *TD-afterstate* objective
  (Matsuzaki, 2021).
* ``fc_cnn_double_dqn`` -- the same FC-CNN Global Embedding backbone with a
  shared four-action Q head, trained with Double DQN (van Hasselt et al., 2016)
  using the classic DQN Atari stabilisation settings (Mnih et al., 2015),
  adapted to 2048 as documented in ``configs/deep_rl``.

Sub-packages
------------
interfaces      structural ports (``GameEnvPort`` / ``PlayerPort``) and value objects
config_io       YAML config loading, validation and resolved-config writing
encoding        one-hot tile / position feature encoding used by FC-CNN
models          FC-CNN + Global Embedding network
env_adapter     fast adapter around the existing 2014 game kernels + GAME engine
rollout         lock-step batched rollouts for 5 deterministic generator streams
buffers         FIFO afterstate queue and uniform experience replay
agents          inference / greedy policy wrappers (also serve as PlayerPort)
trainers        formal 500,000-game training loops, evaluation and logging
checkpoint      atomic checkpoint save/load (model, optimizer, RNG, buffers)
metrics         Wilson / bootstrap confidence intervals and summary metrics
evaluation      greedy 1,000-game evaluation on the fixed evaluation seed list
ui_adapter      GAME PolicyProvider that exposes Deep RL checkpoints to the UI
reporting       plots / tables / LaTeX reports (kept apart from model core)
"""

from __future__ import annotations

__all__ = ["METHODS", "METHOD_TD_AFTERSTATE", "METHOD_DOUBLE_DQN"]

#: Registry names used across configs, logs, checkpoints and report scripts.
METHOD_TD_AFTERSTATE = "fc_cnn_td_afterstate"
METHOD_DOUBLE_DQN = "fc_cnn_double_dqn"
METHODS = (METHOD_TD_AFTERSTATE, METHOD_DOUBLE_DQN)
