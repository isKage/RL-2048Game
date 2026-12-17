"""Inference / greedy policies for the two Deep RL methods.

Importing this package is lightweight: it does not import the trainers, replay
buffers or any training-side module.
"""

from .common import (
    load_inference_state,
    masked_argmax_scores,
    select_best_action,
    stable_board_seed,
    validate_legal_actions,
)
from .fc_cnn_double_dqn import FCCNNDoubleDQNAgent
from .fc_cnn_td_afterstate import FCCNNTDAfterstateAgent

__all__ = [
    "FCCNNDoubleDQNAgent",
    "FCCNNTDAfterstateAgent",
    "load_inference_state",
    "masked_argmax_scores",
    "select_best_action",
    "stable_board_seed",
    "validate_legal_actions",
]
