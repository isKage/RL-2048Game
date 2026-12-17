"""Formal trainers for the two Deep RL methods."""

from .base import DeepRLTrainerBase
from .double_dqn_trainer import FCCNNDoubleDQNTrainer
from .fc_cnn_td_trainer import FCCNNTDAfterstateTrainer

TRAINER_CLASSES = {
    "fc_cnn_td_afterstate": FCCNNTDAfterstateTrainer,
    "fc_cnn_double_dqn": FCCNNDoubleDQNTrainer,
}


def create_trainer(method: str, cfg: dict, **kwargs):
    """Instantiate the trainer for ``method`` (config already validated)."""
    if method not in TRAINER_CLASSES:
        raise KeyError(f"unknown Deep RL method: {method!r}")
    return TRAINER_CLASSES[method](cfg, **kwargs)


__all__ = [
    "DeepRLTrainerBase",
    "FCCNNDoubleDQNTrainer",
    "FCCNNTDAfterstateTrainer",
    "TRAINER_CLASSES",
    "create_trainer",
]
