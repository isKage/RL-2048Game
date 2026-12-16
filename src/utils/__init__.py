"""Evaluation metrics, rollout evaluation and logging helpers for 2048 RL."""

from __future__ import annotations

from .evaluation import derive_game_seed, evaluate_agent, play_one_game
from .logging import (
    TRAIN_CSV_HEADER,
    TrainLogger,
    format_duration,
    load_json,
    read_training_csv,
    safe_name,
    save_json,
    timestamp,
)
from .metrics import EvalResult

__all__ = [
    "EvalResult",
    "TRAIN_CSV_HEADER",
    "TrainLogger",
    "derive_game_seed",
    "evaluate_agent",
    "format_duration",
    "load_json",
    "play_one_game",
    "read_training_csv",
    "safe_name",
    "save_json",
    "timestamp",
]
