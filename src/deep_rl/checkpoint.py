"""Atomic checkpoint / JSON / text helpers for the Deep RL runs.

A checkpoint is a plain ``dict`` saved with ``torch.save``.  It is *complete*
so that an interrupted run resumes the **same** run exactly (same seed,
counters, optimizer moments, RNG streams and replay/queue contents):

common keys
    format_version, method, algorithm, created_at, config, training_games,
    env_steps, generated_positions, optimizer_updates, wall_time_s, cpu_time_s,
    resume_count, resume_history, progress_rows, model_state, optimizer_state,
    rollout_state, buffer_state, extra
method-specific
    target_model_state (DDQN), optimizer_updates, target_sync_count ...
    replay_state (DDQN ring buffer + sampler RNG)
    queue_state (TD-afterstate FIFO afterstate queue)

All writes go to a temporary sibling file first and are then ``os.replace``d,
so a crash can never leave a half-written ``final.pt`` / ``latest.pt``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

CHECKPOINT_FORMAT_VERSION = 1


def _tmp_path(path: Path) -> Path:
    return path.with_name(path.name + f".tmp-{os.getpid()}")


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a checkpoint (``torch.save`` + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("format_version", CHECKPOINT_FORMAT_VERSION)
    payload.setdefault("saved_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    tmp = _tmp_path(path)
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | Path, map_location: Any = "cpu") -> dict[str, Any]:
    """Load a checkpoint written by :func:`save_checkpoint`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older torch without weights_only kwarg
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected checkpoint payload type: {type(payload)!r}")
    return payload


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)
    return path


def atomic_write_json(path: str | Path, data: Any, *, indent: int = 2) -> Path:
    return atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=indent, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot_torch_rng() -> dict[str, Any]:
    """Snapshot CPU (and CUDA if initialised) torch RNG states."""
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def restore_torch_rng(state: dict[str, Any] | None) -> None:
    if not state:
        return
    cpu = state.get("cpu")
    if cpu is not None:
        torch.set_rng_state(cpu)
    cuda = state.get("cuda")
    if cuda is not None and torch.cuda.is_available():
        for i, item in enumerate(cuda):
            if i < torch.cuda.device_count():
                torch.cuda.set_rng_state(item, i)


def numpy_rng_state(rng: np.random.Generator) -> dict[str, Any]:
    """JSON/pickle-friendly state of a numpy ``Generator``."""
    return rng.bit_generator.state


def restore_numpy_rng(rng: np.random.Generator, state: dict[str, Any]) -> None:
    rng.bit_generator.state = state


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "atomic_write_json",
    "atomic_write_text",
    "load_checkpoint",
    "numpy_rng_state",
    "read_json",
    "restore_numpy_rng",
    "restore_torch_rng",
    "save_checkpoint",
    "snapshot_torch_rng",
]
