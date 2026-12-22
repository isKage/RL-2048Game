"""Checkpoint (de)serialisation for the stochastic_reward n-tuple models.

Checkpoint schema ``stochastic-reward-ntuple-v1`` -- an .npz archive with:

* ``weights`` -- (17, 50625) float64 U~ table for pbrs_td_afterstate;
* ``v_weights`` / ``u_weights`` -- (17, 50625) float64 tables for the two
  Coupled Dual-TD methods (pbrs_coupled_dual, asym_coupled_dual);
* ``tuple_cells`` -- the 17 x 4 tuple topology (int64);
* scalar shape fields ``num_values``, ``tuple_length``, ``num_tuples``;
* ``metadata`` -- JSON string: method, training progress, RNG state, history,
  final metrics, protocol config.

Saves are atomic (write to a sibling temp file, then os.replace) so an
interrupted write never corrupts the latest resumable checkpoint.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

CHECKPOINT_SCHEMA: str = "stochastic-reward-ntuple-v1"
METADATA_KEY: str = "metadata"
DUAL_METHODS: tuple[str, ...] = ("pbrs_coupled_dual", "asym_coupled_dual")


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp.npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez(tmp_name, **arrays)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return path


def _encode_metadata(metadata: dict[str, Any]) -> np.ndarray:
    text = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
    return np.array(text)


def _shape_fields(tuple_cells: np.ndarray) -> dict[str, np.ndarray]:
    tuple_cells = np.asarray(tuple_cells, dtype=np.int64)
    num_tuples, tuple_length = tuple_cells.shape
    return {
        "tuple_cells": tuple_cells,
        "num_tuples": np.int64(num_tuples),
        "tuple_length": np.int64(tuple_length),
        "num_values": np.int64(15),
    }


def save_checkpoint(
    path: str | Path,
    cfg_method: str,
    *,
    weights: np.ndarray | None = None,
    v_weights: np.ndarray | None = None,
    u_weights: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    tuple_cells: np.ndarray | None = None,
) -> Path:
    """Method-dispatching atomic checkpoint save used by the trainer."""
    metadata = dict(metadata or {})
    if tuple_cells is None:
        from .config import get_config

        tuple_cells = np.asarray(get_config(cfg_method).tuple_cells, dtype=np.int64)
    arrays: dict[str, np.ndarray] = {}
    if cfg_method == "pbrs_td_afterstate":
        if weights is None:
            weights = u_weights
        if weights is None:
            raise ValueError("pbrs_td_afterstate requires a weights array")
        w = np.ascontiguousarray(weights, dtype=np.float64)
        if w.ndim == 1:
            w = w.reshape(17, 50625)
        arrays["weights"] = w
    elif cfg_method in DUAL_METHODS:
        if v_weights is None or u_weights is None:
            raise ValueError(f"{cfg_method} requires both v_weights and u_weights")
        v = np.ascontiguousarray(v_weights, dtype=np.float64)
        u = np.ascontiguousarray(u_weights, dtype=np.float64)
        if v.ndim == 1:
            v = v.reshape(17, 50625)
        if u.ndim == 1:
            u = u.reshape(17, 50625)
        arrays["v_weights"] = v
        arrays["u_weights"] = u
    else:
        raise ValueError(f"unknown stochastic_reward method {cfg_method!r}")
    arrays.update(_shape_fields(tuple_cells))
    arrays[METADATA_KEY] = _encode_metadata(metadata)
    return _atomic_savez(Path(path), arrays)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a stochastic_reward checkpoint into a plain dictionary."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        files = set(archive.files)
        if METADATA_KEY not in files:
            raise ValueError(f"{path}: not a stochastic_reward checkpoint (missing metadata)")
        metadata = json.loads(str(archive[METADATA_KEY].item()))
        schema = metadata.get("schema")
        if schema != CHECKPOINT_SCHEMA:
            raise ValueError(f"{path}: unexpected checkpoint schema {schema!r}")
        method = metadata.get("method")
        tuple_cells = archive["tuple_cells"].astype(np.int64) if "tuple_cells" in files else None
        result: dict[str, Any] = {
            "schema": schema,
            "method": method,
            "metadata": metadata,
            "tuple_cells": tuple_cells,
            "weights": None,
            "v_weights": None,
            "u_weights": None,
        }
        if method == "pbrs_td_afterstate":
            result["weights"] = archive["weights"].astype(np.float64)
        elif method in DUAL_METHODS:
            result["v_weights"] = archive["v_weights"].astype(np.float64)
            result["u_weights"] = archive["u_weights"].astype(np.float64)
        else:
            raise ValueError(f"{path}: unknown method {method!r} in checkpoint metadata")
    return result


def read_metadata(path: str | Path) -> dict[str, Any]:
    """Read only the JSON metadata of a checkpoint (no weight copy)."""
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive[METADATA_KEY].item()))


__all__ = [
    "CHECKPOINT_SCHEMA",
    "DUAL_METHODS",
    "load_checkpoint",
    "read_metadata",
    "save_checkpoint",
]
