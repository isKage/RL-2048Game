"""Checkpoint (de)serialisation for the post-decision n-tuple models.

Checkpoint schema ``post-decision-ntuple-v1`` -- an `.npz` archive with:

* ``weights``        -- (17, 50625) float64 U table (td_afterstate);
* ``v_weights`` / ``u_weights`` -- (17, 50625) float64 tables (td_coupled_dual);
* ``tuple_cells``    -- the 17 x 4 tuple topology (int64);
* scalar shape fields ``num_values``, ``tuple_length``, ``num_tuples``;
* ``metadata``      -- JSON string: method, training progress, RNG state, history,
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

CHECKPOINT_SCHEMA: str = "post-decision-ntuple-v1"
METADATA_KEY: str = "metadata"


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


def save_afterstate_checkpoint(
    path: str | Path,
    weights: np.ndarray,
    metadata: dict[str, Any],
    tuple_cells: np.ndarray,
) -> Path:
    """Save one td_afterstate checkpoint (single U table)."""
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if weights.ndim == 1:
        weights = weights.reshape(17, 50625)
    arrays = {"weights": weights, **_shape_fields(tuple_cells), METADATA_KEY: _encode_metadata(metadata)}
    return _atomic_savez(Path(path), arrays)


def save_coupled_dual_checkpoint(
    path: str | Path,
    v_weights: np.ndarray,
    u_weights: np.ndarray,
    metadata: dict[str, Any],
    tuple_cells: np.ndarray,
) -> Path:
    """Save one td_coupled_dual checkpoint (V table + U table)."""
    v_weights = np.ascontiguousarray(v_weights, dtype=np.float64)
    u_weights = np.ascontiguousarray(u_weights, dtype=np.float64)
    if v_weights.ndim == 1:
        v_weights = v_weights.reshape(17, 50625)
    if u_weights.ndim == 1:
        u_weights = u_weights.reshape(17, 50625)
    arrays = {
        "v_weights": v_weights,
        "u_weights": u_weights,
        **_shape_fields(tuple_cells),
        METADATA_KEY: _encode_metadata(metadata),
    }
    return _atomic_savez(Path(path), arrays)


def save_checkpoint(
    path: str | Path,
    cfg_method: str,
    weights: np.ndarray | None = None,
    v_weights: np.ndarray | None = None,
    u_weights: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    tuple_cells: np.ndarray | None = None,
) -> Path:
    """Method-dispatching checkpoint save used by the trainer."""
    metadata = dict(metadata or {})
    if tuple_cells is None:
        from .config import get_config

        tuple_cells = np.asarray(get_config(cfg_method).tuple_cells, dtype=np.int64)
    if cfg_method == "td_afterstate":
        if weights is None:
            weights = u_weights
        return save_afterstate_checkpoint(path, weights, metadata, tuple_cells)
    if cfg_method == "td_coupled_dual":
        return save_coupled_dual_checkpoint(path, v_weights, u_weights, metadata, tuple_cells)
    raise ValueError(f"unknown post_decision method {cfg_method!r}")


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a post-decision checkpoint into a plain dictionary.

    Returns keys: schema, method, weights (afterstate only), v_weights,
    u_weights, tuple_cells, metadata.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        files = set(archive.files)
        if METADATA_KEY not in files:
            raise ValueError(f"{path}: not a post-decision checkpoint (missing metadata)")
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
        if method == "td_afterstate":
            result["weights"] = archive["weights"].astype(np.float64)
        elif method == "td_coupled_dual":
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
    "load_checkpoint",
    "read_metadata",
    "save_afterstate_checkpoint",
    "save_checkpoint",
    "save_coupled_dual_checkpoint",
]
