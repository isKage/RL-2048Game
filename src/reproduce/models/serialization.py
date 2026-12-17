"""Checkpoint (de)serialisation for n-tuple value functions.

Implements the authoritative ``ntuple-v1`` ``.npz`` format from DEV_SPEC::

    weights      float64   (17, 50625) for TD-state/afterstate, or
                           (4, 17, 50625) for Q-learning (axis 0 = action)
    tuple_cells  int8      (17, 4) canonical config.TUPLE_CELLS
    num_values   int32     15
    tuple_length int32     4
    num_tuples   int32     17
    metadata     0-d unicode array holding a UTF-8 JSON string

Loading is tolerant: missing optional keys, missing metadata and unknown
metadata keys are accepted.  Writing is atomic (temporary file + replace) so
that a crash cannot leave a half-written cache checkpoint behind.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from src.reproduce import config
from .ntuple import NTupleNetwork, TupleLayout
from .q_functions import NUM_ACTIONS, QValueFunctions

#: Value of the ``format`` key written into every checkpoint.
CHECKPOINT_FORMAT = "ntuple-v1"
#: File suffix of every checkpoint.
CHECKPOINT_SUFFIX = ".npz"
#: Default value of the ``version`` metadata key.
DEFAULT_VERSION = "1.0.0"


class CheckpointError(ValueError):
    """Raised when a checkpoint is missing, unreadable or malformed."""


def _timestamp() -> str:
    """Local ISO-8601 timestamp used for ``created_at`` metadata."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(value: Any) -> Any:
    """JSON encoder fallback for numpy scalars/arrays, paths, enums, dataclasses."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return list(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _prepare_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Copy user metadata and fill the standard provenance keys."""
    meta: dict[str, Any] = dict(metadata) if metadata else {}
    if not meta.get("format"):
        meta["format"] = CHECKPOINT_FORMAT
    if not meta.get("network"):
        meta["network"] = config.NETWORK
    if not meta.get("created_at"):
        meta["created_at"] = _timestamp()
    if not meta.get("version"):
        meta["version"] = DEFAULT_VERSION
    return meta


def _resolve_save_path(path: str | Path) -> Path:
    """Resolve the destination path, appending ``.npz`` when missing."""
    target = Path(path)
    if target.exists() and target.is_dir():
        raise CheckpointError(f"checkpoint path is a directory: {target}")
    if target.suffix.lower() != CHECKPOINT_SUFFIX:
        target = target.with_name(target.name + CHECKPOINT_SUFFIX)
    return target


def _resolve_load_path(path: str | Path) -> Path:
    """Resolve an existing checkpoint path (tolerating a missing ``.npz`` suffix)."""
    candidate = Path(path)
    if candidate.is_dir():
        raise CheckpointError(f"expected a checkpoint file, got directory: {candidate}")
    if candidate.exists():
        return candidate
    if candidate.suffix.lower() != CHECKPOINT_SUFFIX:
        with_suffix = candidate.with_name(candidate.name + CHECKPOINT_SUFFIX)
        if with_suffix.exists():
            return with_suffix
    raise FileNotFoundError(f"checkpoint not found: {candidate}")


def _integer_root(value: int, power: int) -> int | None:
    """Return the integer ``c`` with ``c ** power == value``, or ``None``."""
    if power <= 0 or value <= 0:
        return None
    if power == 1:
        return value
    guess = int(round(value ** (1.0 / power)))
    for candidate in (guess - 1, guess, guess + 1):
        if candidate >= 2 and candidate ** power == value:
            return candidate
    return None


def _infer_layout(
    weights: np.ndarray,
    tuple_cells: Any = None,
    num_values: Any = None,
    tuple_length: Any = None,
) -> TupleLayout:
    """Build and validate a :class:`TupleLayout` from weights and stored arrays."""
    if weights.ndim == 3:
        if weights.shape[0] != NUM_ACTIONS:
            raise CheckpointError(
                f"Q-network weights must have {NUM_ACTIONS} action slices, got shape {weights.shape}"
            )
        num_tuples, tuple_weights = int(weights.shape[1]), int(weights.shape[2])
    elif weights.ndim == 2:
        num_tuples, tuple_weights = int(weights.shape[0]), int(weights.shape[1])
    else:
        raise CheckpointError(f"weights must be 2-D or 3-D, got shape {weights.shape}")

    if tuple_cells is not None:
        cells = np.asarray(tuple_cells, dtype=np.int8)
        if cells.ndim != 2:
            raise CheckpointError(f"tuple_cells must be 2-D (num_tuples, 4), got shape {cells.shape}")
        if cells.shape[0] != num_tuples:
            raise CheckpointError(
                f"tuple_cells has {cells.shape[0]} tuples but weights contain {num_tuples}"
            )
        length = int(cells.shape[1])
    else:
        length = int(tuple_length) if tuple_length is not None else config.TUPLE_LENGTH
        if (
            num_tuples == config.NUM_TUPLES
            and tuple_weights == config.TUPLE_WEIGHTS
            and length == config.TUPLE_LENGTH
        ):
            cells = np.asarray(config.TUPLE_CELLS, dtype=np.int8)
        else:
            raise CheckpointError(
                "cannot infer the tuple layout: checkpoint has no tuple_cells and "
                f"weights shape {weights.shape} does not match the standard network"
            )

    if num_values is not None:
        c = int(num_values)
    else:
        inferred = _integer_root(tuple_weights, length)
        if inferred is None:
            raise CheckpointError(
                f"cannot infer num_values from {tuple_weights} weights for {length}-tuples"
            )
        c = inferred

    try:
        layout = TupleLayout(tuple_cells=cells, num_values=c)
    except ValueError as exc:
        raise CheckpointError(f"invalid tuple layout in checkpoint: {exc}") from exc
    if layout.num_tuples != num_tuples or layout.tuple_weights != tuple_weights:
        raise CheckpointError(
            f"weights shape {weights.shape} does not match tuple layout {layout.describe()}"
        )
    return layout


def _extract_weights_and_layout(
    value_fn_or_weights: Any, metadata: dict[str, Any]
) -> tuple[np.ndarray, TupleLayout]:
    """Accept an NTupleNetwork, QValueFunctions, layout-aware object or raw array."""
    layout = getattr(value_fn_or_weights, "layout", None)
    weights = getattr(value_fn_or_weights, "weights", None)
    if isinstance(layout, TupleLayout) and weights is not None:
        array = np.asarray(weights, dtype=np.float64)
        expected_2d = (layout.num_tuples, layout.tuple_weights)
        expected_3d = (NUM_ACTIONS, layout.num_tuples, layout.tuple_weights)
        if array.shape not in (expected_2d, expected_3d):
            raise CheckpointError(
                f"weights shape {array.shape} is incompatible with layout {layout.describe()}"
            )
        return array, layout
    array = np.asarray(value_fn_or_weights, dtype=np.float64)
    layout = _infer_layout(
        array,
        tuple_cells=metadata.get("tuple_cells"),
        num_values=metadata.get("num_values"),
        tuple_length=metadata.get("tuple_length"),
    )
    return array, layout


def _write_npz_atomic(target: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write ``arrays`` to ``target`` atomically via a temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best-effort cleanup
                pass


def save_checkpoint(
    value_fn_or_weights: Any,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save an n-tuple value function (or raw weight array) as ``.npz``.

    Parameters
    ----------
    value_fn_or_weights:
        An :class:`~src.reproduce.models.ntuple.NTupleNetwork`, a
        :class:`~src.reproduce.models.q_functions.QValueFunctions`, or a raw float array
        of shape ``(17, 50625)`` / ``(4, 17, 50625)``.
    path:
        Destination file; ``.npz`` is appended when missing.  Parent
        directories are created.
    metadata:
        JSON-serialisable dictionary stored under the ``metadata`` array.
        Standard keys (``format``, ``network``, ``created_at``, ``version``)
        are filled in when absent; all caller keys are preserved.

    Returns
    -------
    Path
        The path actually written (with the ``.npz`` suffix).
    """
    meta = _prepare_metadata(metadata)
    weights, layout = _extract_weights_and_layout(value_fn_or_weights, meta)
    target = _resolve_save_path(path)
    metadata_array = np.array(json.dumps(meta, ensure_ascii=False, default=_json_default), dtype=str)
    arrays = {
        "weights": np.ascontiguousarray(weights, dtype=np.float64),
        "tuple_cells": np.ascontiguousarray(layout.tuple_cells, dtype=np.int8),
        "num_values": np.int32(layout.num_values),
        "tuple_length": np.int32(layout.tuple_length),
        "num_tuples": np.int32(layout.num_tuples),
        "metadata": metadata_array,
    }
    _write_npz_atomic(target, arrays)
    return target


def _decode_metadata(raw: Any) -> dict[str, Any]:
    """Decode the 0-d unicode metadata array tolerantly."""
    if raw is None:
        return {}
    try:
        array = np.asarray(raw)
        if array.ndim == 0:
            value: Any = array.item()
        elif array.size == 1:
            value = array.reshape(-1)[0].item()
        else:
            value = array.tolist()
    except Exception as exc:  # pragma: no cover - highly defensive
        return {"_metadata_error": f"cannot decode metadata array: {exc}"}
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            return {"_metadata_error": f"invalid JSON metadata: {exc}", "_raw_metadata": value}
        if isinstance(parsed, dict):
            return parsed
        return {"_raw_metadata": parsed}
    if isinstance(value, dict):
        return value
    return {"_raw_metadata": value}


def load_checkpoint(path: str | Path) -> tuple[NTupleNetwork | QValueFunctions, dict[str, Any]]:
    """Load an ``ntuple-v1`` checkpoint; return ``(value_function, metadata)``.

    A 2-D ``weights`` array yields an :class:`NTupleNetwork`; a 3-D array
    ``(4, 17, 50625)`` yields :class:`QValueFunctions`.  Missing optional
    arrays fall back to the standard layout; a missing/invalid metadata entry
    is tolerated and returns a dictionary (possibly empty).  Missing files
    raise :class:`FileNotFoundError`; unreadable or malformed checkpoints
    raise :class:`CheckpointError` with the offending path in the message.
    """
    resolved = _resolve_load_path(path)
    try:
        with np.load(resolved, allow_pickle=False) as archive:
            names = set(archive.files)
            if "weights" not in names:
                raise CheckpointError(
                    f"checkpoint {resolved} has no 'weights' array (found: {sorted(names)})"
                )
            weights = np.array(archive["weights"], dtype=np.float64, copy=True)
            tuple_cells = archive["tuple_cells"] if "tuple_cells" in names else None
            num_values = int(np.asarray(archive["num_values"]).item()) if "num_values" in names else None
            tuple_length = (
                int(np.asarray(archive["tuple_length"]).item()) if "tuple_length" in names else None
            )
            raw_metadata = archive["metadata"] if "metadata" in names else None
    except CheckpointError:
        raise
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise CheckpointError(f"failed to read checkpoint {resolved}: {exc}") from exc

    metadata = _decode_metadata(raw_metadata)
    layout = _infer_layout(
        weights, tuple_cells=tuple_cells, num_values=num_values, tuple_length=tuple_length
    )
    if weights.ndim == 3:
        value_fn: NTupleNetwork | QValueFunctions = QValueFunctions(layout=layout, weights=weights)
    else:
        value_fn = NTupleNetwork(layout=layout, weights=weights)
    return value_fn, metadata


def read_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Read only the metadata JSON of a checkpoint (weights are not loaded)."""
    resolved = _resolve_load_path(path)
    try:
        with np.load(resolved, allow_pickle=False) as archive:
            if "metadata" not in archive.files:
                if "weights" in archive.files:
                    return {}
                raise CheckpointError(
                    f"checkpoint {resolved} has neither metadata nor weights "
                    f"(found: {sorted(archive.files)})"
                )
            raw = archive["metadata"]
            return _decode_metadata(raw)
    except CheckpointError:
        raise
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise CheckpointError(f"failed to read checkpoint metadata from {resolved}: {exc}") from exc


def list_checkpoints(directory: str | Path) -> list[Path]:
    """List ``*.npz`` checkpoint files directly inside ``directory`` (sorted).

    Sub-directories (such as ``cache/``) are not scanned.  A missing directory
    yields an empty list; corrupt files are still listed and are skipped by
    callers that need valid metadata (e.g. the policy provider).
    """
    root = Path(directory)
    if not root.exists():
        return []
    if not root.is_dir():
        raise NotADirectoryError(f"checkpoint directory is not a directory: {root}")
    return sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() == CHECKPOINT_SUFFIX),
        key=lambda p: p.name.lower(),
    )


__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_SUFFIX",
    "CheckpointError",
    "DEFAULT_VERSION",
    "list_checkpoints",
    "load_checkpoint",
    "read_checkpoint_metadata",
    "save_checkpoint",
]
