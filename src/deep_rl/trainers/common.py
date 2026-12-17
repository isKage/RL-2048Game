"""Shared logging / timing / checkpoint utilities for the Deep RL trainers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from ..checkpoint import atomic_write_json, atomic_write_text
from ..config_io import dump_yaml_file, resolve_paths
from ..metrics import collect_hardware_info

# ---------------------------------------------------------------------------
# CSV schemas
# ---------------------------------------------------------------------------
PROGRESS_COLUMNS: tuple[str, ...] = (
    # -- required by the task specification -------------------------------
    "training_games",
    "env_steps",
    "generated_positions",
    "optimizer_updates",
    "eval_games",
    "winning_rate",
    "winning_rate_ci_low",
    "winning_rate_ci_high",
    "mean_total_score",
    "mean_total_score_ci_low",
    "mean_total_score_ci_high",
    "std_total_score",
    "median_total_score",
    "rate_2048",
    "rate_4096",
    "rate_8192",
    "rate_16384",
    "rate_32768",
    "train_cpu_time_s",
    "train_wall_time_s",
    # -- additional diagnostic columns (appended, documented in README) --
    "mean_episode_steps",
    "epsilon",
    "target_sync_count",
    "eval_wall_time_s",
    "eval_cpu_time_s",
    "resume_count",
    "max_tile",
    "loss_mean",
    "buffer_size",
)

EPISODE_COLUMNS: tuple[str, ...] = (
    "episode_index",
    "score",
    "max_tile",
    "reached_2048",
    "steps",
    "episode_wall_time_s",
)

EVALUATION_COLUMNS: tuple[str, ...] = (
    "checkpoint_game",
    "eval_seed",
    "score",
    "max_tile",
    "reached_2048",
    "steps",
)


# ---------------------------------------------------------------------------
# Config fingerprints
# ---------------------------------------------------------------------------
def config_fingerprint(cfg: dict[str, Any]) -> str:
    """Stable hash of the resolved configuration (ignores ``_meta``)."""
    payload = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolved_config_document(
    cfg: dict[str, Any],
    *,
    method: str,
    device: str,
    hardware: dict[str, Any],
    torch_settings: dict[str, Any],
    eval_seed_list_sha256: str,
    num_game_slots: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full ``config_resolved.yaml`` payload: fixed config + derived runtime info."""
    paths = resolve_paths(cfg)
    meta = cfg.get("_meta", {})
    doc = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    doc["resolved"] = {
        "method": method,
        "project_root": str(meta.get("project_root", paths["root"])),
        "config_path": str(meta.get("config_path", "")),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": device,
        "torch_settings": dict(torch_settings),
        "hardware": hardware,
        "evaluation_seed_list_sha256": eval_seed_list_sha256,
        "derived": {
            "game_slots": int(num_game_slots),
            "generator_workers": int(cfg["training"]["generator_workers"]),
            "games_per_worker": int(cfg["training"]["games_per_worker"]),
            "evaluation_seeds": {
                "base": int(cfg["experiment"]["eval_seed_base"]),
                "count": int(cfg["experiment"]["eval_games"]),
                "scheme": "eval_seed_base + i (i = 0 .. 999), identical for both methods",
                "sha256": eval_seed_list_sha256,
            },
            "paths": {k: str(v) for k, v in paths.items()},
            "config_sha256": config_fingerprint(cfg),
        },
        "notes": [
            "5 deterministic generator workers are implemented as 5 independent SplitMix64 streams;",
            "each worker owns games_per_worker concurrent game slots which advance in lock-step so",
            "that the shared GPU forward pass batches their evaluations.  This is an engineering",
            "throughput choice and does not change the game protocol or the algorithm hyper-parameters.",
        ],
    }
    if extra:
        doc["resolved"].update(extra)
    return doc


def write_resolved_config(path: Path, document: dict[str, Any]) -> None:
    dump_yaml_file(path, document)


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
class TimingStats:
    """Accumulated training / evaluation wall & CPU time across resumes.

    * ``train_*`` accumulates only training phases (rollout rounds + optimizer
      updates); evaluation and checkpoint I/O are excluded, matching the
      spirit of the 2014 "CPU time excludes evaluation".
    * ``eval_*`` accumulates greedy evaluation phases.
    * total times are measured end-to-end within each process segment and
      carried across resumes.
    """

    def __init__(self) -> None:
        self.train_wall = 0.0
        self.train_cpu = 0.0
        self.eval_wall = 0.0
        self.eval_cpu = 0.0
        self.save_wall = 0.0
        self.prior_total_wall = 0.0
        self.prior_total_cpu = 0.0
        self.segment_start_wall = time.perf_counter()
        self.segment_start_cpu = time.process_time()

    def add_train(self, wall: float, cpu: float) -> None:
        self.train_wall += float(wall)
        self.train_cpu += float(cpu)

    def add_eval(self, wall: float, cpu: float) -> None:
        self.eval_wall += float(wall)
        self.eval_cpu += float(cpu)

    def total_wall(self) -> float:
        return self.prior_total_wall + (time.perf_counter() - self.segment_start_wall)

    def total_cpu(self) -> float:
        return self.prior_total_cpu + (time.process_time() - self.segment_start_cpu)

    def state_dict(self) -> dict[str, Any]:
        return {
            "train_wall_time_s": float(self.train_wall),
            "train_cpu_time_s": float(self.train_cpu),
            "evaluation_wall_time_s": float(self.eval_wall),
            "evaluation_cpu_time_s": float(self.eval_cpu),
            "checkpoint_save_wall_time_s": float(self.save_wall),
            "total_wall_time_s": float(self.total_wall()),
            "total_cpu_time_s": float(self.total_cpu()),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.train_wall = float(state.get("train_wall_time_s", 0.0))
        self.train_cpu = float(state.get("train_cpu_time_s", 0.0))
        self.eval_wall = float(state.get("evaluation_wall_time_s", 0.0))
        self.eval_cpu = float(state.get("evaluation_cpu_time_s", 0.0))
        self.save_wall = float(state.get("checkpoint_save_wall_time_s", 0.0))
        self.prior_total_wall = float(state.get("total_wall_time_s", 0.0))
        self.prior_total_cpu = float(state.get("total_cpu_time_s", 0.0))
        self.segment_start_wall = time.perf_counter()
        self.segment_start_cpu = time.process_time()


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def _csv_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return int(bool(value))
    if isinstance(value, float):
        return repr(float(value))
    return value


def csv_rows_from_dicts(rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for row in rows:
        out.append([_csv_value(row.get(col, "")) for col in columns])
    return out


def write_csv_rows(path: Path, columns: Sequence[str], rows: Iterable[dict[str, Any]], *, header: bool = True) -> None:
    """Atomically (re)write a CSV file from dict rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import io

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    if header:
        writer.writerow(columns)
    writer.writerows(csv_rows_from_dicts(rows, columns))
    atomic_write_text(path, buffer.getvalue())


def append_csv_rows(path: Path, columns: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    """Append rows to an existing CSV (writes the header if the file is new/empty)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not path.exists()) or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if need_header:
            writer.writerow(columns)
        writer.writerows(csv_rows_from_dicts(rows, columns))


def count_csv_rows(path: Path) -> int:
    """Number of data rows in a CSV file (0 if missing)."""
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def ensure_csv_truncated(path: Path, columns: Sequence[str], expected_rows: int) -> int:
    """Make ``path`` contain exactly ``expected_rows`` data rows (for resume).

    Extra rows (written after the last checkpoint before a crash) are dropped;
    if fewer rows exist than the checkpoint records, the log is inconsistent
    and a ``RuntimeError`` is raised.
    """
    path = Path(path)
    if expected_rows < 0:
        raise ValueError("expected_rows must be non-negative")
    if not path.exists():
        if expected_rows == 0:
            write_csv_rows(path, columns, [])
            return 0
        raise RuntimeError(f"log file {path} is missing but {expected_rows} rows are expected")
    with path.open("r", encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    data_lines = lines[1:] if lines else []
    if len(data_lines) < expected_rows:
        raise RuntimeError(
            f"log file {path} has {len(data_lines)} rows but checkpoint expects {expected_rows}"
        )
    if len(data_lines) > expected_rows:
        keep = lines[: expected_rows + 1]
        tmp = path.with_suffix(path.suffix + f".trunc-{os.getpid()}")
        tmp.write_text("".join(keep), encoding="utf-8")
        os.replace(tmp, path)
    return expected_rows


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def state_dict_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """CPU copies of a model's state dict (portable checkpoints)."""
    return {name: tensor.detach().to("cpu").clone() for name, tensor in model.state_dict().items()}


def collect_run_hardware() -> dict[str, Any]:
    return collect_hardware_info()


__all__ = [
    "EPISODE_COLUMNS",
    "EVALUATION_COLUMNS",
    "PROGRESS_COLUMNS",
    "TimingStats",
    "append_csv_rows",
    "config_fingerprint",
    "count_csv_rows",
    "csv_rows_from_dicts",
    "ensure_csv_truncated",
    "read_csv_rows",
    "resolved_config_document",
    "state_dict_cpu",
    "write_csv_rows",
    "write_resolved_config",
]
