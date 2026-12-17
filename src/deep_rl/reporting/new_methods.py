"""Load, validate and audit the two new Deep RL method logs.

Inputs per method (all written by the training code, read-only for us):

* ``training_progress.csv`` — 51 rows (0, ~10k, ..., 500,000 training games);
* ``evaluation_episodes.csv`` — 51 checkpoints × 1,000 evaluation games;
* ``run_summary.json`` — hardware / timing / final metrics / seeds / protocol;
* ``config_resolved.yaml`` — effective fixed configuration;
* ``final.pt`` — final checkpoint (existence / size / hash recorded only).

For the final checkpoint (and, by default, for every checkpoint on the curve)
all evaluation metrics are recomputed from the episode-level CSV using the
exact functions of :mod:`src.deep_rl.metrics` (Wilson interval for the winning
rate; percentile bootstrap with 10,000 resamples and fixed seed 20261216 for
the average total score).  The recomputation is compared field-by-field with
the logged values; mismatches are reported as validation errors.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.formatting import format_cfg_value, short_hash  # noqa: E402
from src.deep_rl.reporting.io_utils import (  # noqa: E402
    ensure_dir,
    file_record,
    read_csv_rows,
    read_json,
    resolve_path,
    sha256_file,
    write_json,
)
from src.deep_rl.reporting.paths import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    DEFAULT_CONFIG_DIR,
    DEFAULT_LOG_ROOT,
    EXPECTED_CHECKPOINTS,
    EXPECTED_EVAL_GAMES,
    EXPECTED_EVAL_INTERVAL,
    EXPECTED_TRAIN_RUNS,
    EXPECTED_TRAINING_GAMES,
    METHODS,
    METHODS_META,
    PROJECT_ROOT,
    method_info,
    relpath,
)
from src.deep_rl.reporting.stats import (  # noqa: E402
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CONFIDENCE,
    recompute_evaluation_metrics,
    within_tolerance,
)

#: Columns required for the recomputation / validation.  Other documented
#: columns are parsed when present; their absence is only a warning.
REQUIRED_PROGRESS_COLUMNS: tuple[str, ...] = (
    "training_games",
    "eval_games",
    "winning_rate",
    "winning_rate_ci_low",
    "winning_rate_ci_high",
    "mean_total_score",
    "mean_total_score_ci_low",
    "mean_total_score_ci_high",
    "train_cpu_time_s",
    "train_wall_time_s",
)

OPTIONAL_PROGRESS_COLUMNS: tuple[str, ...] = (
    "env_steps",
    "generated_positions",
    "optimizer_updates",
    "std_total_score",
    "median_total_score",
    "rate_2048",
    "rate_4096",
    "rate_8192",
    "rate_16384",
    "rate_32768",
    "mean_episode_steps",
    "epsilon",
)

REQUIRED_EPISODE_COLUMNS: tuple[str, ...] = (
    "checkpoint_game",
    "eval_seed",
    "score",
    "max_tile",
    "reached_2048",
    "steps",
)

#: Metric fields recomputed from evaluation episodes and compared with logs.
#: Note: ``training_progress.csv``'s ``mean_episode_steps`` column is the
#: *training* episode mean (written by the trainer from training episode stats,
#: see ``src/deep_rl/trainers/base.py::_make_progress_row``), not the evaluation
#: mean.  It is therefore deliberately NOT audited against the evaluation
#: episodes; the evaluation-game-level mean/median steps are recomputed and
#: reported separately (``final_evaluation.json`` / supplementary table).
AUDIT_FIELDS: tuple[str, ...] = (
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
)

#: Fields that must be present and finite in the final logged row.
FINAL_REQUIRED_FIELDS: tuple[str, ...] = (
    "winning_rate",
    "winning_rate_ci_low",
    "winning_rate_ci_high",
    "mean_total_score",
    "mean_total_score_ci_low",
    "mean_total_score_ci_high",
    "eval_games",
    "train_cpu_time_s",
    "train_wall_time_s",
)

#: Numeric fields of ``run_summary.final_metrics`` compared to recomputation.
SUMMARY_COMPARE_FIELDS: tuple[str, ...] = AUDIT_FIELDS + ("max_tile", "eval_games")

#: Keys expected (per the agreed run_summary schema); missing keys are printed
#: as warnings rather than failing the report.
EXPECTED_SUMMARY_KEYS: tuple[str, ...] = (
    "method",
    "algorithm",
    "seed",
    "config",
    "hardware",
    "timing",
    "final_metrics",
    "n_train_runs",
    "eval_seed_list_sha256",
    "eval_seed_base",
    "protocol",
    "resume_count",
    "final_checkpoint",
)

_RATE_FIELDS = {
    "winning_rate",
    "winning_rate_ci_low",
    "winning_rate_ci_high",
    "rate_2048",
    "rate_4096",
    "rate_8192",
    "rate_16384",
    "rate_32768",
}
_SCORE_FIELDS = {"mean_total_score", "std_total_score", "median_total_score"}
_SCORE_CI_FIELDS = {"mean_total_score_ci_low", "mean_total_score_ci_high"}
_STEP_FIELDS = {"mean_episode_steps", "median_episode_steps"}


@dataclass(frozen=True)
class Tolerance:
    """Absolute tolerances for comparing recomputed and logged values."""

    rate_abs: float
    score_abs: float
    score_ci_abs: float
    steps_abs: float

    def limit(self, field_name: str) -> float:
        if field_name in _RATE_FIELDS:
            return self.rate_abs
        if field_name in _SCORE_FIELDS:
            return self.score_abs
        if field_name in _SCORE_CI_FIELDS:
            return self.score_ci_abs
        if field_name in _STEP_FIELDS:
            return self.steps_abs
        return 0.0


#: Generated from the same code as CSV logging; allows CSV rounding to ~6 dp.
CSV_TOLERANCE = Tolerance(rate_abs=2e-6, score_abs=0.02, score_ci_abs=0.1, steps_abs=1e-3)
#: run_summary.json stores the same floats as the recomputation (should be ~1e-12).
SUMMARY_TOLERANCE = Tolerance(rate_abs=1e-6, score_abs=1e-2, score_ci_abs=0.1, steps_abs=1e-4)


class NewMethodValidationError(ValueError):
    """Raised when the new-method logs fail structural or numerical validation."""


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)

    def check(self, name: str, ok: bool, detail: Any = None) -> bool:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    @property
    def ok(self) -> bool:
        return not self.errors and all(item["ok"] for item in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "checks_total": len(self.checks),
            "checks_passed": sum(1 for item in self.checks if item["ok"]),
            "checks": self.checks,
        }


@dataclass(frozen=True)
class NewCurvePoint:
    """One checkpoint row of ``training_progress.csv`` (+ episode audit fields)."""

    training_games: int
    eval_games: int
    env_steps: int | None = None
    generated_positions: int | None = None
    optimizer_updates: int | None = None
    winning_rate: float | None = None
    winning_rate_ci_low: float | None = None
    winning_rate_ci_high: float | None = None
    mean_total_score: float | None = None
    mean_total_score_ci_low: float | None = None
    mean_total_score_ci_high: float | None = None
    std_total_score: float | None = None
    median_total_score: float | None = None
    rate_2048: float | None = None
    rate_4096: float | None = None
    rate_8192: float | None = None
    rate_16384: float | None = None
    rate_32768: float | None = None
    train_cpu_time_s: float | None = None
    train_wall_time_s: float | None = None
    mean_episode_steps: float | None = None
    epsilon: float | None = None

    @property
    def games_k(self) -> float:
        return self.training_games / 1000.0

    def to_flat_row(self, method: str, label: str) -> dict[str, Any]:
        row: dict[str, Any] = {
            "method": method,
            "label": label,
            "training_games": self.training_games,
            "eval_games": self.eval_games,
        }
        for name in (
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
            "mean_episode_steps",
            "epsilon",
        ):
            row[name] = getattr(self, name)
        return row


@dataclass
class MethodData:
    """Validated data plus evidence for one new Deep RL method."""

    method: str
    meta: dict[str, Any]
    log_dir: Path
    project_root: Path
    points: list[NewCurvePoint]
    final_point: NewCurvePoint
    recomputed: dict[str, Any]
    final_metrics: dict[str, Any]
    run_summary: dict[str, Any]
    config: dict[str, Any]
    config_source: str
    timing: dict[str, Any]
    hardware: dict[str, Any]
    eval_seeds: list[int]
    eval_seed_hash: dict[str, Any]
    eval_checkpoint_games: list[int]
    final_checkpoint: dict[str, Any]
    curve_audit: dict[str, Any]
    summary_comparison: dict[str, Any]
    validation: ValidationReport
    provenance: dict[str, dict[str, Any]]
    ci_settings: dict[str, Any]
    missing_summary_keys: list[str]
    final_episodes: dict[str, list[Any]] = field(repr=False)
    planned_training_games: int = EXPECTED_TRAINING_GAMES
    early_stopped: bool = False
    early_stop: dict[str, Any] = field(default_factory=dict)
    run_status: str = "completed"
    best_checkpoint: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return str(self.meta["label"])

    @property
    def full_label(self) -> str:
        return str(self.meta["full_label"])

    @property
    def n_train_runs(self) -> int:
        return int(self.run_summary.get("n_train_runs", self.run_summary.get("training_runs", 1)) or 1)

    @property
    def training_games(self) -> int:
        return int(self.final_point.training_games)

    @property
    def eval_games(self) -> int:
        return int(self.final_point.eval_games)

    @property
    def n_checkpoints(self) -> int:
        return len(self.points)

    @property
    def is_early_stopped(self) -> bool:
        return bool(self.early_stopped)


@dataclass(frozen=True)
class EpisodeGroup:
    checkpoint_game: int
    seeds: tuple[int, ...]
    scores: tuple[float, ...]
    max_tiles: tuple[int, ...]
    reached_2048: tuple[bool, ...]
    steps: tuple[int, ...]
    n: int


# ---------------------------------------------------------------------------
# Small parse helpers
# ---------------------------------------------------------------------------
def _opt_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        value = float(raw)
        return value if math.isfinite(value) else None
    text = str(raw).strip()
    if text == "" or text.lower() in {"nan", "none", "null", "na", "n/a", "--"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _req_float(raw: Any, field_name: str, context: str) -> float:
    value = _opt_float(raw)
    if value is None:
        raise ValueError(f"{context}: {field_name} is not a finite number ({raw!r})")
    return value


def _req_int(raw: Any, field_name: str, context: str) -> int:
    value = _opt_float(raw)
    if value is None or not float(value).is_integer():
        raise ValueError(f"{context}: {field_name} is not an integer ({raw!r})")
    return int(value)


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"cannot parse boolean from {raw!r}")


def _dig(data: Any, *path: str, default: Any = None) -> Any:
    current = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _gradient_key(mapping: Mapping[str, Any] | None, *names: str) -> Any:
    if not mapping:
        return None
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


# ---------------------------------------------------------------------------
# Hardware formatting
# ---------------------------------------------------------------------------
def _format_bytes(num_bytes: Any) -> str | None:
    try:
        value = float(num_bytes)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    gib = value / (1024.0 ** 3)
    if gib >= 1.0:
        return f"{gib:.1f} GiB"
    return f"{value / (1024.0 ** 2):.0f} MiB"


def summarize_hardware(
    raw: Any,
    *,
    device: Any = None,
    device_name: Any = None,
) -> dict[str, Any]:
    """Turn the run_summary ``hardware`` dict into report-friendly facts."""
    hw: dict[str, Any] = raw if isinstance(raw, dict) else {}
    gpu = hw.get("gpu") if isinstance(hw.get("gpu"), dict) else {}
    smi = hw.get("nvidia_smi") if isinstance(hw.get("nvidia_smi"), dict) else {}

    cpu_name = hw.get("cpu_name") or hw.get("cpu") or None
    if isinstance(cpu_name, dict):
        cpu_name = cpu_name.get("name")
    cpu_cores = hw.get("cpu_logical_cores") or hw.get("cpu_cores")
    mem_gib = None
    try:
        if hw.get("total_memory_bytes"):
            mem_gib = round(float(hw["total_memory_bytes"]) / (1024.0 ** 3), 1)
    except (TypeError, ValueError):
        mem_gib = None

    gpu_name = device_name or gpu.get("name") or smi.get("name") or hw.get("gpu_name")
    gpu_mem = None
    if gpu.get("total_memory_mib"):
        try:
            gpu_mem = f"{float(gpu['total_memory_mib']):,.0f} MiB"
        except (TypeError, ValueError):
            gpu_mem = None
    if gpu_mem is None and gpu.get("total_memory_bytes"):
        gpu_mem = _format_bytes(gpu["total_memory_bytes"])
    if gpu_mem is None and smi.get("memory_total_mib"):
        try:
            gpu_mem = f"{float(smi['memory_total_mib']):,.0f} MiB"
        except (TypeError, ValueError):
            gpu_mem = None
    driver = smi.get("driver_version") or hw.get("driver_version") or gpu.get("driver_version")

    software: dict[str, str] = {}
    for key, label in (
        ("python_version", "Python"),
        ("torch_version", "PyTorch"),
        ("cuda_version", "CUDA"),
        ("cudnn_version", "cuDNN"),
        ("numpy_version", "NumPy"),
        ("numba_version", "Numba"),
    ):
        value = hw.get(key)
        if value not in (None, ""):
            software[label] = str(value)
    software_text = "; ".join(f"{label} {value}" for label, value in software.items())
    platform_text = hw.get("platform") or hw.get("system")

    device_text = str(device) if device not in (None, "") else None
    effective_gpu_name = gpu_name or (device_name if device_name else None)

    parts: list[str] = []
    if cpu_name:
        text = str(cpu_name)
        extras: list[str] = []
        if cpu_cores:
            extras.append(f"{cpu_cores} logical cores")
        if mem_gib:
            extras.append(f"{mem_gib} GiB RAM")
        if extras:
            text += " (" + ", ".join(extras) + ")"
        parts.append("CPU: " + text)
    if effective_gpu_name:
        gpu_text = str(effective_gpu_name)
        extras = []
        if gpu_mem and str(gpu_mem) not in gpu_text:
            extras.append(str(gpu_mem))
        if driver:
            extras.append(f"driver {driver}")
        if extras:
            gpu_text += " (" + ", ".join(extras) + ")"
        parts.append("GPU: " + gpu_text)
    elif device_text and device_text.lower() in {"cpu"}:
        parts.append("GPU: none (CPU-only run)")
    if software_text:
        parts.append("Software: " + software_text)
    if platform_text:
        parts.append("OS: " + str(platform_text))

    text = "; ".join(parts) if parts else ""
    return {
        "available": bool(hw),
        "cpu_name": str(cpu_name) if cpu_name else None,
        "cpu_logical_cores": cpu_cores,
        "ram_gib": mem_gib,
        "gpu_name": str(effective_gpu_name) if effective_gpu_name else None,
        "gpu_memory": gpu_mem,
        "gpu_driver": str(driver) if driver else None,
        "software": software,
        "software_text": software_text or None,
        "platform": str(platform_text) if platform_text else None,
        "device": device_text,
        "device_name": str(device_name) if device_name else (str(gpu_name) if gpu_name else None),
        "text": text,
        "raw": hw,
    }


def format_device_short(hardware: Mapping[str, Any], config: Mapping[str, Any] | None = None) -> str:
    """Short device label for compact timing tables."""
    raw_device = hardware.get("device")
    if raw_device is None and config:
        raw_device = _dig(config, "runtime", "device")
    device = str(raw_device or "").strip().lower()
    gpu = hardware.get("gpu_name") or hardware.get("device_name")
    if device == "cuda" or (device and device.startswith("cuda")):
        return "GPU (CUDA)"
    if device == "cpu":
        return "CPU"
    if gpu:
        return "GPU"
    return "见 run_summary"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping using the project's YAML fallback (PyYAML optional)."""
    try:
        from src.deep_rl.config_io import load_yaml_file  # local import; core helper

        data = load_yaml_file(path)
        return data if isinstance(data, dict) else {}
    except Exception:
        # Minimal fallback: let the caller continue with an empty config rather
        # than failing the whole report on a YAML oddity.
        return {}


def _config_check(
    report: ValidationReport,
    config: Mapping[str, Any],
    *,
    summary: Mapping[str, Any],
    method: str,
) -> None:
    """Validate fixed protocol values in the resolved config (warnings/errors)."""

    def expect(path: tuple[str, ...], expected: Any, *, required: bool = True) -> Any:
        actual = _dig(config, *path)
        if actual is None:
            if required:
                report.warn(f"config: missing {'.'.join(path)} (expected {expected!r})")
            return None
        try:
            ok = actual == expected or (
                isinstance(expected, (int, float))
                and not isinstance(actual, bool)
                and abs(float(actual) - float(expected)) < 1e-12
            )
        except (TypeError, ValueError):
            ok = False
        report.check(f"config.{'.'.join(path)}", ok, {"expected": expected, "actual": actual})
        if not ok:
            report.error(f"config.{'.'.join(path)}={actual!r}, expected {expected!r}")
        return actual

    expect(("experiment", "training_games"), EXPECTED_TRAINING_GAMES)
    expect(("experiment", "training_runs"), EXPECTED_TRAIN_RUNS)
    expect(("experiment", "eval_games"), EXPECTED_EVAL_GAMES)
    expect(("experiment", "eval_interval_games"), EXPECTED_EVAL_INTERVAL)
    expect(("environment", "board_size"), 4, required=False)
    expect(("environment", "continue_after_2048"), True, required=False)
    expect(("environment", "terminal_when_no_legal_actions"), True, required=False)
    expect(("environment", "reward_shaping"), False, required=False)
    expect(("environment", "reward_clipping"), False, required=False)
    expect(("environment", "gamma"), 1.0, required=False)
    if method == "fc_cnn_double_dqn":
        expect(("training", "algorithm"), "double_dqn", required=False)
        expect(("training", "double_dqn"), True, required=False)
        expect(("training", "use_prioritized_replay"), False, required=False)
        expect(("training", "use_dueling"), False, required=False)
        expect(("training", "n_step"), 1, required=False)
        expect(("training", "evaluation_epsilon"), 0.0, required=False)
    else:
        expect(("training", "algorithm"), "td_afterstate", required=False)
        expect(("training", "restart"), False, required=False)
        expect(("training", "jump_start"), False, required=False)
        expect(("training", "symmetry_augmentation"), False, required=False)
        expect(("training", "n_step"), 1, required=False)
        expect(("runtime", "device"), "cuda", required=False)


def _resolve_run_protocol(
    summary: Mapping[str, Any],
    config: Mapping[str, Any],
    report: ValidationReport,
) -> dict[str, Any]:
    """Resolve planned/actual training games and the early-stop metadata.

    The formal protocol plans 500,000 games per method.  A run may be
    explicitly early-stopped (here: Double DQN at 250,000 games, authorised by
    the user) with ``planned_training_games=500000``,
    ``training_games=completed_games=250000``, ``status="early_stopped"`` and
    an ``early_stop`` block.  Both cases are handled here without weakening the
    per-checkpoint / final-CI validation.
    """
    early_block = summary.get("early_stop") if isinstance(summary.get("early_stop"), dict) else {}
    status = str(summary.get("status") or "").strip()
    status_lower = status.lower()

    def _to_int(raw: Any) -> int | None:
        value = _opt_float(raw)
        return int(round(value)) if value is not None else None

    planned = _to_int(summary.get("planned_training_games"))
    if planned is None:
        planned = _to_int(early_block.get("planned_games"))
    if planned is None:
        planned = _to_int(_dig(config, "experiment", "training_games"))
    if planned is None:
        planned = _to_int(_dig(config, "resolved", "experiment", "training_games"))
    actual = _to_int(summary.get("completed_games"))
    if actual is None:
        actual = _to_int(summary.get("training_games"))
    if planned is None:
        planned = EXPECTED_TRAINING_GAMES
        report.warn("run_summary: planned_training_games missing; assuming planned=500,000")
    if actual is None:
        actual = planned
        report.warn("run_summary: completed_games/training_games missing; assuming actual=planned")

    stopped_at = _to_int(early_block.get("stopped_at_games"))
    early_flag = (
        bool(summary.get("early_stopped"))
        or status_lower in {"early_stopped", "early-stopped", "early stop"}
        or (stopped_at is not None and stopped_at < planned)
        or (bool(early_block) and actual < planned)
    )
    return {
        "planned_training_games": int(planned),
        "actual_training_games": int(actual),
        "early_stopped": bool(early_flag),
        "status": status,
        "status_lower": status_lower,
        "early_stop": early_block,
        "early_stop_stopped_at_games": stopped_at,
        "early_stop_authorized_by": early_block.get("authorized_by"),
        "early_stop_reason": early_block.get("reason"),
        "early_stop_decided_at": early_block.get("decided_at"),
    }


def _validate_run_protocol(
    report: ValidationReport,
    meta: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> int:
    """Validate planned/actual games and early-stop consistency; return #rows."""
    planned = int(meta["planned_training_games"])
    actual = int(meta["actual_training_games"])
    early = bool(meta["early_stopped"])
    status_lower = str(meta["status_lower"])
    early_block = meta.get("early_stop") or {}

    report.check(
        "run.planned_training_games_is_500k",
        planned == EXPECTED_TRAINING_GAMES,
        {"planned": planned, "expected": EXPECTED_TRAINING_GAMES},
    )
    if planned != EXPECTED_TRAINING_GAMES:
        report.error(f"planned training games={planned}, expected {EXPECTED_TRAINING_GAMES}")

    grid_ok = actual > 0 and actual % EXPECTED_EVAL_INTERVAL == 0
    report.check("run.actual_games_on_10k_grid", grid_ok, actual)
    if not grid_ok:
        report.error(
            f"actual training games={actual} is not a positive multiple of {EXPECTED_EVAL_INTERVAL}"
        )
    n_expected = max(1, actual // EXPECTED_EVAL_INTERVAL + 1)

    if early:
        shorter = 0 < actual < planned
        report.check("run.early_stopped_before_plan", shorter, {"actual": actual, "planned": planned})
        if not shorter:
            report.error(
                f"run marked early_stopped but actual training games={actual} vs planned={planned}"
            )
        flag_ok = bool(summary.get("early_stopped")) or status_lower in {"early_stopped", "early-stopped"}
        report.check("run.early_stopped_flag", flag_ok, {"early_stopped": summary.get("early_stopped"), "status": meta["status"]})
        if not flag_ok:
            report.warn(
                "run_summary has early-stop markers but neither early_stopped=true nor status='early_stopped'"
            )
        if status_lower not in {"early_stopped", "early-stopped"}:
            report.warn(f"run_summary.status={meta['status']!r} for an early-stopped run (expected 'early_stopped')")
        if early_block:
            for key, expected_value in (("stopped_at_games", actual), ("planned_games", planned)):
                raw = early_block.get(key)
                value = _opt_float(raw)
                ok = value is not None and int(round(value)) == expected_value
                report.check(
                    f"run.early_stop.{key}",
                    ok,
                    {"expected": expected_value, "actual": raw},
                )
                if not ok:
                    report.error(f"run_summary.early_stop.{key}={raw!r}, expected {expected_value}")
            authorized_by = early_block.get("authorized_by")
            report.check(
                "run.early_stop.authorized_by_present",
                authorized_by not in (None, ""),
                authorized_by,
            )
            if authorized_by in (None, ""):
                report.warn("run_summary.early_stop.authorized_by missing")
            for key in ("hyperparameters_changed", "checkpoint_selected_by_score"):
                if key in early_block:
                    ok = early_block.get(key) is False
                    report.check(f"run.early_stop.{key}_is_false", ok, early_block.get(key))
                    if not ok:
                        report.error(
                            f"run_summary.early_stop.{key}={early_block.get(key)!r}; early stop must not "
                            "change hyper-parameters or select a checkpoint by score"
                        )
        else:
            report.warn("run_summary.early_stop block missing for an early-stopped run")
    else:
        full = actual == planned == EXPECTED_TRAINING_GAMES
        report.check("run.completed_full_500k_budget", full, {"actual": actual, "planned": planned})
        if not full:
            report.error(
                f"run is not marked early_stopped but actual={actual}, planned={planned}; expected 500,000"
            )
        if status_lower not in {"completed", ""}:
            report.error(f"run_summary.status={meta['status']!r}, expected 'completed'")
        if early_block:
            report.warn("run_summary.early_stop present but run is not marked early_stopped")
    return n_expected


# ---------------------------------------------------------------------------
# Seed-list hash candidates
# ---------------------------------------------------------------------------
def seed_hash_candidates(seeds: Sequence[int]) -> dict[str, str]:
    """Several plausible canonical serialisations of the fixed seed list."""
    ordered = [int(seed) for seed in seeds]
    sorted_seeds = sorted(ordered)
    candidates: dict[str, str] = {}
    for label, seq in (("ordered", ordered), ("sorted", sorted_seeds)):
        comma = ",".join(str(seed) for seed in seq)
        newline = "\n".join(str(seed) for seed in seq)
        for suffix, text in (
            ("comma", comma),
            ("comma_newline", comma + "\n"),
            ("newline", newline),
            ("newline_trailing", newline + "\n"),
            ("space", " ".join(str(seed) for seed in seq)),
            ("json", json.dumps(seq)),
            ("json_compact", json.dumps(seq, separators=(",", ":"))),
        ):
            candidates[f"{label}_{suffix}"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return candidates


def _verify_seed_hash(
    seeds: Sequence[int],
    expected_hash: Any,
    report: ValidationReport,
) -> dict[str, Any]:
    candidates = seed_hash_candidates(seeds)
    expected = str(expected_hash).strip().lower() if expected_hash not in (None, "") else None
    matched = [name for name, digest in candidates.items() if expected and digest == expected]
    result = {
        "expected_sha256": expected,
        "computed_matched_form": matched[0] if matched else None,
        "matched_forms": matched,
        "verified": bool(expected and matched),
        "candidate_forms": sorted({name.split("_", 1)[1] for name in candidates}),
    }
    if expected is None:
        report.warn("run_summary: eval_seed_list_sha256 missing; could not verify seed-list hash")
    elif not matched:
        report.warn(
            "run_summary: eval_seed_list_sha256 could not be reproduced from any candidate "
            "serialisation of the evaluation seed list"
        )
    else:
        report.check("run_summary.eval_seed_list_sha256", True, result["computed_matched_form"])
    return result


# ---------------------------------------------------------------------------
# Progress / episodes parsing
# ---------------------------------------------------------------------------
def _parse_progress(
    path: Path,
    report: ValidationReport,
    *,
    expected_training_games: int = EXPECTED_TRAINING_GAMES,
    expected_rows: int = EXPECTED_CHECKPOINTS,
) -> tuple[list[NewCurvePoint], dict[str, Any]]:
    fieldnames, rows = read_csv_rows(path)
    fields_set = set(fieldnames)
    missing_required = [name for name in REQUIRED_PROGRESS_COLUMNS if name not in fields_set]
    for name in missing_required:
        report.error(f"training_progress.csv: missing required column {name!r}")
    missing_optional = [name for name in OPTIONAL_PROGRESS_COLUMNS if name not in fields_set]
    for name in missing_optional:
        report.warn(f"training_progress.csv: optional column {name!r} missing")
    if missing_required:
        raise NewMethodValidationError("; ".join(report.errors))

    points: list[NewCurvePoint] = []
    parse_errors: list[str] = []
    for line_no, raw in enumerate(rows, start=2):
        context = f"training_progress.csv line {line_no}"
        try:
            training_games = _req_int(raw.get("training_games"), "training_games", context)
            eval_games = _req_int(raw.get("eval_games"), "eval_games", context)
        except ValueError as exc:
            parse_errors.append(str(exc))
            continue
        optional_ints: dict[str, int | None] = {}
        for name in ("env_steps", "generated_positions", "optimizer_updates"):
            value = _opt_float(raw.get(name))
            if value is None:
                optional_ints[name] = None
            elif float(value).is_integer():
                optional_ints[name] = int(value)
            else:
                parse_errors.append(f"{context}: {name} is not an integer ({raw.get(name)!r})")
                optional_ints[name] = None

        def opt(name: str) -> float | None:
            return _opt_float(raw.get(name))

        point = NewCurvePoint(
            training_games=training_games,
            eval_games=eval_games,
            env_steps=optional_ints["env_steps"],
            generated_positions=optional_ints["generated_positions"],
            optimizer_updates=optional_ints["optimizer_updates"],
            winning_rate=opt("winning_rate"),
            winning_rate_ci_low=opt("winning_rate_ci_low"),
            winning_rate_ci_high=opt("winning_rate_ci_high"),
            mean_total_score=opt("mean_total_score"),
            mean_total_score_ci_low=opt("mean_total_score_ci_low"),
            mean_total_score_ci_high=opt("mean_total_score_ci_high"),
            std_total_score=opt("std_total_score"),
            median_total_score=opt("median_total_score"),
            rate_2048=opt("rate_2048"),
            rate_4096=opt("rate_4096"),
            rate_8192=opt("rate_8192"),
            rate_16384=opt("rate_16384"),
            rate_32768=opt("rate_32768"),
            train_cpu_time_s=opt("train_cpu_time_s"),
            train_wall_time_s=opt("train_wall_time_s"),
            mean_episode_steps=opt("mean_episode_steps"),
            epsilon=opt("epsilon"),
        )
        points.append(point)

    if parse_errors:
        for message in parse_errors[:10]:
            report.error(message)

    # -- grid: 0 .. actual final games; intermediate games may overshoot 10k slightly
    n = len(points)
    report.check("progress.row_count", n == expected_rows, {"rows": n, "expected": expected_rows})
    if n != expected_rows:
        report.error(
            f"training_progress.csv has {n} rows, expected {expected_rows} "
            f"for final training_games={expected_training_games}"
        )
    if points:
        report.check("progress.first_games", points[0].training_games == 0, points[0].training_games)
        if points[0].training_games != 0:
            report.error(f"first training_games={points[0].training_games}, expected 0")
        report.check(
            "progress.final_games",
            points[-1].training_games == expected_training_games,
            points[-1].training_games,
        )
        if points[-1].training_games != expected_training_games:
            report.error(
                f"final training_games={points[-1].training_games}, expected {expected_training_games}"
            )
        games = [point.training_games for point in points]
        monotonic = all(b > a for a, b in zip(games, games[1:]))
        report.check("progress.strictly_increasing", monotonic, games[-3:])
        if not monotonic:
            report.error("training_games is not strictly increasing")
        offsets: list[int] = []
        grid_ok = True
        for k, game in enumerate(games):
            nominal = k * EXPECTED_EVAL_INTERVAL
            offset = game - nominal
            if k == 0:
                continue
            if k == len(games) - 1:
                continue
            offsets.append(offset)
            if offset < 0 or offset >= EXPECTED_EVAL_INTERVAL:
                grid_ok = False
                report.error(
                    f"training_progress row {k + 1}: training_games={game} is not on the expected "
                    f"~{EXPECTED_EVAL_INTERVAL} grid (nominal {nominal}, offset {offset})"
                )
        report.check(
            "progress.grid_approximately_10k",
            grid_ok,
            {"max_offset": max(offsets) if offsets else 0, "min_offset": min(offsets) if offsets else 0},
        )
        eval_games_values = sorted({p.eval_games for p in points})
        report.check(
            "progress.eval_games_all_1000",
            eval_games_values == [EXPECTED_EVAL_GAMES],
            eval_games_values,
        )
        if eval_games_values != [EXPECTED_EVAL_GAMES]:
            report.error(f"progress eval_games values {eval_games_values}, expected [{EXPECTED_EVAL_GAMES}]")

    grid_info = {
        "rows": n,
        "expected_rows": expected_rows,
        "expected_training_games": expected_training_games,
        "training_games": [p.training_games for p in points],
        "offsets_from_nominal": [
            p.training_games - k * EXPECTED_EVAL_INTERVAL for k, p in enumerate(points)
        ],
    }
    return points, grid_info


def _parse_eval_episodes(
    path: Path,
    points: Sequence[NewCurvePoint],
    report: ValidationReport,
) -> dict[int, EpisodeGroup]:
    fieldnames, rows = read_csv_rows(path)
    fields_set = set(fieldnames)
    missing = [name for name in REQUIRED_EPISODE_COLUMNS if name not in fields_set]
    for name in missing:
        report.error(f"evaluation_episodes.csv: missing required column {name!r}")
    if missing:
        raise NewMethodValidationError("; ".join(report.errors))

    grouped: dict[int, dict[str, list[Any]]] = {}
    row_errors: list[str] = []
    for line_no, raw in enumerate(rows, start=2):
        context = f"evaluation_episodes.csv line {line_no}"
        try:
            checkpoint_game = _req_int(raw.get("checkpoint_game"), "checkpoint_game", context)
            seed = _req_int(raw.get("eval_seed"), "eval_seed", context)
            score = _req_float(raw.get("score"), "score", context)
            max_tile = _req_int(raw.get("max_tile"), "max_tile", context)
            reached = _parse_bool(raw.get("reached_2048"))
            steps = _req_int(raw.get("steps"), "steps", context)
        except (ValueError, TypeError) as exc:
            row_errors.append(str(exc))
            continue
        if score < 0 or not math.isfinite(score):
            row_errors.append(f"{context}: invalid score {score!r}")
            continue
        if max_tile < 2 or (max_tile & (max_tile - 1)) != 0:
            row_errors.append(f"{context}: max_tile={max_tile} is not a power of two >= 2")
            continue
        if steps < 1:
            row_errors.append(f"{context}: steps={steps} < 1")
            continue
        if reached != (max_tile >= 2048):
            row_errors.append(
                f"{context}: reached_2048={reached} inconsistent with max_tile={max_tile}"
            )
            continue
        bucket = grouped.setdefault(
            checkpoint_game,
            {"seeds": [], "scores": [], "max_tiles": [], "reached": [], "steps": []},
        )
        bucket["seeds"].append(seed)
        bucket["scores"].append(score)
        bucket["max_tiles"].append(max_tile)
        bucket["reached"].append(reached)
        bucket["steps"].append(steps)

    if row_errors:
        for message in row_errors[:10]:
            report.error(message)
        report.error(f"evaluation_episodes.csv: {len(row_errors)} malformed row(s)")

    expected_games = [p.training_games for p in points]
    actual_games = sorted(grouped)
    report.check(
        "episodes.checkpoint_grid_matches_progress",
        actual_games == expected_games,
        {
            "episode_checkpoints": len(actual_games),
            "progress_checkpoints": len(expected_games),
            "missing": sorted(set(expected_games) - set(actual_games))[:10],
            "extra": sorted(set(actual_games) - set(expected_games))[:10],
        },
    )
    if actual_games != expected_games:
        report.error(
            "evaluation_episodes.csv checkpoint_game values do not match training_progress.csv "
            f"training_games one-to-one (episode groups={len(actual_games)}, progress rows={len(expected_games)}, "
            f"missing={sorted(set(expected_games) - set(actual_games))[:5]}, "
            f"extra={sorted(set(actual_games) - set(expected_games))[:5]})"
        )
        raise NewMethodValidationError("; ".join(report.errors))

    groups: dict[int, EpisodeGroup] = {}
    size_mismatches: list[str] = []
    for point in points:
        game = point.training_games
        bucket = grouped.get(game, {"seeds": [], "scores": [], "max_tiles": [], "reached": [], "steps": []})
        n = len(bucket["scores"])
        if n != point.eval_games:
            size_mismatches.append(f"checkpoint {game}: {n} episodes, progress row says eval_games={point.eval_games}")
        groups[game] = EpisodeGroup(
            checkpoint_game=game,
            seeds=tuple(bucket["seeds"]),
            scores=tuple(float(v) for v in bucket["scores"]),
            max_tiles=tuple(int(v) for v in bucket["max_tiles"]),
            reached_2048=tuple(bool(v) for v in bucket["reached"]),
            steps=tuple(int(v) for v in bucket["steps"]),
            n=n,
        )
    report.check("episodes.group_sizes", not size_mismatches, size_mismatches[:10])
    if size_mismatches:
        for message in size_mismatches[:5]:
            report.error(message)

    total = sum(group.n for group in groups.values())
    expected_total = sum(p.eval_games for p in points)
    report.check("episodes.total_rows", total == expected_total, {"rows": total, "expected": expected_total})

    # seeds: a single fixed list shared by all checkpoints, no duplicates
    seed_sets: list[tuple[int, ...]] = []
    for game in expected_games:
        group = groups[game]
        seeds = list(group.seeds)
        if len(set(seeds)) != len(seeds):
            report.error(f"checkpoint {game}: duplicate eval_seed values ({len(seeds) - len(set(seeds))})")
        seed_sets.append(tuple(sorted(seeds)))
    same_seeds = all(item == seed_sets[0] for item in seed_sets) if seed_sets else False
    report.check("episodes.same_seed_list_all_checkpoints", same_seeds, {"n_seeds": len(seed_sets[0]) if seed_sets else 0})
    if not same_seeds:
        report.error("evaluation_episodes.csv: the eval_seed list differs across checkpoints")
    return groups


# ---------------------------------------------------------------------------
# Post-hoc best checkpoint reference (NOT a formal result)
# ---------------------------------------------------------------------------
def _load_best_checkpoint_reference(
    method: str,
    *,
    log_root: Path,
    project_root: Path,
    actual_games: int,
    progress_games: Sequence[int],
    groups: Mapping[int, EpisodeGroup],
    metrics_for: Any,
    final_recomputed: Mapping[str, Any],
    report: ValidationReport,
) -> dict[str, Any]:
    """Read and audit ``best_checkpoint_<method>.json`` (post-hoc, reference only).

    The best checkpoint is selected *after* training from the persisted 50k
    multiples by evaluation score (highest winning rate -> highest mean total
    score -> smaller training games).  It is a reference only, never the formal
    result, and was not used for tuning.  This loader verifies that the reported
    values equal a recomputation from ``evaluation_episodes.csv`` at those
    checkpoints and that the selection rule was applied consistently.
    """
    root = Path(project_root)
    expected_path = Path(log_root) / "report" / f"best_checkpoint_{method}.json"
    alternative_path = Path(log_root) / method / "best_checkpoint.json"
    path = expected_path if expected_path.exists() else (
        alternative_path if alternative_path.exists() else None
    )
    if path is None:
        report.warn(
            "best_checkpoint reference JSON not found; post-hoc best section will be omitted "
            f"(expected {relpath(expected_path, root)})"
        )
        return {
            "available": False,
            "source_file": relpath(expected_path, root),
            "reason": "missing best_checkpoint JSON",
            "ok": False,
        }
    try:
        payload = read_json(path)
    except Exception as exc:  # noqa: BLE001
        report.warn(f"could not parse {relpath(path, root)}: {exc}")
        return {
            "available": False,
            "source_file": relpath(path, root),
            "reason": f"parse error: {exc}",
            "ok": False,
        }
    if not isinstance(payload, dict):
        report.warn(f"{relpath(path, root)}: top-level JSON is not an object")
        return {"available": False, "source_file": relpath(path, root), "reason": "not an object", "ok": False}

    result: dict[str, Any] = {
        "available": True,
        "source_file": relpath(path, root),
        "updated_at": payload.get("updated_at"),
        "payload": payload,
        "ok": True,
        "checks": [],
    }

    def record(name: str, ok: bool, detail: Any = None, *, error: bool = True) -> bool:
        report.check(f"best.{name}", ok, detail)
        result["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            result["ok"] = False
            if error:
                report.error(f"best_checkpoint {name}: {detail}")
        return ok

    method_value = payload.get("method")
    if method_value not in (None, method):
        report.warn(f"best_checkpoint.method={method_value!r}, expected {method!r}")
    formal = payload.get("formal_result") if isinstance(payload.get("formal_result"), dict) else {}
    best = payload.get("best_post_hoc") if isinstance(payload.get("best_post_hoc"), dict) else {}
    if not formal or not best:
        report.warn("best_checkpoint JSON lacks formal_result or best_post_hoc; post-hoc section incomplete")
        result["ok"] = False
        result["formal_result"] = formal
        result["best_post_hoc"] = best
        return result

    # -- formal_result must equal the recomputed formal final -----------------
    formal_games = _opt_float(formal.get("training_games"))
    record(
        "formal.training_games",
        formal_games is not None and int(round(formal_games)) == int(actual_games),
        {"expected": actual_games, "actual": formal.get("training_games")},
    )
    for key, recomputed_key, atol in (
        ("winning_rate", "winning_rate", 1e-6),
        ("mean_total_score", "mean_total_score", 0.02),
    ):
        raw = _opt_float(formal.get(key))
        rec = float(final_recomputed[recomputed_key])
        ok = raw is not None and abs(raw - rec) <= atol
        record(f"formal.{key}_matches_final_recomputation", ok, {"json": formal.get(key), "recomputed": rec})
    result["formal_result"] = dict(formal)

    # -- best_post_hoc must equal the episode-level recomputation -------------
    best_games_raw = _opt_float(best.get("training_games"))
    best_games = int(round(best_games_raw)) if best_games_raw is not None else -1
    is_persisted_50k = best_games in set(progress_games) and best_games > 0 and best_games % 50000 == 0
    record(
        "best.training_games_is_persisted_50k",
        is_persisted_50k,
        {"training_games": best.get("training_games"), "progress_games": len(progress_games)},
    )
    best_out: dict[str, Any] = dict(best)
    best_metrics: dict[str, Any] | None = None
    if best_games in set(progress_games):
        best_metrics = metrics_for(best_games)
        for key, atol in (
            ("winning_rate", 1e-6),
            ("winning_rate_ci_low", 1e-6),
            ("winning_rate_ci_high", 1e-6),
            ("mean_total_score", 0.02),
            ("mean_total_score_ci_low", 0.1),
            ("mean_total_score_ci_high", 0.1),
            ("max_tile", 0.0),
        ):
            raw_logged = best.get(key)
            logged = _opt_float(raw_logged)
            rec = best_metrics.get(key)
            if logged is None or rec is None:
                report.warn(f"best_checkpoint.best_post_hoc.{key} missing; using recomputed value")
                best_out[key] = rec
                continue
            if key == "max_tile":
                ok = int(round(logged)) == int(rec)
            else:
                ok = abs(logged - float(rec)) <= atol
            record(
                f"best.{key}_matches_episodes",
                ok,
                {"json": raw_logged, "recomputed": rec, "atol": atol},
            )
            if ok:
                best_out[key] = rec
        best_out["training_games"] = int(best_games)
    result["best_post_hoc"] = best_out
    result["best_metrics"] = best_metrics

    # -- candidates & selection rule -----------------------------------------
    raw_candidates = payload.get("candidates") if isinstance(payload.get("candidates"), list) else []
    candidate_records: list[dict[str, Any]] = []
    for raw in raw_candidates:
        if not isinstance(raw, dict):
            continue
        c_games_raw = _opt_float(raw.get("training_games"))
        if c_games_raw is None:
            continue
        c_games = int(round(c_games_raw))
        if c_games not in set(progress_games):
            report.warn(f"best_checkpoint candidate training_games={c_games} not present in progress")
            continue
        c_metrics = metrics_for(c_games)
        logged_win = _opt_float(raw.get("winning_rate"))
        logged_score = _opt_float(raw.get("mean_total_score"))
        consistent = (
            logged_win is not None
            and abs(logged_win - float(c_metrics["winning_rate"])) <= 1e-6
            and logged_score is not None
            and abs(logged_score - float(c_metrics["mean_total_score"])) <= 0.02
        )
        record(
            f"candidate.{c_games}_matches_episodes",
            consistent,
            {
                "json_win": raw.get("winning_rate"),
                "recomputed_win": c_metrics["winning_rate"],
                "json_score": raw.get("mean_total_score"),
                "recomputed_score": c_metrics["mean_total_score"],
            },
        )
        candidate_records.append(
            {
                "training_games": c_games,
                "winning_rate": float(c_metrics["winning_rate"]),
                "mean_total_score": float(c_metrics["mean_total_score"]),
            }
        )
    candidate_records.sort(key=lambda item: item["training_games"])
    if candidate_records:
        non_50k = [item["training_games"] for item in candidate_records if item["training_games"] % 50000 != 0]
        record(
            "candidates_only_50k_multiples",
            not non_50k,
            {"non_50k": non_50k, "candidate_games": [item["training_games"] for item in candidate_records]},
        )
        chosen = min(
            candidate_records,
            key=lambda item: (-item["winning_rate"], -item["mean_total_score"], item["training_games"]),
        )
        selection_ok = chosen["training_games"] == best_games
        record(
            "selection_rule_consistent",
            selection_ok,
            {
                "rule": "highest winning_rate; tie-break mean_total_score; tie-break smaller training_games",
                "chosen_training_games": chosen["training_games"],
                "json_best_training_games": best_games,
                "candidates": candidate_records,
            },
        )
        result["selection"] = {
            "verified": bool(selection_ok),
            "chosen_training_games": chosen["training_games"],
            "candidates": candidate_records,
            "rule": "highest winning_rate; tie-break mean_total_score; tie-break smaller training_games",
        }
    else:
        report.warn("best_checkpoint.candidates missing/empty; selection rule could not be verified")
        result["selection"] = {"verified": False, "candidates": [], "rule": None}
    result["candidates"] = candidate_records
    result["criterion"] = payload.get("criterion")
    result["note"] = payload.get("note")

    # -- best.pt file (reference model) --------------------------------------
    best_ckpt_value = best.get("checkpoint")
    best_ckpt_path = resolve_path(best_ckpt_value, root=root) if best_ckpt_value else None
    best_ckpt_info: dict[str, Any] = {
        "path": relpath(best_ckpt_path, root) if best_ckpt_path is not None and _is_under(best_ckpt_path, root) else (str(best_ckpt_path) if best_ckpt_path is not None else None),
        "exists": bool(best_ckpt_path is not None and best_ckpt_path.exists()),
    }
    if best_ckpt_path is not None and best_ckpt_path.exists():
        best_ckpt_info["size_bytes"] = best_ckpt_path.stat().st_size
        try:
            if best_ckpt_path.stat().st_size <= 512 * 1024 * 1024:
                best_ckpt_info["sha256"] = sha256_file(best_ckpt_path)
        except OSError:
            pass
    else:
        report.warn(f"best.pt reference checkpoint not found: {best_ckpt_path}")
    result["best_checkpoint_file"] = best_ckpt_info
    result["provenance"] = {
        "best_checkpoint_json": file_record(path, root=root),
        "best_pt": best_ckpt_info,
    }
    return result


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------
def load_method_data(
    method: str,
    *,
    log_root: str | Path = DEFAULT_LOG_ROOT,
    project_root: str | Path = PROJECT_ROOT,
    config_dir: str | Path | None = None,
    audit_all: bool = True,
    strict: bool = True,
) -> MethodData:
    """Load and validate one new method; raises on structural/numerical errors."""
    if method not in METHODS:
        raise KeyError(f"unknown deep RL method: {method!r}")
    meta = method_info(method)
    root = Path(project_root)
    log_dir = Path(log_root) / method
    progress_path = log_dir / "training_progress.csv"
    episodes_path = log_dir / "evaluation_episodes.csv"
    summary_path = log_dir / "run_summary.json"
    resolved_config_path = log_dir / "config_resolved.yaml"

    report = ValidationReport()
    missing_files: list[str] = []
    for path, label in (
        (progress_path, "training_progress.csv"),
        (episodes_path, "evaluation_episodes.csv"),
        (summary_path, "run_summary.json"),
    ):
        if not path.exists():
            missing_files.append(f"{label} ({path})")
            report.error(f"missing input file: {path}")
    if missing_files:
        raise NewMethodValidationError("; ".join(missing_files))

    summary = read_json(summary_path)
    if not isinstance(summary, dict):
        raise NewMethodValidationError(f"{summary_path}: top-level JSON value must be an object")

    # -- resolved config (fallback to configs/deep_rl if the resolved file is absent)
    fallback_cfg_path = Path(config_dir or DEFAULT_CONFIG_DIR) / str(meta["config_file"])
    config: dict[str, Any] = {}
    config_source = ""
    if resolved_config_path.exists():
        config = _load_yaml(resolved_config_path)
        config_source = relpath(resolved_config_path, root)
        if not config:
            report.warn(f"config_resolved.yaml is empty or could not be parsed: {resolved_config_path}")
    if not config and fallback_cfg_path.exists():
        config = _load_yaml(fallback_cfg_path)
        config_source = relpath(fallback_cfg_path, root)
        report.warn(
            f"config_resolved.yaml missing/unreadable; parameter table falls back to {config_source}"
        )
    if not config:
        config_source = "(missing)"
        report.warn("no resolved config available; parameter table values will be shown as '--'")

    # -- ci settings: requirement is fixed seed 20261216, >= 10000 resamples, 95%
    ci_methodology = summary.get("ci_methodology") if isinstance(summary.get("ci_methodology"), dict) else {}
    experiment_cfg = summary.get("config", {}).get("experiment", {}) if isinstance(summary.get("config"), dict) else {}
    resamples = (
        _opt_float(ci_methodology.get("bootstrap_resamples"))
        or _opt_float(experiment_cfg.get("bootstrap_resamples"))
        or _opt_float(_dig(config, "experiment", "bootstrap_resamples"))
        or float(DEFAULT_BOOTSTRAP_RESAMPLES)
    )
    seed = (
        _opt_float(ci_methodology.get("bootstrap_seed"))
        or _opt_float(experiment_cfg.get("bootstrap_seed"))
        or _opt_float(_dig(config, "experiment", "bootstrap_seed"))
        or float(DEFAULT_BOOTSTRAP_SEED)
    )
    confidence = (
        _opt_float(ci_methodology.get("confidence_level"))
        or _opt_float(_dig(config, "experiment", "confidence_level"))
        or float(DEFAULT_CONFIDENCE)
    )
    resamples_i = int(round(resamples))
    seed_i = int(round(seed))
    report.check("ci.resamples_ge_10000", resamples_i >= 10000, resamples_i)
    if resamples_i < 10000:
        report.error(f"bootstrap resamples={resamples_i} < 10000")
    report.check("ci.fixed_seed_20261216", seed_i == BOOTSTRAP_SEED, seed_i)
    if seed_i != BOOTSTRAP_SEED:
        report.error(f"bootstrap seed={seed_i}, expected fixed seed {BOOTSTRAP_SEED}")
    report.check("ci.confidence_95", abs(confidence - 0.95) <= 1e-12, confidence)
    if abs(confidence - 0.95) > 1e-12:
        report.error(f"confidence_level={confidence}, expected 0.95")
    ci_settings = {
        "bootstrap_resamples": resamples_i,
        "bootstrap_seed": seed_i,
        "confidence_level": float(confidence),
    }

    # -- planned / actual training games + early-stop protocol ---------------
    run_meta = _resolve_run_protocol(summary, config, report)
    expected_rows = _validate_run_protocol(report, run_meta, summary)
    planned_games = int(run_meta["planned_training_games"])
    actual_games = int(run_meta["actual_training_games"])
    early_stopped = bool(run_meta["early_stopped"])
    early_stop_block = dict(run_meta.get("early_stop") or {})

    # -- progress + episodes ------------------------------------------------
    points, grid_info = _parse_progress(
        progress_path,
        report,
        expected_training_games=actual_games,
        expected_rows=expected_rows,
    )
    if not points:
        raise NewMethodValidationError("; ".join(report.errors) or "training_progress.csv is empty")
    groups = _parse_eval_episodes(episodes_path, points, report)
    if report.errors:
        raise NewMethodValidationError("; ".join(report.errors[:8]))

    # -- endpoint sanity checks on CI ordering -------------------------------
    for point in points:
        context = f"training_games={point.training_games}"
        if point.winning_rate is not None:
            if not (0.0 <= point.winning_rate <= 1.0):
                report.error(f"{context}: winning_rate={point.winning_rate} outside [0,1]")
        # tolerate zero CI at the untrained 0-games point: treat as missing
        for prefix, upper in (("winning_rate", 1.0), ("mean_total_score", None)):
            mean = getattr(point, prefix)
            low = getattr(point, f"{prefix}_ci_low")
            high = getattr(point, f"{prefix}_ci_high")
            if low is not None and high is not None:
                if low == 0.0 and high == 0.0 and mean is not None and mean > 0.0 and point.training_games == 0:
                    report.warn(
                        f"{context}: {prefix} CI is [0, 0] while mean={mean}; treated as missing at the 0-games point"
                    )
                elif low > high + 1e-12 or (mean is not None and not (low - 1e-9 <= mean <= high + 1e-9)):
                    report.error(
                        f"{context}: {prefix} CI [{low}, {high}] inconsistent with mean {mean}"
                    )
                if upper is not None and (low < -1e-12 or high > upper + 1e-12):
                    report.error(f"{context}: {prefix} CI [{low}, {high}] outside [0,{upper}]")

    # Normalise zero CIs at the 0-games point (if any) to ``None`` so plots skip them.
    normalised_points: list[NewCurvePoint] = []
    for point in points:
        if point.training_games == 0:
            updates: dict[str, Any] = {}
            for prefix in ("winning_rate", "mean_total_score"):
                mean = getattr(point, prefix)
                low = getattr(point, f"{prefix}_ci_low")
                high = getattr(point, f"{prefix}_ci_high")
                if low == 0.0 and high == 0.0 and mean is not None and mean > 0.0:
                    updates[f"{prefix}_ci_low"] = None
                    updates[f"{prefix}_ci_high"] = None
            if updates:
                point = NewCurvePoint(**{**point.__dict__, **updates})
        normalised_points.append(point)
    points = normalised_points
    final_point = points[-1]

    for name in FINAL_REQUIRED_FIELDS:
        value = getattr(final_point, name)
        if value is None:
            report.error(f"final training_progress row: required field {name!r} is missing/non-finite")
    if report.errors:
        raise NewMethodValidationError("; ".join(report.errors[:8]))

    # -- recompute metrics from episodes for every checkpoint ----------------
    curve_max_diff: dict[str, float] = {name: 0.0 for name in AUDIT_FIELDS}
    curve_mismatches: list[dict[str, Any]] = []
    final_metrics: dict[str, Any] | None = None
    checkpoints_to_audit = list(points) if audit_all else [final_point]
    recomputed_by_checkpoint: dict[int, dict[str, Any]] = {}
    for point in checkpoints_to_audit:
        group = groups[point.training_games]
        metrics = recompute_evaluation_metrics(
            scores=group.scores,
            max_tiles=group.max_tiles,
            steps=group.steps,
            reached_2048=group.reached_2048,
            bootstrap_resamples=resamples_i,
            bootstrap_seed=seed_i,
            confidence=float(confidence),
        )
        recomputed_by_checkpoint[point.training_games] = metrics
        for name in AUDIT_FIELDS:
            logged = getattr(point, name)
            if logged is None:
                continue
            diff = abs(float(metrics[name]) - float(logged))
            curve_max_diff[name] = max(curve_max_diff.get(name, 0.0), diff)
            limit = CSV_TOLERANCE.limit(name)
            if diff > limit:
                curve_mismatches.append(
                    {
                        "training_games": point.training_games,
                        "field": name,
                        "logged": logged,
                        "recomputed": metrics[name],
                        "abs_diff": diff,
                        "tolerance": limit,
                    }
                )
    final_recomputed = recomputed_by_checkpoint[final_point.training_games]
    final_metrics = dict(final_recomputed)
    final_metrics["training_games"] = int(final_point.training_games)
    final_metrics["planned_training_games"] = int(planned_games)
    final_metrics["early_stopped"] = bool(early_stopped)
    final_metrics["training_runs"] = 1
    final_metrics["n_train_runs"] = 1
    final_metrics["train_cpu_time_s"] = final_point.train_cpu_time_s
    final_metrics["train_wall_time_s"] = final_point.train_wall_time_s

    audit_ok = not curve_mismatches
    curve_audit = {
        "ok": audit_ok,
        "scope": f"all {len(points)} checkpoints" if audit_all else "final checkpoint only",
        "checkpoints_checked": len(checkpoints_to_audit),
        "fields_checked": list(AUDIT_FIELDS),
        "max_abs_diff": curve_max_diff,
        "mismatches": curve_mismatches[:30],
        "mismatch_count": len(curve_mismatches),
        "tolerance": {
            "rate_abs": CSV_TOLERANCE.rate_abs,
            "score_abs": CSV_TOLERANCE.score_abs,
            "score_ci_abs": CSV_TOLERANCE.score_ci_abs,
            "steps_abs": CSV_TOLERANCE.steps_abs,
        },
        "bootstrap": ci_settings,
    }
    report.check("curve.recompute_from_episodes", audit_ok, {"mismatch_count": len(curve_mismatches)})
    if not audit_ok:
        for item in curve_mismatches[:5]:
            report.error(
                "curve audit mismatch at training_games={training_games} {field}: logged={logged} "
                "recomputed={recomputed} diff={abs_diff:.3g}".format(**item)
            )

    # -- run_summary structure & metadata ------------------------------------
    missing_summary_keys = [key for key in EXPECTED_SUMMARY_KEYS if key not in summary]
    for key in missing_summary_keys:
        report.warn(f"run_summary.json: expected key {key!r} missing")
    if "saturation_count" not in summary:
        report.warn("run_summary.json: 'saturation_count' missing")
    method_value = summary.get("method")
    report.check("summary.method", method_value in (None, method), {"expected": method, "actual": method_value})
    if method_value not in (None, method):
        report.error(f"run_summary.method={method_value!r}, expected {method!r}")
    algorithm_value = summary.get("algorithm")
    report.check(
        "summary.algorithm",
        algorithm_value in (None, str(meta["algorithm"])),
        {"expected": meta["algorithm"], "actual": algorithm_value},
    )
    if algorithm_value not in (None, str(meta["algorithm"])):
        report.error(f"run_summary.algorithm={algorithm_value!r}, expected {meta['algorithm']!r}")

    n_train_runs = summary.get("n_train_runs", summary.get("training_runs"))
    report.check("summary.n_train_runs_eq_1", n_train_runs in (None, 1, 1.0), n_train_runs)
    if n_train_runs not in (None, 1, 1.0):
        report.error(f"run_summary.n_train_runs={n_train_runs!r}, expected 1")
    for key in ("training_games", "completed_games"):
        if key in summary:
            raw_value = _opt_float(summary.get(key))
            ok = raw_value is not None and int(round(raw_value)) == actual_games
            report.check(
                f"summary.{key}_equals_actual_games",
                ok,
                {"expected": actual_games, "actual": summary.get(key)},
            )
            if not ok:
                report.error(f"run_summary.{key}={summary.get(key)!r}, expected {actual_games}")
    if "planned_training_games" in summary:
        raw_planned = _opt_float(summary.get("planned_training_games"))
        ok = raw_planned is not None and int(round(raw_planned)) == planned_games
        report.check(
            "summary.planned_training_games",
            ok,
            {"expected": planned_games, "actual": summary.get("planned_training_games")},
        )
        if not ok:
            report.error(
                f"run_summary.planned_training_games={summary.get('planned_training_games')!r}, "
                f"expected {planned_games}"
            )
    for key, expected in (("eval_games", EXPECTED_EVAL_GAMES), ("eval_interval_games", EXPECTED_EVAL_INTERVAL)):
        if key in summary:
            report.check(f"summary.{key}", summary.get(key) == expected, summary.get(key))
            if summary.get(key) != expected:
                report.error(f"run_summary.{key}={summary.get(key)!r}, expected {expected}")
    status = summary.get("status")
    if status is not None:
        allowed_status = {"early_stopped", "early-stopped"} if early_stopped else {"completed"}
        status_ok = str(status).strip().lower() in allowed_status
        report.check(
            "summary.status_matches_run_mode",
            status_ok,
            {"status": status, "early_stopped": early_stopped, "allowed": sorted(allowed_status)},
        )
        if not status_ok:
            report.error(
                f"run_summary.status={status!r} inconsistent with early_stopped={early_stopped}"
            )

    # -- same-run resume / interruption disclosure ----------------------------
    resume_count_value = summary.get("resume_count")
    resume_count_raw = _opt_float(resume_count_value)
    resume_count = int(round(resume_count_raw)) if resume_count_raw is not None else 0
    resume_history = summary.get("resume_history") if isinstance(summary.get("resume_history"), list) else []
    report.check("summary.resume_count_nonnegative", resume_count >= 0, resume_count_value)
    if resume_count_raw is not None and (resume_count_raw < 0 or not float(resume_count_raw).is_integer()):
        report.error(f"run_summary.resume_count={resume_count_value!r} is not a non-negative integer")
    if resume_count > 0:
        report.check(
            "resume.history_matches_resume_count",
            len(resume_history) == resume_count,
            {"resume_count": resume_count, "resume_history_len": len(resume_history)},
        )
        if len(resume_history) != resume_count:
            report.error(
                f"run_summary.resume_count={resume_count} but resume_history has {len(resume_history)} entries"
            )
        max_resumed_from = -1
        for idx, entry in enumerate(resume_history):
            if not isinstance(entry, dict):
                report.error(f"resume_history[{idx}] is not an object")
                continue
            ctx = f"resume_history[{idx}]"
            from_ckpt_text = str(entry.get("from_checkpoint") or "").strip()
            report.check(f"resume.{idx}.from_checkpoint_present", bool(from_ckpt_text), from_ckpt_text[:160])
            if not from_ckpt_text:
                report.error(f"{ctx}: from_checkpoint missing")
            resumed_at = entry.get("resumed_at")
            report.check(f"resume.{idx}.resumed_at_present", resumed_at not in (None, ""), resumed_at)
            if resumed_at in (None, ""):
                report.warn(f"{ctx}: resumed_at missing")
            entry_count = _opt_float(entry.get("resume_count"))
            report.check(
                f"resume.{idx}.resume_count_sequence",
                entry_count is not None and int(round(entry_count)) == idx + 1,
                {"expected": idx + 1, "actual": entry.get("resume_count")},
            )
            if entry_count is None or int(round(entry_count)) != idx + 1:
                report.error(f"{ctx}: resume_count={entry.get('resume_count')!r}, expected {idx + 1}")
            cg_raw = entry.get("completed_games")
            cg_val = _opt_float(cg_raw)
            cg_i = int(round(cg_val)) if cg_val is not None else None
            cg_in_progress = cg_i is not None and cg_i in set(int(p.training_games) for p in points)
            report.check(
                f"resume.{idx}.completed_games_on_progress_grid",
                cg_in_progress,
                {"completed_games": cg_raw, "actual_final": actual_games},
            )
            if not cg_in_progress:
                report.error(f"{ctx}: completed_games={cg_raw!r} not a training_progress checkpoint")
            if cg_i is not None:
                max_resumed_from = max(max_resumed_from, cg_i)
                report.check(
                    f"resume.{idx}.before_final_games",
                    0 <= cg_i < actual_games,
                    {"resumed_from_games": cg_i, "actual_final": actual_games},
                )
                if not (0 <= cg_i < actual_games):
                    report.error(f"{ctx}: completed_games={cg_i} not before final {actual_games}")
            if from_ckpt_text:
                ckpt_path = resolve_path(from_ckpt_text, root=root)
                if ckpt_path is None or not ckpt_path.exists():
                    report.warn(f"{ctx}: from_checkpoint file not found at report time: {from_ckpt_text}")
                else:
                    report.check(f"resume.{idx}.from_checkpoint_exists", True, ckpt_path.name)
        report.check(
            "resume.does_not_add_training_runs",
            n_train_runs in (None, 1, 1.0),
            {"n_train_runs": n_train_runs, "resume_count": resume_count},
        )
        report.check(
            "resume.training_budget_unchanged",
            actual_games == int(run_meta["actual_training_games"]) and planned_games == EXPECTED_TRAINING_GAMES,
            {"actual_games": actual_games, "planned_games": planned_games},
        )
    elif resume_history:
        report.warn("run_summary.resume_history is non-empty but resume_count is 0/absent")

    # config validation
    _config_check(report, config, summary=summary, method=method)

    # seed / evaluation seeds
    eval_seeds = list(groups[points[0].training_games].seeds)
    eval_seeds_sorted = sorted(eval_seeds)
    eval_seed_base = summary.get("evaluation_seed_base")
    evaluation_seeds_block = summary.get("evaluation_seeds") if isinstance(summary.get("evaluation_seeds"), dict) else {}
    if eval_seed_base is None:
        eval_seed_base = evaluation_seeds_block.get("base", _dig(config, "experiment", "eval_seed_base"))
    expected_hash = summary.get("eval_seed_list_sha256") or evaluation_seeds_block.get("sha256")
    if evaluation_seeds_block:
        for key, expected in (("count", len(eval_seeds)), ("base", eval_seed_base), ("sha256", expected_hash)):
            if key in evaluation_seeds_block and evaluation_seeds_block.get(key) != expected:
                report.warn(
                    f"run_summary.evaluation_seeds.{key}={evaluation_seeds_block.get(key)!r} != {expected!r}"
                )
    eval_seed_hash = _verify_seed_hash(eval_seeds_sorted, expected_hash, report)
    eval_seed_hash["base"] = eval_seed_base
    eval_seed_hash["count"] = len(eval_seeds)
    if eval_seed_base is not None and eval_seeds_sorted != list(
        range(int(eval_seed_base), int(eval_seed_base) + len(eval_seeds))
    ):
        report.warn(
            f"evaluation seeds are not exactly evaluation_seed_base+i ({eval_seed_base}..)"
        )
    else:
        report.check("summary.eval_seed_scheme_base_plus_i", True, {"base": eval_seed_base, "count": len(eval_seeds)})

    # -- timing --------------------------------------------------------------
    timing_raw = summary.get("timing") if isinstance(summary.get("timing"), dict) else {}
    timing_sources: dict[str, str] = {}
    missing_timing: list[str] = []

    def pick_timing(*names: str, fallback_value: float | None = None, fallback_source: str = "") -> float | None:
        for name in names:
            value = _opt_float(timing_raw.get(name))
            if value is not None:
                timing_sources[names[0]] = f"run_summary.timing.{name}"
                return value
        fm = summary.get("final_metrics") if isinstance(summary.get("final_metrics"), dict) else {}
        for name in names:
            value = _opt_float(fm.get(name))
            if value is not None:
                timing_sources[names[0]] = f"run_summary.final_metrics.{name}"
                return value
        if fallback_value is not None:
            timing_sources[names[0]] = fallback_source
            return float(fallback_value)
        return None

    train_cpu = pick_timing(
        "training_cpu_time_s",
        "train_cpu_time_s",
        fallback_value=final_point.train_cpu_time_s,
        fallback_source="training_progress.csv final row",
    )
    train_wall = pick_timing(
        "training_wall_time_s",
        "train_wall_time_s",
        fallback_value=final_point.train_wall_time_s,
        fallback_source="training_progress.csv final row",
    )
    total_wall = pick_timing("total_wall_time_s")
    eval_wall = pick_timing("evaluation_wall_time_s")
    eval_cpu = pick_timing("evaluation_cpu_time_s")
    total_cpu = pick_timing("total_cpu_time_s")
    timing = {
        "training_cpu_time_s": train_cpu,
        "training_wall_time_s": train_wall,
        "total_wall_time_s": total_wall,
        "evaluation_wall_time_s": eval_wall,
        "evaluation_cpu_time_s": eval_cpu,
        "total_cpu_time_s": total_cpu,
        "sources": timing_sources,
        "raw": timing_raw,
    }
    for key in ("total_wall_time_s", "evaluation_wall_time_s"):
        if timing.get(key) is None:
            missing_timing.append(key)
    if missing_timing:
        report.warn("run_summary.timing missing: " + ", ".join(missing_timing))
    # cross-check timing vs progress final row
    timing_checks: list[dict[str, Any]] = []
    for label, timing_value, progress_value in (
        ("training_cpu_time_s", train_cpu, final_point.train_cpu_time_s),
        ("training_wall_time_s", train_wall, final_point.train_wall_time_s),
    ):
        if timing_value is not None and progress_value is not None:
            diff = abs(float(timing_value) - float(progress_value))
            limit = 1e-6 * max(1.0, abs(float(progress_value))) + 1e-3
            ok = diff <= limit
            timing_checks.append(
                {"field": label, "timing": timing_value, "progress_final": progress_value, "abs_diff": diff, "ok": ok}
            )
            report.check(f"timing.{label}_consistent_with_progress", ok, {"abs_diff": diff})
            if not ok:
                report.warn(
                    f"timing.{label}={timing_value} differs from progress final row {progress_value} by {diff:.6g}"
                )
    timing["checks"] = timing_checks

    # -- hardware ------------------------------------------------------------
    hardware = summarize_hardware(
        summary.get("hardware"),
        device=summary.get("device", _dig(config, "runtime", "device")),
        device_name=summary.get("device_name"),
    )
    if not hardware["available"]:
        report.warn("run_summary.hardware missing; hardware details will be reported as unavailable")
    if hardware["device"] is None:
        hardware["device"] = _dig(config, "runtime", "device")

    # -- final checkpoint ----------------------------------------------------
    checkpoint_value = summary.get("final_checkpoint")
    fallback_ckpt = root / "outputs" / "checkpoints" / "deep-rl" / method / "final.pt"
    if checkpoint_value:
        checkpoint_path = resolve_path(checkpoint_value, root=root)
        checkpoint_source = "run_summary.final_checkpoint"
    else:
        checkpoint_path = fallback_ckpt
        checkpoint_source = "default expected path"
        report.warn("run_summary.final_checkpoint missing; assumed outputs/checkpoints/deep-rl/<method>/final.pt")
    checkpoint_info: dict[str, Any] = {
        "path": relpath(checkpoint_path, root) if checkpoint_path.exists() and _is_under(checkpoint_path, root) else str(checkpoint_path),
        "source": checkpoint_source,
        "exists": checkpoint_path.exists(),
    }
    if checkpoint_path.exists():
        checkpoint_info["size_bytes"] = checkpoint_path.stat().st_size
        try:
            if checkpoint_path.stat().st_size <= 512 * 1024 * 1024:
                checkpoint_info["sha256"] = sha256_file(checkpoint_path)
        except OSError:
            pass
        report.check("final_checkpoint.exists", True, checkpoint_info["path"])
    else:
        report.warn(f"final checkpoint not found: {checkpoint_path}")
        report.check("final_checkpoint.exists", False, str(checkpoint_path))

    # -- compare final_metrics to run_summary.final_metrics ------------------
    summary_final = summary.get("final_metrics") if isinstance(summary.get("final_metrics"), dict) else {}
    summary_missing_fields: list[str] = []
    summary_mismatches: list[dict[str, Any]] = []
    summary_max_diff: dict[str, float] = {}
    if not summary_final:
        report.warn("run_summary.final_metrics missing or not a dict; skipping final_metrics cross-check")
    for name in SUMMARY_COMPARE_FIELDS:
        raw_logged = summary_final.get(name)
        logged = _opt_float(raw_logged)
        if raw_logged is None or logged is None:
            summary_missing_fields.append(name)
            continue
        recomputed_value = final_recomputed.get(name)
        if recomputed_value is None:
            summary_mismatches.append({"field": name, "logged": raw_logged, "recomputed": None})
            continue
        diff = abs(float(logged) - float(recomputed_value))
        summary_max_diff[name] = diff
        limit = SUMMARY_TOLERANCE.limit(name) if name in _RATE_FIELDS | _SCORE_FIELDS | _SCORE_CI_FIELDS | _STEP_FIELDS else 0.0
        if name == "max_tile":
            ok = int(round(float(logged))) == int(recomputed_value)
        else:
            ok = diff <= limit
        if not ok:
            summary_mismatches.append(
                {
                    "field": name,
                    "logged": logged,
                    "recomputed": recomputed_value,
                    "abs_diff": diff,
                    "tolerance": limit,
                }
            )
    core_missing = [name for name in SUMMARY_COMPARE_FIELDS if name in summary_missing_fields]
    for name in core_missing:
        report.warn(f"run_summary.final_metrics: missing field {name!r}")
    if summary_final:
        ok_summary = not summary_mismatches
        report.check("summary.final_metrics_match_recomputation", ok_summary, {"mismatch_count": len(summary_mismatches)})
        if not ok_summary:
            for item in summary_mismatches[:5]:
                report.error(
                    "run_summary.final_metrics mismatch: {field} logged={logged} recomputed={recomputed} "
                    "diff={abs_diff:.3g}".format(**{**item, "abs_diff": item.get("abs_diff", float("nan"))})
                )
        # extra metadata consistency in final_metrics
        for key, expected in (
            ("training_games", actual_games),
            ("planned_training_games", planned_games),
            ("early_stopped", early_stopped),
            ("n_train_runs", 1),
            ("training_runs", 1),
        ):
            if key in summary_final and summary_final.get(key) != expected:
                report.warn(f"run_summary.final_metrics.{key}={summary_final.get(key)!r}, expected {expected}")
        for key, timing_key in (("train_cpu_time_s", "training_cpu_time_s"), ("train_wall_time_s", "training_wall_time_s")):
            value = _opt_float(summary_final.get(key))
            if value is not None and timing.get(timing_key) is not None:
                diff = abs(value - float(timing[timing_key]))
                if diff > 1e-3 + 1e-6 * abs(float(timing[timing_key])):
                    report.warn(f"run_summary.final_metrics.{key}={value} differs from timing by {diff:.6g}")
    summary_comparison = {
        "ok": not summary_mismatches if summary_final else None,
        "fields_compared": [name for name in SUMMARY_COMPARE_FIELDS if name not in summary_missing_fields],
        "missing_fields": summary_missing_fields,
        "mismatches": summary_mismatches,
        "max_abs_diff": summary_max_diff,
        "tolerance": {
            "rate_abs": SUMMARY_TOLERANCE.rate_abs,
            "score_abs": SUMMARY_TOLERANCE.score_abs,
            "score_ci_abs": SUMMARY_TOLERANCE.score_ci_abs,
            "steps_abs": SUMMARY_TOLERANCE.steps_abs,
        },
        "final_metrics_keys_present": sorted(summary_final.keys()),
    }

    # -- post-hoc best checkpoint reference (NOT a formal result) ------------
    def metrics_for_games(games: int) -> dict[str, Any]:
        if games in recomputed_by_checkpoint:
            return recomputed_by_checkpoint[games]
        group = groups[games]
        metrics = recompute_evaluation_metrics(
            scores=group.scores,
            max_tiles=group.max_tiles,
            steps=group.steps,
            reached_2048=group.reached_2048,
            bootstrap_resamples=resamples_i,
            bootstrap_seed=seed_i,
            confidence=float(confidence),
        )
        recomputed_by_checkpoint[games] = metrics
        return metrics

    best_reference = _load_best_checkpoint_reference(
        method,
        log_root=log_root,
        project_root=root,
        actual_games=actual_games,
        progress_games=[int(p.training_games) for p in points],
        groups=groups,
        metrics_for=metrics_for_games,
        final_recomputed=final_recomputed,
        report=report,
    )

    # -- provenance -----------------------------------------------------------
    provenance = {
        "training_progress": file_record(progress_path, root=root),
        "evaluation_episodes": file_record(episodes_path, root=root),
        "run_summary": file_record(summary_path, root=root),
    }
    if resolved_config_path.exists():
        provenance["config_resolved"] = file_record(resolved_config_path, root=root)
    if fallback_cfg_path.exists():
        provenance["config_fallback"] = file_record(fallback_cfg_path, root=root)
    if checkpoint_info.get("exists"):
        provenance["final_checkpoint"] = {
            "path": checkpoint_info["path"],
            "size_bytes": checkpoint_info.get("size_bytes"),
            "sha256": checkpoint_info.get("sha256"),
        }
    if best_reference.get("available"):
        best_provenance = best_reference.get("provenance", {})
        if best_provenance.get("best_checkpoint_json"):
            provenance["best_checkpoint_json"] = best_provenance["best_checkpoint_json"]
        if best_provenance.get("best_pt"):
            provenance["best_pt"] = best_provenance["best_pt"]

    final_episodes = {
        "seeds": list(groups[final_point.training_games].seeds),
        "scores": list(groups[final_point.training_games].scores),
        "max_tiles": list(groups[final_point.training_games].max_tiles),
        "reached_2048": list(groups[final_point.training_games].reached_2048),
        "steps": list(groups[final_point.training_games].steps),
        "checkpoint_game": final_point.training_games,
    }

    data = MethodData(
        method=method,
        meta=dict(meta),
        log_dir=log_dir,
        project_root=root,
        points=points,
        final_point=final_point,
        recomputed=final_recomputed,
        final_metrics=final_metrics,
        run_summary=summary,
        config=config,
        config_source=config_source,
        timing=timing,
        hardware=hardware,
        eval_seeds=eval_seeds_sorted,
        eval_seed_hash=eval_seed_hash,
        eval_checkpoint_games=[p.training_games for p in points],
        final_checkpoint=checkpoint_info,
        curve_audit=curve_audit,
        summary_comparison=summary_comparison,
        validation=report,
        provenance=provenance,
        ci_settings=ci_settings,
        missing_summary_keys=missing_summary_keys,
        final_episodes=final_episodes,
        planned_training_games=planned_games,
        early_stopped=early_stopped,
        early_stop=early_stop_block,
        run_status=str(run_meta.get("status") or ""),
        best_checkpoint=best_reference,
    )
    if not report.ok and strict:
        messages = report.errors[:6] if report.errors else [
            item["name"] for item in report.checks if not item["ok"]
        ][:6]
        raise NewMethodValidationError(
            f"{method}: validation failed ({len(report.errors)} errors): " + "; ".join(messages)
        )
    return data


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


# ---------------------------------------------------------------------------
# Final evaluation JSON payload
# ---------------------------------------------------------------------------
def build_final_evaluation_payload(
    data: MethodData,
    *,
    generated_at: str,
    generated_by: str = "main/evaluate_deep_rl.py",
) -> dict[str, Any]:
    """Derived, auditable final-evaluation record for one new method."""
    fm = data.final_metrics
    final_metrics = {
        "training_games": int(fm["training_games"]),
        "planned_training_games": int(data.planned_training_games),
        "early_stopped": bool(data.early_stopped),
        "eval_games": int(fm["eval_games"]),
        "winning_rate": float(fm["winning_rate"]),
        "winning_rate_ci_low": float(fm["winning_rate_ci_low"]),
        "winning_rate_ci_high": float(fm["winning_rate_ci_high"]),
        "mean_total_score": float(fm["mean_total_score"]),
        "mean_total_score_ci_low": float(fm["mean_total_score_ci_low"]),
        "mean_total_score_ci_high": float(fm["mean_total_score_ci_high"]),
        "std_total_score": float(fm["std_total_score"]),
        "median_total_score": float(fm["median_total_score"]),
        "mean_episode_steps": float(fm["mean_episode_steps"]),
        "median_episode_steps": float(fm["median_episode_steps"]),
        "max_tile": int(fm["max_tile"]),
        "rate_2048": float(fm["rate_2048"]),
        "rate_4096": float(fm["rate_4096"]),
        "rate_8192": float(fm["rate_8192"]),
        "rate_16384": float(fm["rate_16384"]),
        "rate_32768": float(fm["rate_32768"]),
        "training_runs": 1,
        "n_train_runs": 1,
        "train_cpu_time_s": data.timing.get("training_cpu_time_s"),
        "train_wall_time_s": data.timing.get("training_wall_time_s"),
        "ci_method": data.recomputed.get("ci_method"),
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": generated_at,
        "generated_by": generated_by,
        "method": data.method,
        "algorithm": data.meta["algorithm"],
        "label": data.label,
        "full_label": data.full_label,
        "n_train_runs": 1,
        "training_games": int(data.final_point.training_games),
        "planned_training_games": int(data.planned_training_games),
        "early_stopped": bool(data.early_stopped),
        "early_stop": dict(data.early_stop),
        "run_status": data.run_status,
        "n_checkpoints": int(data.n_checkpoints),
        "eval_games": int(data.final_point.eval_games),
        "checkpoint_game": int(data.final_point.training_games),
        "ci_scope": "evaluation-game-level 95% CI over 1,000 evaluation games; one training run",
        "training_budget_note": (
            f"early-stopped at {data.final_point.training_games:,} training games "
            f"(planned {data.planned_training_games:,}; user-authorised; NOT a 500,000-game result)"
            if data.early_stopped
            else f"completed {data.final_point.training_games:,} training games (planned {data.planned_training_games:,})"
        ),
        "ci_method": {
            "scope": "evaluation-game-level (1,000 evaluation games; n_train_runs=1; NOT a cross-training-run interval)",
            "winning_rate": f"Wilson score interval, z={1.959963984540054:.6f}, confidence={data.ci_settings['confidence_level']}",
            "mean_total_score": (
                f"percentile bootstrap over the 1,000 episode scores, "
                f"{data.ci_settings['bootstrap_resamples']} resamples, "
                f"fixed seed {data.ci_settings['bootstrap_seed']}, "
                f"confidence={data.ci_settings['confidence_level']}"
            ),
            "std_total_score": "sample standard deviation across evaluation episodes (ddof=1); not an inferential interval",
            "not_comparable_with": "2014 paper / reproduction 30-training-run mean ± 95% t-CI half-width",
        },
        "bootstrap": dict(data.ci_settings),
        "final_metrics": final_metrics,
        "final_checkpoint": data.final_checkpoint,
        "eval_seed_list_sha256": data.eval_seed_hash.get("expected_sha256"),
        "evaluation_seed_base": data.eval_seed_hash.get("base"),
        "eval_seed_hash": data.eval_seed_hash,
        "timing": {
            "training_cpu_time_s": data.timing.get("training_cpu_time_s"),
            "training_wall_time_s": data.timing.get("training_wall_time_s"),
            "total_wall_time_s": data.timing.get("total_wall_time_s"),
            "evaluation_wall_time_s": data.timing.get("evaluation_wall_time_s"),
            "evaluation_cpu_time_s": data.timing.get("evaluation_cpu_time_s"),
            "total_cpu_time_s": data.timing.get("total_cpu_time_s"),
            "sources": data.timing.get("sources", {}),
            "cpu_time_note": (
                "CPU time is process_time from the training process; GPU kernel / CUDA time is NOT "
                "included. Wall-clock time is reported separately."
            ),
        },
        "hardware": {
            "device": data.hardware.get("device"),
            "device_name": data.hardware.get("device_name"),
            "cpu_name": data.hardware.get("cpu_name"),
            "cpu_logical_cores": data.hardware.get("cpu_logical_cores"),
            "ram_gib": data.hardware.get("ram_gib"),
            "gpu_name": data.hardware.get("gpu_name"),
            "gpu_memory": data.hardware.get("gpu_memory"),
            "gpu_driver": data.hardware.get("gpu_driver"),
            "software": data.hardware.get("software"),
            "platform": data.hardware.get("platform"),
            "summary": data.hardware.get("text"),
        },
        "protocol": {
            "planned_training_games": int(data.planned_training_games),
            "actual_training_games": int(data.final_point.training_games),
            "early_stopped": bool(data.early_stopped),
            "status": data.run_status,
            "training_runs": 1,
            "eval_games": 1000,
            "eval_interval_games": 10000,
            "curve_points": len(data.points),
            "saturation_count": data.run_summary.get("saturation_count"),
            "resume_count": data.run_summary.get("resume_count"),
            "resume_history": data.run_summary.get("resume_history"),
            "config_source": data.config_source,
        },
        "resume": {
            "resume_count": data.run_summary.get("resume_count"),
            "resume_history": data.run_summary.get("resume_history"),
            "same_run": True,
            "n_train_runs": 1,
            "note": (
                "Same-run interruption/resume (if resume_count>0): resumes from the saved checkpoint "
                "with identical config fingerprint / eval seed list / budget; does NOT add a training run."
            ),
        },
        "validation": {
            "ok": data.validation.ok,
            "errors": list(data.validation.errors),
            "warnings": list(data.validation.warnings),
            "checks_total": len(data.validation.checks),
            "checks_passed": sum(1 for item in data.validation.checks if item["ok"]),
            "checks": data.validation.checks,
            "curve_audit": data.curve_audit,
            "summary_comparison": data.summary_comparison,
            "missing_summary_keys": data.missing_summary_keys,
        },
        "post_hoc_best_reference": {
            "is_formal_result": False,
            "note": (
                "POST-HOC, REFERENCE ONLY, NOT THE FORMAL RESULT. best.pt was selected after training "
                "from the persisted 50k-multiple checkpoints by evaluation score (highest winning_rate, "
                "then mean_total_score, then smaller training_games); it was not used for tuning. "
                "All formal tables/figures/conclusions use final.pt."
            ),
            "available": bool((data.best_checkpoint or {}).get("available")),
            "ok": bool((data.best_checkpoint or {}).get("ok")),
            "source_file": (data.best_checkpoint or {}).get("source_file"),
            "criterion": (data.best_checkpoint or {}).get("criterion"),
            "file_note": (data.best_checkpoint or {}).get("note"),
            "formal": {
                "training_games": int(data.final_point.training_games),
                "winning_rate": fm["winning_rate"],
                "winning_rate_ci_low": fm["winning_rate_ci_low"],
                "winning_rate_ci_high": fm["winning_rate_ci_high"],
                "mean_total_score": fm["mean_total_score"],
                "mean_total_score_ci_low": fm["mean_total_score_ci_low"],
                "mean_total_score_ci_high": fm["mean_total_score_ci_high"],
                "checkpoint": "final.pt",
            },
            "best_post_hoc": (data.best_checkpoint or {}).get("best_post_hoc"),
            "candidates": (data.best_checkpoint or {}).get("candidates"),
            "selection": (data.best_checkpoint or {}).get("selection"),
            "best_pt": (data.best_checkpoint or {}).get("best_checkpoint_file"),
        },
        "provenance": data.provenance,
    }
    return payload


__all__ = [
    "REQUIRED_PROGRESS_COLUMNS",
    "OPTIONAL_PROGRESS_COLUMNS",
    "REQUIRED_EPISODE_COLUMNS",
    "AUDIT_FIELDS",
    "FINAL_REQUIRED_FIELDS",
    "Tolerance",
    "CSV_TOLERANCE",
    "SUMMARY_TOLERANCE",
    "NewMethodValidationError",
    "ValidationReport",
    "NewCurvePoint",
    "MethodData",
    "EpisodeGroup",
    "load_method_data",
    "build_final_evaluation_payload",
    "summarize_hardware",
    "format_device_short",
    "seed_hash_candidates",
    "format_cfg_value",
    "short_hash",
]
