"""Aggregation, statistics and promotion for the reproduction campaign.

The campaign runs ``NUM_RUNS`` independent repetitions of each algorithm
(``main/reproduce.py``).  This module is the pure-data half: it reads the
per-run training logs written by :class:`src.reproduce.training.trainer.FastTrainer`,
computes the paper-style summary (mean and 95% confidence-interval half-width
across runs), builds the learning-curve table and promotes the best final
checkpoint of each method to ``outputs/checkpoints/reproduce/<algorithm>.npz``.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.reproduce import config
from src.reproduce.models.serialization import load_checkpoint, save_checkpoint

#: Two-sided 95% Student-t critical values t_{0.975, df} for small samples.
_T975: dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469,
    7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788,
    13: 2.1604, 14: 2.1448, 15: 2.1314, 16: 2.1199, 17: 2.1098, 18: 2.1009,
    19: 2.0930, 20: 2.0860, 21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639,
    25: 2.0595, 26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
    35: 2.0301, 40: 2.0211, 50: 2.0086, 60: 2.0003, 80: 1.9901, 100: 1.9840,
    120: 1.9799,
}


def t_critical_975(degrees_of_freedom: int) -> float:
    """Two-sided 95% Student-t critical value (exact table up to 30, else interpolation)."""
    df = int(degrees_of_freedom)
    if df <= 0:
        raise ValueError("degrees_of_freedom must be positive")
    if df in _T975:
        return _T975[df]
    if df < 30:
        low = max(key for key in _T975 if key < df)
        high = min(key for key in _T975 if key > df)
        weight = (df - low) / (high - low)
        return _T975[low] * (1.0 - weight) + _T975[high] * weight
    if df <= 120:
        low = max(key for key in _T975 if key <= df)
        high = min((key for key in _T975 if key >= df), default=low)
        if high == low:
            return _T975[low]
        weight = (df - low) / (high - low)
        return _T975[low] * (1.0 - weight) + _T975[high] * weight
    return 1.96


def mean_ci(values: Sequence[float], *, include_ci: bool = True) -> dict[str, Any]:
    """Mean, sample standard deviation and 95% CI half-width of ``values``."""
    data = [float(value) for value in values]
    count = len(data)
    if count == 0:
        return {"n": 0, "mean": None, "std": None, "ci_half": None, "min": None, "max": None}
    mean = statistics.fmean(data)
    std = statistics.stdev(data) if count > 1 else 0.0
    ci_half = 0.0
    if include_ci and count > 1:
        ci_half = t_critical_975(count - 1) * std / math.sqrt(count)
    return {
        "n": count,
        "mean": float(mean),
        "std": float(std),
        "ci_half": float(ci_half),
        "min": float(min(data)),
        "max": float(max(data)),
    }


def format_pm(stats: Mapping[str, Any], decimals: int, *, scale: float = 1.0) -> str:
    """Format ``mean ± half-width`` (paper style) from :func:`mean_ci` output."""
    mean = stats.get("mean")
    half = stats.get("ci_half")
    if mean is None:
        return "n/a"
    value = float(mean) * scale
    half_value = float(half or 0.0) * scale
    return f"{value:.{decimals}f} +/- {half_value:.{decimals}f}"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


@dataclass
class RunRecord:
    """Parsed per-run training log."""

    algorithm: str
    run: int
    json_path: Path
    status: str
    evaluations: list[dict[str, Any]]
    final: dict[str, Any] | None
    config: dict[str, Any]
    extra: dict[str, Any]

    @property
    def completed(self) -> bool:
        return self.status == "completed" and self.final is not None

    @property
    def final_metrics(self) -> dict[str, Any] | None:
        return self.final

    def to_summary(self) -> dict[str, Any]:
        final = self.final or {}
        return {
            "run": int(self.run),
            "trained_games": int(final.get("trained_games", 0)),
            "win_rate": float(final.get("win_rate", 0.0)),
            "mean_score": float(final.get("mean_score", 0.0)),
            "std_score": float(final.get("std_score", 0.0)),
            "max_tile": int(final.get("max_tile", 0)),
            "eval_games": int(final.get("eval_games", 0)),
            "cpu_time_seconds": float(final.get("cpu_time_seconds", 0.0)),
            "checkpoint_final": self.extra.get("checkpoint_final"),
            "json_path": str(self.json_path),
        }


def load_run_records(
    log_dir: str | Path, algorithm: str, *, runs: Iterable[int] | None = None
) -> list[RunRecord]:
    """Load ``<algorithm>_run<NN>.json`` training logs from ``log_dir``."""
    directory = Path(log_dir)
    records: list[RunRecord] = []
    if not directory.is_dir():
        return records
    wanted = None if runs is None else {int(run) for run in runs}
    pattern = f"{algorithm}_run[0-9][0-9].json"
    for path in sorted(directory.glob(pattern)):
        try:
            data = _load_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if str(data.get("algorithm", algorithm)) != algorithm:
            continue
        run = int(data.get("run", -1))
        if wanted is not None and run not in wanted:
            continue
        evaluations = [dict(row) for row in data.get("evaluations", []) if isinstance(row, Mapping)]
        final = data.get("final") if isinstance(data.get("final"), Mapping) else None
        config_data = data.get("config") if isinstance(data.get("config"), Mapping) else {}
        extra = data.get("extra") if isinstance(data.get("extra"), Mapping) else {}
        records.append(
            RunRecord(
                algorithm=algorithm,
                run=run,
                json_path=path,
                status=str(data.get("status", "unknown")),
                evaluations=evaluations,
                final=dict(final) if final is not None else None,
                config=dict(config_data),
                extra=dict(extra),
            )
        )
    records.sort(key=lambda record: record.run)
    return records


def summarize_algorithm(
    algorithm: str, records: Sequence[RunRecord], *, include_ci: bool = True
) -> dict[str, Any]:
    """Paper Table II statistics for one algorithm across completed runs."""
    completed = [record for record in records if record.completed]
    finals = [record.final_metrics or {} for record in completed]
    win_rates = [float(row.get("win_rate", 0.0)) for row in finals]
    scores = [float(row.get("mean_score", 0.0)) for row in finals]
    cpu_times = [float(row.get("cpu_time_seconds", 0.0)) for row in finals]
    return {
        "algorithm": algorithm,
        "label": config.ALGORITHM_LABELS.get(algorithm, algorithm),
        "n_runs": len(completed),
        "runs_requested": len(records),
        "win_rate": mean_ci(win_rates, include_ci=include_ci),
        "total_score": mean_ci(scores, include_ci=include_ci),
        "cpu_time_seconds": mean_ci(cpu_times, include_ci=include_ci),
        "runs": [record.to_summary() for record in completed],
        "incomplete_runs": [record.run for record in records if not record.completed],
    }


def build_learning_curves(
    algorithm: str, records: Sequence[RunRecord]
) -> list[dict[str, Any]]:
    """Average the periodic greedy evaluations across runs by training games."""
    completed = [record for record in records if record.completed]
    by_point: dict[int, list[dict[str, Any]]] = {}
    for record in completed:
        for row in record.evaluations:
            try:
                point = int(row["trained_games"])
            except (KeyError, TypeError, ValueError):
                continue
            by_point.setdefault(point, []).append(row)
    curves: list[dict[str, Any]] = []
    for point in sorted(by_point):
        rows = by_point[point]
        win = mean_ci([float(row.get("win_rate", 0.0)) for row in rows])
        score = mean_ci([float(row.get("mean_score", 0.0)) for row in rows])
        curves.append(
            {
                "algorithm": algorithm,
                "trained_games": int(point),
                "n_runs": len(rows),
                "eval_games": int(rows[0].get("eval_games", 0)),
                "win_rate_mean": win["mean"],
                "win_rate_std": win["std"],
                "win_rate_ci_half": win["ci_half"],
                "score_mean": score["mean"],
                "score_std": score["std"],
                "score_ci_half": score["ci_half"],
            }
        )
    return curves


def write_learning_curves_csv(path: str | Path, curves: Sequence[Mapping[str, Any]]) -> Path:
    """Write the long-format learning-curve table used by the plotting scripts."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "algorithm", "trained_games", "eval_games", "n_runs",
        "win_rate_mean", "win_rate_std", "win_rate_ci_half",
        "score_mean", "score_std", "score_ci_half",
    ]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        for row in curves:
            writer.writerow({key: row.get(key, "") for key in header})
    return target


def select_best_run(
    records: Sequence[RunRecord],
) -> RunRecord | None:
    """Pick the completed run with the best final winning rate (tie: score)."""
    completed = [record for record in records if record.completed and record.final is not None]
    if not completed:
        return None
    return max(
        completed,
        key=lambda record: (
            float((record.final or {}).get("win_rate", 0.0)),
            float((record.final or {}).get("mean_score", 0.0)),
            -int(record.run),
        ),
    )


def promote_best(
    algorithm: str,
    records: Sequence[RunRecord],
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Copy the best run final checkpoint to ``<checkpoint_dir>/<algorithm>.npz``."""
    best = select_best_run(records)
    if best is None:
        return {"algorithm": algorithm, "promoted": None, "reason": "no completed runs"}
    source = best.extra.get("checkpoint_final")
    source_path = Path(str(source)) if source else None
    if source_path is not None and not source_path.is_absolute():
        source_path = Path(config.PROJECT_ROOT) / source_path
    if source_path is None or not source_path.exists():
        # Fall back to the canonical cache location.
        candidate = Path(config.CHECKPOINT_CACHE_DIR) / f"{algorithm}_run{best.run:02d}_final.npz"
        if candidate.exists():
            source_path = candidate
    if source_path is None or not source_path.exists():
        return {"algorithm": algorithm, "promoted": None, "reason": f"checkpoint for run {best.run} not found"}
    value_fn, metadata = load_checkpoint(source_path)
    final = best.final or {}
    promoted_metadata = dict(metadata)
    promoted_metadata.update(
        {
            "selected_run": int(best.run),
            "selection": "best-final-winning-rate",
            "selected_win_rate": float(final.get("win_rate", 0.0)),
            "selected_mean_score": float(final.get("mean_score", 0.0)),
            "selected_cpu_time_seconds": float(final.get("cpu_time_seconds", 0.0)),
            "source_checkpoint": str(source_path),
            "promoted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
    )
    target = Path(checkpoint_dir) / f"{algorithm}.npz"
    saved = save_checkpoint(value_fn.weights, target, metadata=promoted_metadata)
    return {
        "algorithm": algorithm,
        "promoted": str(saved),
        "selected_run": int(best.run),
        "source_checkpoint": str(source_path),
        "win_rate": float(final.get("win_rate", 0.0)),
        "mean_score": float(final.get("mean_score", 0.0)),
    }


def aggregate_campaign(
    *,
    log_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    algorithms: Sequence[str] = config.ALGORITHMS,
    runs: Iterable[int] | None = None,
    promote: bool = True,
    include_ci: bool = True,
) -> dict[str, Any]:
    """Build summary.json + learning_curves.csv and optionally promote models."""
    log_path = Path(log_dir) if log_dir is not None else Path(config.TRAIN_LOG_DIR)
    checkpoint_path = Path(checkpoint_dir) if checkpoint_dir is not None else Path(config.CHECKPOINT_DIR)
    log_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    run_filter = None if runs is None else [int(run) for run in runs]

    per_algorithm: dict[str, Any] = {}
    curves: list[dict[str, Any]] = []
    promotions: list[dict[str, Any]] = []
    table_rows: list[list[str]] = []
    for algorithm in algorithms:
        records = load_run_records(log_path, algorithm, runs=run_filter)
        summary = summarize_algorithm(algorithm, records, include_ci=include_ci)
        per_algorithm[algorithm] = summary
        curves.extend(build_learning_curves(algorithm, records))
        if promote:
            promotions.append(promote_best(algorithm, records, checkpoint_path))
        table_rows.append(
            [
                str(summary["label"]),
                format_pm(summary["win_rate"], 4),
                format_pm(summary["total_score"], 1),
                format_pm(summary["cpu_time_seconds"], 1),
            ]
        )

    curves_csv = write_learning_curves_csv(log_path / "learning_curves.csv", curves)
    completed_counts = {alg: per_algorithm[alg]["n_runs"] for alg in algorithms}
    result: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol": {
            "alpha": config.ALPHA,
            "epsilon": config.EPSILON,
            "games": config.TRAIN_GAMES,
            "runs": config.NUM_RUNS,
            "eval_games": config.EVAL_GAMES,
            "curve_eval_interval": config.CURVE_EVAL_INTERVAL,
            "curve_eval_games": config.CURVE_EVAL_GAMES,
            "win_tile": config.WIN_TILE,
            "network": config.NETWORK,
            "num_tuples": config.NUM_TUPLES,
            "num_values": config.NUM_VALUES,
            "total_weights": config.TOTAL_WEIGHTS,
        },
        "completed_runs": completed_counts,
        "algorithms": per_algorithm,
        "table": {
            "header": ["Algorithm", "Winning rate", "Total score", "CPU time [s]"],
            "rows": table_rows,
        },
        "promotions": promotions,
        "learning_curves_csv": str(curves_csv),
        "learning_curves": curves,
        "log_dir": str(log_path),
        "checkpoint_dir": str(checkpoint_path),
    }
    summary_path = log_path / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    result["summary_path"] = str(summary_path)
    return result