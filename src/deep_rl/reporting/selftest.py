"""Synthetic end-to-end self-test for the reporting pipeline.

Runs both CLI entry points against *synthetic* new-method logs written into a
temporary directory (never into the formal ``outputs/`` tree), while reading
the real frozen 2014 baseline read-only.  This verifies the loader/validator,
Wilson + bootstrap recomputation, five-series merged plots, LaTeX generation
and Tectonic compilation before/without real training logs.

Usage::

    python -m src.deep_rl.reporting.selftest            # compile PDFs too
    python -m src.deep_rl.reporting.selftest --skip-pdf
    python -m src.deep_rl.reporting.selftest --keep     # keep temp dir for inspection
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.metrics import compute_evaluation_metrics  # noqa: E402
from src.deep_rl.reporting.formatting import num_math  # noqa: E402
from src.deep_rl.reporting.io_utils import (  # noqa: E402
    read_json,
    sha256_file,
    write_csv,
    write_json,
    write_text,
)
from src.deep_rl.reporting.paths import METHODS, PROJECT_ROOT as ROOT  # noqa: E402

EVAL_SEED_BASE = 21240617
N_EVAL = 1000
TRAIN_SEED = 20261216
BOOTSTRAP_SEED = 20261216
BOOTSTRAP_RESAMPLES = 10000
CHECKPOINT_OFFSETS = {"fc_cnn_td_afterstate": 17, "fc_cnn_double_dqn": 23}
PLANNED_GAMES = 500000
EARLY_STOP_METHOD = "fc_cnn_double_dqn"
EARLY_STOP_GAMES = 250000

PROGRESS_COLUMNS = [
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
    "mean_episode_steps",
    "epsilon",
]

PROFILES: dict[str, dict[str, Any]] = {
    "fc_cnn_td_afterstate": {
        "win_cap": 0.915,
        "win_mid": 0.36,
        "win_slope": 9.5,
        "win_score_base": 39000.0,
        "win_score_gain": 13000.0,
        "lose_score_base": 5600.0,
        "lose_score_gain": 5200.0,
        "cpu_base": 420.0,
        "cpu_gain": 9600.0,
        "wall_base": 820.0,
        "wall_gain": 17800.0,
        "sigma": 0.30,
        "param_count": 2927009,
        "algo": "td_afterstate",
        "exp_name": "fc_cnn_global_embedding_td_afterstate",
        "config_file": "fc_cnn_td_afterstate.yaml",
    },
    "fc_cnn_double_dqn": {
        # Mirrors the real early-stopped DDQN negative result: it does not
        # learn to reach 2048 before the user-authorized stop at 250k games.
        "win_cap": 0.12,
        "win_mid": 0.80,
        "win_slope": 10.0,
        "win_score_base": 25000.0,
        "win_score_gain": 9000.0,
        "lose_score_base": 4500.0,
        "lose_score_gain": 3800.0,
        "cpu_base": 320.0,
        "cpu_gain": 10400.0,
        "wall_base": 650.0,
        "wall_gain": 15200.0,
        "sigma": 0.32,
        "param_count": 2927780,
        "algo": "double_dqn",
        "exp_name": "fc_cnn_global_embedding_double_dqn",
        "config_file": "fc_cnn_double_dqn.yaml",
    },
}


def _synthetic_hardware() -> dict[str, Any]:
    return {
        "platform": "Windows-11-10.0.22631-SP0 (synthetic self-test)",
        "system": "Windows",
        "machine": "AMD64",
        "python_version": "3.11.13",
        "python_executable": "synthetic",
        "cpu_name": "Intel Core i9-14900HX",
        "cpu_logical_cores": 32,
        "total_memory_bytes": 34359738368,
        "nvidia_smi": {
            "name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "driver_version": "566.36",
            "memory_total_mib": "8188",
            "memory_used_mib": "1024",
            "utilization_gpu_pct": "97",
        },
        "numba_version": "0.68.0",
        "torch_version": "2.5.1+cu121",
        "cuda_version": "12.1",
        "cudnn_version": 90100,
        "cuda_available": True,
        "gpu": {
            "name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "total_memory_bytes": 8589934592,
            "total_memory_mib": 8192.0,
            "multi_processor_count": 24,
            "compute_capability": "8.9",
        },
        "gpu_device_count": 1,
        "numpy_version": "2.4.6",
        "collected_at": "2026-12-16T13:00:00+08:00 (synthetic self-test)",
    }


def _simulate_checkpoint(
    profile: dict[str, Any], k: int, *, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    progress = k / 50.0
    if k == 0:
        p_win = 0.0
    else:
        p_win = profile["win_cap"] / (1.0 + math.exp(-(progress - profile["win_mid"]) * profile["win_slope"]))
    win = rng.random(N_EVAL) < p_win
    scores = np.empty(N_EVAL, dtype=np.float64)
    tiles = np.empty(N_EVAL, dtype=np.int64)
    sigma = float(profile["sigma"])
    lose_mask = ~win
    if lose_mask.any():
        n_lose = int(lose_mask.sum())
        mean_lose = profile["lose_score_base"] + profile["lose_score_gain"] * progress
        values = rng.lognormal(mean=math.log(mean_lose) - 0.5 * sigma * sigma, sigma=sigma, size=n_lose)
        scores[lose_mask] = values
        tiles[lose_mask] = np.where(
            values < 1500,
            128,
            np.where(values < 3000, 256, np.where(values < 6000, 512, 1024)),
        )
    n_win = int(win.sum())
    if n_win:
        mean_win = profile["win_score_base"] + profile["win_score_gain"] * progress
        values = rng.lognormal(mean=math.log(mean_win) - 0.5 * sigma * sigma, sigma=sigma, size=n_win)
        scores[win] = values
        r = rng.random(n_win)
        p_4096 = min(0.50, 0.10 + 0.28 * progress)
        p_8192 = min(0.12, 0.01 + 0.06 * progress)
        p_16384 = 0.002
        tile_win = np.full(n_win, 2048, dtype=np.int64)
        tile_win[r < p_8192] = 8192
        tile_win[(r >= p_8192) & (r < p_8192 + p_4096)] = 4096
        tile_win[r >= 1.0 - p_16384] = 16384
        tiles[win] = tile_win
    scores = np.maximum(100.0, np.round(scores)).astype(np.float64)
    steps = np.maximum(20, (180.0 + scores / 18.0 + rng.normal(0.0, 130.0, N_EVAL))).astype(np.int64)
    reached = tiles >= 2048
    return scores, tiles, reached, steps


def create_synthetic_logs(root: str | Path) -> dict[str, Path]:
    """Create synthetic new-method logs under ``root`` (which must be temporary)."""
    root = Path(root)
    logs = root / "logs"
    checkpoints = root / "checkpoints"
    figures = root / "figures"
    report_deep = root / "report_deep"
    report_full = root / "report_full"
    for directory in (logs, checkpoints, figures, report_deep, report_full):
        directory.mkdir(parents=True, exist_ok=True)
    (logs / "report").mkdir(parents=True, exist_ok=True)

    seeds = [EVAL_SEED_BASE + i for i in range(N_EVAL)]
    seed_csv = ",".join(str(s) for s in seeds)
    import hashlib

    seed_sha = hashlib.sha256(seed_csv.encode("utf-8")).hexdigest()
    config_dir = ROOT / "configs" / "deep_rl"

    for method in METHODS:
        profile = PROFILES[method]
        early_stopped = method == EARLY_STOP_METHOD
        total_games = EARLY_STOP_GAMES if early_stopped else PLANNED_GAMES
        n_points = total_games // 10000 + 1
        log_dir = logs / method
        log_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = checkpoints / method
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_ckpt = ckpt_dir / "final.pt"
        final_ckpt.write_bytes(b"SYNTHETIC-SELF-TEST-CHECKPOINT-NOT-A-REAL-MODEL\n")

        config_path = config_dir / profile["config_file"]
        config_text = config_path.read_text(encoding="utf-8")
        write_text(log_dir / "config_resolved.yaml", config_text)

        progress_rows: list[dict[str, Any]] = []
        episode_rows: list[dict[str, Any]] = []
        prev_games = 0
        cum_env = 0
        final_metrics: dict[str, Any] = {}
        final_cpu = final_wall = 0.0
        rng = np.random.default_rng(TRAIN_SEED + (0 if method == "fc_cnn_td_afterstate" else 99))
        for k in range(n_points):
            nominal = k * 10000
            offset = CHECKPOINT_OFFSETS[method]
            if k == 0:
                games = 0
            elif k == n_points - 1:
                games = total_games
            elif k % 5 == 0:
                # Persisted 50k-multiple checkpoints are exactly on the nominal
                # boundary; the 10k-only progress rows may overshoot slightly.
                games = nominal
            else:
                games = nominal + offset
            progress = min(1.0, k / 50.0)
            delta_games = games - prev_games
            steps_per_train_game = 520.0 + 1400.0 * progress + float(rng.normal(0.0, 25.0))
            cum_env += int(delta_games * max(100.0, steps_per_train_game))
            prev_games = games
            scores, tiles, reached, steps = _simulate_checkpoint(
                profile, k, seed=TRAIN_SEED + k * 101 + (11 if method == "fc_cnn_td_afterstate" else 53)
            )
            metrics = compute_evaluation_metrics(
                scores,
                tiles,
                steps,
                reached_2048=reached,
                bootstrap_resamples=BOOTSTRAP_RESAMPLES,
                bootstrap_seed=BOOTSTRAP_SEED,
                confidence=0.95,
            )
            cpu = round(profile["cpu_base"] + profile["cpu_gain"] * (progress ** 1.12), 2)
            wall = round(profile["wall_base"] + profile["wall_gain"] * (progress ** 1.08), 2)
            if k == n_points - 1:
                final_metrics = dict(metrics)
                final_cpu, final_wall = cpu, wall
            optimizer_updates = (
                cum_env // 1024
                if method == "fc_cnn_td_afterstate"
                else max(0, (cum_env - 50000) // 4)
            )
            epsilon = (
                None
                if method == "fc_cnn_td_afterstate"
                else max(0.1, 1.0 - 0.9 * min(1.0, cum_env / 1_000_000.0))
            )
            progress_rows.append(
                {
                    "training_games": games,
                    "env_steps": cum_env,
                    "generated_positions": cum_env,
                    "optimizer_updates": optimizer_updates,
                    "eval_games": N_EVAL,
                    "winning_rate": metrics["winning_rate"],
                    "winning_rate_ci_low": metrics["winning_rate_ci_low"],
                    "winning_rate_ci_high": metrics["winning_rate_ci_high"],
                    "mean_total_score": metrics["mean_total_score"],
                    "mean_total_score_ci_low": metrics["mean_total_score_ci_low"],
                    "mean_total_score_ci_high": metrics["mean_total_score_ci_high"],
                    "std_total_score": metrics["std_total_score"],
                    "median_total_score": metrics["median_total_score"],
                    "rate_2048": metrics["rate_2048"],
                    "rate_4096": metrics["rate_4096"],
                    "rate_8192": metrics["rate_8192"],
                    "rate_16384": metrics["rate_16384"],
                    "rate_32768": metrics["rate_32768"],
                    "train_cpu_time_s": cpu,
                    "train_wall_time_s": wall,
                    # The real trainer logs the *training* episode mean here
                    # (with an evaluation-mean fallback only when no training
                    # episode has finished yet), not the evaluation mean.
                    "mean_episode_steps": (
                        float(metrics["mean_episode_steps"])
                        if k == 0
                        else round(float(metrics["mean_episode_steps"]) * 0.88, 2)
                    ),
                    "epsilon": epsilon,
                }
            )
            for i in range(N_EVAL):
                episode_rows.append(
                    {
                        "checkpoint_game": games,
                        "eval_seed": seeds[i],
                        "score": int(scores[i]),
                        "max_tile": int(tiles[i]),
                        "reached_2048": bool(reached[i]),
                        "steps": int(steps[i]),
                    }
                )

        write_csv(log_dir / "training_progress.csv", PROGRESS_COLUMNS, progress_rows)
        write_csv(
            log_dir / "evaluation_episodes.csv",
            ["checkpoint_game", "eval_seed", "score", "max_tile", "reached_2048", "steps"],
            episode_rows,
        )

        final_metrics["mean_episode_steps"] = float(progress_rows[-1]["mean_episode_steps"])
        final_metrics.pop("median_episode_steps", None)
        final_metrics.update(
            {
                "training_games": total_games,
                "training_runs": 1,
                "n_train_runs": 1,
                "train_cpu_time_s": final_cpu,
                "train_wall_time_s": final_wall,
                "max_tile": int(final_metrics["max_tile"]),
            }
        )
        eval_wall = 180.0
        eval_cpu = 90.0
        total_wall = round(final_wall + eval_wall + 60.0, 2)
        total_cpu = round(final_cpu + eval_cpu, 2)
        output_dim = 1 if method == "fc_cnn_td_afterstate" else 4
        # Synthetic same-run resume for the TD method (resume_count=1).
        resume_count = 1 if method == "fc_cnn_td_afterstate" else 0
        resume_history: list[dict[str, Any]] = []
        if resume_count:
            resume_row = progress_rows[43]  # 430k checkpoint before the interruption
            latest_dir = ckpt_dir / "cache"
            latest_dir.mkdir(parents=True, exist_ok=True)
            latest_file = latest_dir / "latest.pt"
            latest_file.write_bytes(b"SYNTHETIC-SELF-TEST-RESUME-CHECKPOINT\n")
            resume_history = [
                {
                    "resumed_at": "2026-12-17T09:43:02+0800",
                    "from_checkpoint": str(latest_file),
                    "completed_games": int(resume_row["training_games"]),
                    "env_steps": int(resume_row["env_steps"]),
                    "optimizer_updates": int(resume_row["optimizer_updates"]),
                    "resume_count": 1,
                }
            ]
        summary: dict[str, Any] = {
            "method": method,
            "algorithm": profile["algo"],
            "experiment_name": profile["exp_name"],
            "status": "early_stopped" if early_stopped else "completed",
            "created_at": "2026-12-16T12:55:00+08:00",
            "completed_at": "2026-12-16T13:00:00+08:00",
            "seed": TRAIN_SEED,
            "training_runs": 1,
            "n_train_runs": 1,
            "training_games": total_games,
            "planned_training_games": PLANNED_GAMES,
            "completed_games": total_games,
            "early_stopped": early_stopped,
            "early_stop": (
                {
                    "stopped_at_games": EARLY_STOP_GAMES,
                    "planned_games": PLANNED_GAMES,
                    "authorized_by": "user",
                    "decided_at": "2026-12-16T22:03:27+0800",
                    "reason": "SYNTHETIC self-test: fixed configuration did not learn to reach 2048.",
                    "hyperparameters_changed": False,
                    "checkpoint_selected_by_score": False,
                }
                if early_stopped
                else {}
            ),
            "eval_games": N_EVAL,
            "eval_interval_games": 10000,
            "checkpoint_interval_games": 50000,
            "env_steps": progress_rows[-1]["env_steps"],
            "generated_positions": progress_rows[-1]["generated_positions"],
            "optimizer_updates": progress_rows[-1]["optimizer_updates"],
            "resume_count": resume_count,
            "resume_history": resume_history,
            "final_checkpoint": str(final_ckpt),
            "eval_seed_base": EVAL_SEED_BASE,
            "evaluation_seeds": {
                "base": EVAL_SEED_BASE,
                "count": N_EVAL,
                "scheme": "base+i",
                "sha256": seed_sha,
            },
            "eval_seed_list_sha256": seed_sha,
            "config": {
                "experiment": {
                    "name": profile["exp_name"],
                    "method": method,
                    "training_games": 500000,
                    "training_runs": 1,
                    "train_seed": TRAIN_SEED,
                    "eval_seed_base": EVAL_SEED_BASE,
                    "eval_games": N_EVAL,
                    "eval_interval_games": 10000,
                    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "confidence_level": 0.95,
                }
            },
            "hardware": _synthetic_hardware(),
            "device": "cuda",
            "device_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "timing": {
                # Same key names as the real trainer's timing.state_dict().
                "train_cpu_time_s": final_cpu,
                "train_wall_time_s": final_wall,
                "evaluation_cpu_time_s": eval_cpu,
                "evaluation_wall_time_s": eval_wall,
                "checkpoint_save_wall_time_s": 5.0,
                "total_wall_time_s": total_wall,
                "total_cpu_time_s": total_cpu,
                "note": "SYNTHETIC SELF-TEST timings; CPU process_time excludes GPU kernel time.",
            },
            "final_metrics": final_metrics,
            "ci_methodology": {
                "scope": "evaluation-game-level, 1000 evaluation games, 1 training run",
                "winning_rate": "Wilson score 95% interval",
                "mean_total_score": "percentile bootstrap, 10000 resamples, fixed seed 20261216",
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "confidence_level": 0.95,
                "note": "Synthetic self-test data only; not a real experiment.",
            },
            "protocol": {
                "planned_training_games": PLANNED_GAMES,
                "training_games": total_games,
                "early_stopped": early_stopped,
                "training_runs": 1,
                "eval_games": N_EVAL,
                "eval_interval_games": 10000,
                "eval_seed_base": EVAL_SEED_BASE,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
            "model_architecture": {
                "name": "fc_cnn_global_embedding",
                "tile_one_hot_channels": 16,
                "position_channels": 8,
                "global_fc_dims": [32, 128],
                "conv_channels": [256, 512],
                "dense_dims": [1024, 256],
                "output_dim": output_dim,
            },
            "parameter_count": profile["param_count"],
            "saturation_count": 0,
            "saturation_occurred": False,
            "notes": "SYNTHETIC SELF-TEST DATA generated by src.deep_rl.reporting.selftest; NOT a real run.",
        }
        if method == "fc_cnn_double_dqn":
            summary["target_sync_count"] = int(progress_rows[-1]["optimizer_updates"] // 10000)
        write_json(log_dir / "run_summary.json", summary)

        # Post-hoc best checkpoint reference (persisted 50k multiples only;
        # reference only, NOT a formal result).
        best_candidates = [
            row for row in progress_rows if int(row["training_games"]) % 50000 == 0
        ]
        if best_candidates:
            best_row = min(
                best_candidates,
                key=lambda item: (
                    -float(item["winning_rate"]),
                    -float(item["mean_total_score"]),
                    int(item["training_games"]),
                ),
            )
            best_games = int(best_row["training_games"])
            best_max_tile = max(
                int(row["max_tile"]) for row in episode_rows if int(row["checkpoint_game"]) == best_games
            )
            best_path = ckpt_dir / "best.pt"
            best_path.write_bytes(b"SYNTHETIC-SELF-TEST-BEST-REFERENCE-NOT-A-REAL-MODEL\n")
            cache_dir = ckpt_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"episode_{best_games:06d}.pt"
            cache_path.write_bytes(b"SYNTHETIC-SELF-TEST-CACHED-CHECKPOINT\n")
            best_payload = {
                "method": method,
                "formal_result": {
                    "checkpoint": str(final_ckpt),
                    "training_games": total_games,
                    "winning_rate": progress_rows[-1]["winning_rate"],
                    "mean_total_score": progress_rows[-1]["mean_total_score"],
                    "note": "SYNTHETIC self-test formal final checkpoint.",
                },
                "best_post_hoc": {
                    "checkpoint": str(best_path),
                    "source_checkpoint": str(cache_path),
                    "training_games": best_games,
                    "winning_rate": best_row["winning_rate"],
                    "winning_rate_ci_low": best_row["winning_rate_ci_low"],
                    "winning_rate_ci_high": best_row["winning_rate_ci_high"],
                    "mean_total_score": best_row["mean_total_score"],
                    "mean_total_score_ci_low": best_row["mean_total_score_ci_low"],
                    "mean_total_score_ci_high": best_row["mean_total_score_ci_high"],
                    "max_tile": best_max_tile,
                },
                "criterion": "highest evaluation winning_rate; tie-break mean_total_score; tie-break smaller training_games",
                "note": (
                    "SYNTHETIC self-test post-hoc best reference; NOT the formal result; "
                    "not used for tuning. Formal result uses final.pt."
                ),
                "candidates": [
                    {
                        "training_games": int(row["training_games"]),
                        "winning_rate": row["winning_rate"],
                        "mean_total_score": row["mean_total_score"],
                        "checkpoint": str(cache_dir / f"episode_{int(row['training_games']):06d}.pt"),
                    }
                    for row in best_candidates
                ],
                "updated_at": "2026-12-16T23:30:00+0800",
            }
            write_json(logs / "report" / f"best_checkpoint_{method}.json", best_payload)

    return {
        "root": root,
        "logs": logs,
        "checkpoints": checkpoints,
        "figures": figures,
        "report_deep": report_deep,
        "report_full": report_full,
    }


def _child_env() -> dict[str, str]:
    import os

    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    return env


def _run(cmd: list[str], *, quiet: bool = False) -> subprocess.CompletedProcess[str]:
    if not quiet:
        print("$ " + " ".join(str(part) for part in cmd))
    return subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_child_env(),
        timeout=900,
        check=False,
    )


def run_selftest(*, keep: bool = False, compile_pdf: bool = True, quiet: bool = False) -> int:
    temp_root = Path(tempfile.mkdtemp(prefix="deep_rl_reporting_selftest_"))
    created: dict[str, Path] = {}
    started = time.perf_counter()
    baseline_files = [
        PROJECT_ROOT / "outputs" / "logs" / "training" / "learning_curves.csv",
        PROJECT_ROOT / "outputs" / "logs" / "training" / "summary.json",
        PROJECT_ROOT / "outputs" / "reports" / "reproduce" / "reproduce.tex",
    ]
    baseline_hashes_before = {str(p): sha256_file(p) for p in baseline_files if p.exists()}
    ok = True
    try:
        created = create_synthetic_logs(temp_root)
        logs = created["logs"]
        figures = created["figures"]
        report_deep = created["report_deep"]
        report_full = created["report_full"]

        cmd_eval = [
            sys.executable,
            str(PROJECT_ROOT / "main" / "evaluate_deep_rl.py"),
            "--all",
            "--project-root",
            str(PROJECT_ROOT),
            "--log-root",
            str(logs),
            "--figure-dir",
            str(figures),
            "--report-dir",
            str(report_deep),
        ]
        if not compile_pdf:
            cmd_eval.append("--skip-pdf")
        proc_eval = _run(cmd_eval, quiet=quiet)
        if proc_eval.returncode != 0:
            ok = False
            print("[selftest] evaluate_deep_rl.py FAILED")
            print(proc_eval.stdout[-4000:])
            print(proc_eval.stderr[-4000:], file=sys.stderr)
            return 1

        cmd_compare = [
            sys.executable,
            str(PROJECT_ROOT / "main" / "compare_deep_rl.py"),
            "--include-existing-2014",
            "--project-root",
            str(PROJECT_ROOT),
            "--log-root",
            str(logs),
            "--baseline-log-dir",
            str(PROJECT_ROOT / "outputs" / "logs" / "training"),
            "--reproduce-tex",
            str(PROJECT_ROOT / "outputs" / "reports" / "reproduce" / "reproduce.tex"),
            "--figure-dir",
            str(figures),
            "--report-dir",
            str(report_full),
        ]
        if not compile_pdf:
            cmd_compare.append("--skip-pdf")
        proc_compare = _run(cmd_compare, quiet=quiet)
        if proc_compare.returncode != 0:
            ok = False
            print("[selftest] compare_deep_rl.py FAILED")
            print(proc_compare.stdout[-4000:])
            print(proc_compare.stderr[-4000:], file=sys.stderr)
            return 1

        # -- verify all expected deliverables ---------------------------------
        required = [
            report_deep / "deep_rl.tex",
            report_deep / "figures" / "fc_cnn_td_afterstate_curve.pdf",
            report_deep / "figures" / "fc_cnn_double_dqn_curve.pdf",
            report_full / "deep_rl_comparison.tex",
            report_full / "figures" / "winning_rate_vs_training_games.pdf",
            report_full / "figures" / "mean_total_score_vs_training_games.pdf",
            figures / "fc_cnn_td_afterstate_curve.png",
            figures / "fc_cnn_double_dqn_curve.png",
            figures / "winning_rate_vs_training_games.png",
            figures / "mean_total_score_vs_training_games.png",
            logs / "report" / "new_method_curves.csv",
            logs / "report" / "merged_curves.csv",
            logs / "report" / "merged_final_table.csv",
            logs / "report" / "posthoc_best_summary.csv",
            logs / "report" / "evaluation_manifest.json",
            logs / "report" / "comparison_manifest.json",
            logs / "report" / "baseline_crosscheck.json",
        ]
        if compile_pdf:
            required.extend([report_deep / "deep_rl.pdf", report_full / "deep_rl_comparison.pdf"])
        missing = [str(p) for p in required if not p.exists() or p.stat().st_size == 0]
        if missing:
            ok = False
            print("[selftest] missing/empty expected outputs:")
            for path in missing:
                print("  -", path)
            return 1

        eval_manifest = read_json(logs / "report" / "evaluation_manifest.json")
        cmp_manifest = read_json(logs / "report" / "comparison_manifest.json")
        cc = read_json(logs / "report" / "baseline_crosscheck.json")
        if not eval_manifest["self_check"]["ok"]:
            ok = False
            print("[selftest] evaluation manifest self-check not ok")
        if not cmp_manifest["self_check"]["ok"]:
            ok = False
            print("[selftest] comparison manifest self-check not ok")
        if not cc.get("ok"):
            ok = False
            print("[selftest] real baseline cross-check did not pass")
        expected_merged_rows = 3 * 20 + 51 + 26
        if cmp_manifest["merged_curves_rows"] != expected_merged_rows:
            ok = False
            print(f"[selftest] unexpected merged row count: {cmp_manifest['merged_curves_rows']}")
        if cc["reproduce_tex_vs_summary"]["cells_passed"] != 12:
            ok = False
            print("[selftest] reproduce.tex Table II cross-check cell count unexpected")

        # report numbers must be present in the generated .tex
        deep_tex = (report_deep / "deep_rl.tex").read_text(encoding="utf-8")
        full_tex = (report_full / "deep_rl_comparison.tex").read_text(encoding="utf-8")
        dd_payload = read_json(logs / "fc_cnn_double_dqn" / "final_evaluation.json")
        if (
            not dd_payload.get("early_stopped")
            or dd_payload.get("training_games") != 250000
            or dd_payload.get("planned_training_games") != 500000
            or dd_payload.get("final_metrics", {}).get("early_stopped") is not True
        ):
            ok = False
            print("[selftest] DDQN early-stop metadata missing from final_evaluation.json")
        for bit in ("early-stopped", "early stop", "250\\,000"):
            if bit not in deep_tex:
                ok = False
                print(f"[selftest] early-stop disclosure {bit!r} missing in deep_rl.tex")
            if bit not in full_tex:
                ok = False
                print(f"[selftest] early-stop disclosure {bit!r} missing in deep_rl_comparison.tex")
        for bit in ("Post-hoc best", "仅参考", "formal final", "post-hoc best"):
            if bit not in deep_tex:
                ok = False
                print(f"[selftest] post-hoc best reference text {bit!r} missing in deep_rl.tex")
            if bit not in full_tex:
                ok = False
                print(f"[selftest] post-hoc best reference text {bit!r} missing in deep_rl_comparison.tex")
        for bit in ("中断恢复", "resume\\_count}=1"):
            if bit not in deep_tex:
                ok = False
                print(f"[selftest] resume disclosure {bit!r} missing in deep_rl.tex")
            if bit not in full_tex:
                ok = False
                print(f"[selftest] resume disclosure {bit!r} missing in deep_rl_comparison.tex")
        resume_manifest = {item["method"]: item for item in eval_manifest.get("resume", [])}
        if (
            resume_manifest.get("fc_cnn_td_afterstate", {}).get("resume_count") != 1
            or len(resume_manifest.get("fc_cnn_td_afterstate", {}).get("resume_history") or []) != 1
            or resume_manifest.get("fc_cnn_double_dqn", {}).get("resume_count") != 0
        ):
            ok = False
            print("[selftest] resume manifest mismatch")
        for manifest_name, manifest in (("evaluation", eval_manifest), ("comparison", cmp_manifest)):
            refs = manifest.get("post_hoc_best_reference") or []
            if len(refs) != len(METHODS) or not all(item.get("available") and item.get("is_formal_result") is False for item in refs):
                ok = False
                print(f"[selftest] {manifest_name} manifest post_hoc_best_reference incomplete")
            if not all((item.get("selection") or {}).get("verified") for item in refs):
                ok = False
                print(f"[selftest] {manifest_name} manifest post-hoc selection not verified")
        budget_by_method = {item["method"]: item for item in eval_manifest["training_budget"]}
        if (
            not budget_by_method["fc_cnn_double_dqn"]["early_stopped"]
            or budget_by_method["fc_cnn_double_dqn"]["actual_training_games"] != 250000
            or budget_by_method["fc_cnn_td_afterstate"]["actual_training_games"] != 500000
        ):
            ok = False
            print("[selftest] manifest training_budget mismatch")
        for method in METHODS:
            payload = read_json(logs / method / "final_evaluation.json")
            fm = payload["final_metrics"]
            posthoc = payload.get("post_hoc_best_reference") or {}
            if posthoc.get("is_formal_result") is not False or not posthoc.get("available"):
                ok = False
                print(f"[selftest] {method}: final_evaluation post_hoc_best_reference metadata invalid")
            if method == "fc_cnn_td_afterstate":
                if (payload.get("resume") or {}).get("resume_count") != 1 or payload.get("n_train_runs") != 1:
                    ok = False
                    print("[selftest] TD final_evaluation resume metadata invalid")
            elif (payload.get("resume") or {}).get("resume_count") != 0:
                ok = False
                print("[selftest] DDQN resume_count metadata should be 0")
            for needle in (
                num_math(fm["winning_rate"], "rate"),
                num_math(fm["mean_total_score"], "score"),
                num_math(fm["winning_rate_ci_low"], "rate"),
                num_math(fm["mean_total_score_ci_low"], "score"),
            ):
                if needle not in deep_tex:
                    ok = False
                    print(f"[selftest] missing synthetic value {needle!r} in deep_rl.tex")
                if needle not in full_tex:
                    ok = False
                    print(f"[selftest] missing synthetic value {needle!r} in deep_rl_comparison.tex")
        for baseline_needle in ("0.4757", "20\\,394.8", "0.9426", "68\\,708.8", "0.9033", "51\\,282.7"):
            if baseline_needle not in full_tex:
                ok = False
                print(f"[selftest] missing baseline value {baseline_needle!r} in full report")

        # baseline files must be untouched by the self-test
        baseline_hashes_after = {str(p): sha256_file(p) for p in baseline_files if p.exists()}
        if baseline_hashes_before != baseline_hashes_after:
            ok = False
            print("[selftest] WARNING: baseline file hashes changed during self-test")

        elapsed = time.perf_counter() - started
        if ok:
            print(f"[selftest] PASS in {elapsed:.1f}s (synthetic logs; real baseline read-only)")
            print(f"[selftest] temp root: {temp_root}")
            print(
                f"[selftest] synthetic final results: "
                + "; ".join(
                    f"{m}: win={read_json(logs / m / 'final_evaluation.json')['final_metrics']['winning_rate']:.4f}, "
                    f"score={read_json(logs / m / 'final_evaluation.json')['final_metrics']['mean_total_score']:.1f}"
                    for m in METHODS
                )
            )
            print(f"[selftest] baseline cross-check: {cc['checks_passed']}/{cc['checks_total']} checks; merged rows: {cmp_manifest['merged_curves_rows']}")
        else:
            print("[selftest] FAILED (kept temp dir for inspection)")
            print(f"[selftest] temp root: {temp_root}")
        return 0 if ok else 1
    finally:
        if keep or not ok:
            print(f"[selftest] kept temporary directory: {temp_root}")
        else:
            shutil.rmtree(temp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", action="store_true", help="keep the temporary synthetic-log directory")
    parser.add_argument("--skip-pdf", action="store_true", help="skip Tectonic compilation in the self-test")
    parser.add_argument("--quiet", action="store_true", help="suppress child command output")
    args = parser.parse_args(argv)
    return run_selftest(keep=args.keep, compile_pdf=not args.skip_pdf, quiet=args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
