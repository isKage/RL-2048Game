"""Tests for the campaign statistics and the reporting scripts.

Covers:

* :mod:`src.reproduce.training.campaign` statistics (``t_critical_975``, ``mean_ci``,
  ``format_pm``), run-log loading, aggregation, learning curves, best-run
  selection and model promotion on synthetic runs in temporary directories;
* the ``summary.json`` / ``learning_curves.csv`` schema validators and the
  cross-check between the two files;
* ``tests/report/plot_results.py`` (figure structure, CLI, no NaN / empty
  output, error handling) on a synthetic 30-run x 20-point summary;
* ``tests/report/table_results.py`` (text / Markdown / LaTeX Table II, paper
  comparison, ``--check-tex`` consistency check);
* the final report assets (``reproduce.tex`` / ``reproduce.pdf`` / figures)
  when they exist, skipped gracefully otherwise.

All temporary files live in the OS temp directory; the real ``outputs/``
tree is never modified.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.reproduce import config
from src.reproduce.models.serialization import load_checkpoint, read_checkpoint_metadata, save_checkpoint
from src.reproduce.training import campaign
from tests.report import common, plot_results, table_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLOT_SCRIPT = PROJECT_ROOT / "tests" / "report" / "plot_results.py"
TABLE_SCRIPT = PROJECT_ROOT / "tests" / "report" / "table_results.py"
REPORT_TEX = Path(config.REPRODUCE_REPORT_DIR) / "reproduce.tex"
REPORT_PDF = Path(config.REPRODUCE_REPORT_DIR) / "reproduce.pdf"
REPORT_FIGURE_DIR = Path(config.REPRODUCE_REPORT_DIR) / "figures"
REPORT_SUMMARY = Path(config.TRAIN_LOG_DIR) / "summary.json"
REPORT_CURVES = Path(config.TRAIN_LOG_DIR) / "learning_curves.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalise_pm(text: str) -> str:
    return str(text).replace("+/-", "±")


def _run_in_process(function, argv: list[str]) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = function(argv)
    return int(code), stdout.getvalue(), stderr.getvalue()


def _copy_run_jsons(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(source).glob("*_run[0-9][0-9].json")):
        shutil.copy2(path, target / path.name)


def _write_json(path: Path, data) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Synthetic small campaign (3 runs per algorithm + extra edge-case files)
# ---------------------------------------------------------------------------
SMALL_POINTS = (10_000, 20_000, 30_000)
SMALL_CURVE_EVAL_GAMES = 100
SMALL_FINAL_EVAL_GAMES = 1_000
#: (final win rate, final total score, final CPU seconds) per run, per algorithm.
SMALL_TARGETS = {
    "q-learning": [(0.40, 19000.0, 70.0), (0.50, 20000.0, 80.0), (0.60, 21000.0, 90.0)],
    "td-state": [(0.80, 47000.0, 300.0), (0.85, 48000.0, 400.0), (0.90, 49000.0, 500.0)],
    "td-afterstate": [(0.86, 49000.0, 200.0), (0.90, 50000.0, 250.0), (0.94, 51000.0, 300.0)],
}


def _small_evaluations(final_win: float, final_score: float, final_cpu: float) -> list[dict]:
    """One run's evaluation history: two curve points and the final evaluation."""
    rows: list[dict] = []
    for index, point in enumerate(SMALL_POINTS):
        is_final = index == len(SMALL_POINTS) - 1
        if is_final:
            win, score, cpu, eval_games = final_win, final_score, final_cpu, SMALL_FINAL_EVAL_GAMES
        else:
            raw_win = max(0.0, final_win - 0.25 + 0.10 * index)
            win = round(raw_win * SMALL_CURVE_EVAL_GAMES) / float(SMALL_CURVE_EVAL_GAMES)
            score = round(final_score * (0.70 + 0.20 * index), 2)
            cpu = round(final_cpu * (point / SMALL_POINTS[-1]), 3)
            eval_games = SMALL_CURVE_EVAL_GAMES
        rows.append(
            {
                "trained_games": int(point),
                "win_rate": float(win),
                "mean_score": float(score),
                "std_score": 10000.0,
                "max_tile": 4096,
                "eval_games": int(eval_games),
                "cpu_time_seconds": float(cpu),
            }
        )
    return rows


def _write_run_log(
    log_dir: Path,
    algorithm: str,
    run: int,
    evaluations: list[dict],
    *,
    status: str = "completed",
    checkpoint_final: Path | None = None,
    final: dict | None = None,
) -> Path:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    final_row = dict(final) if final is not None else (dict(evaluations[-1]) if evaluations and status == "completed" else None)
    payload = {
        "algorithm": algorithm,
        "run": int(run),
        "status": status,
        "csv_path": str(log_dir / f"{algorithm}_run{run:02d}.csv"),
        "json_path": str(log_dir / f"{algorithm}_run{run:02d}.json"),
        "config": {
            "algorithm": algorithm,
            "run": int(run),
            "games": SMALL_POINTS[-1],
            "alpha": config.ALPHA,
            "epsilon": config.EPSILON,
            "eval_interval": 10_000,
            "curve_eval_games": SMALL_CURVE_EVAL_GAMES,
            "final_eval_games": SMALL_FINAL_EVAL_GAMES,
        },
        "evaluations": [dict(row) for row in evaluations],
        "num_evaluations": len(evaluations),
        "final": final_row,
        "extra": {"checkpoint_final": str(checkpoint_final) if checkpoint_final is not None else None},
    }
    if final_row is not None:
        for key in ("trained_games", "win_rate", "mean_score", "std_score", "max_tile", "eval_games", "cpu_time_seconds"):
            payload[key] = final_row[key]
    path = log_dir / f"{algorithm}_run{run:02d}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _build_small_campaign(root: Path) -> tuple[Path, Path, dict[str, Path]]:
    root = Path(root)
    log_dir = root / "logs"
    checkpoint_dir = root / "checkpoints"
    cache_dir = checkpoint_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    best_paths: dict[str, Path] = {}
    for algorithm, runs in SMALL_TARGETS.items():
        for run, (win, score, cpu) in enumerate(runs):
            evaluations = _small_evaluations(win, score, cpu)
            checkpoint_path = cache_dir / f"{algorithm}_run{run:02d}_final.npz"
            if run == len(runs) - 1:
                shape = (
                    (4, config.NUM_TUPLES, config.TUPLE_WEIGHTS)
                    if algorithm == "q-learning"
                    else (config.NUM_TUPLES, config.TUPLE_WEIGHTS)
                )
                save_checkpoint(
                    np.zeros(shape, dtype=np.float64),
                    checkpoint_path,
                    metadata={
                        "algorithm": algorithm,
                        "run": run,
                        "seed": config.run_seed(run),
                        "trained_games": SMALL_POINTS[-1],
                        "eval_games": SMALL_FINAL_EVAL_GAMES,
                        "win_rate": win,
                        "mean_score": score,
                    },
                )
                best_paths[algorithm] = checkpoint_path
            _write_run_log(log_dir, algorithm, run, evaluations, checkpoint_final=checkpoint_path)
    # Edge cases: an incomplete run, a malformed JSON and a mismatched algorithm.
    _write_run_log(log_dir, "td-state", 3, _small_evaluations(0.99, 52000.0, 600.0)[:1], status="running")
    (log_dir / "q-learning_run09.json").write_text("{not valid json", encoding="utf-8")
    wrong = _write_run_log(log_dir, "q-learning", 8, _small_evaluations(0.99, 52000.0, 10.0))
    wrong.rename(log_dir / "td-state_run08.json")
    return log_dir, checkpoint_dir, best_paths


# ---------------------------------------------------------------------------
# Synthetic full campaign (30 runs x 20 points) for summary / plotting tests
# ---------------------------------------------------------------------------
FULL_TARGETS = {
    "q-learning": {"win": 0.4796, "score": 20453.40, "cpu": 60.0, "start_win": 0.01, "start_score": 8000.0, "shape": 1.35},
    "td-state": {"win": 0.8672, "score": 48929.66, "cpu": 420.0, "start_win": 0.38, "start_score": 22000.0, "shape": 1.9},
    "td-afterstate": {"win": 0.9062, "score": 51320.93, "cpu": 160.0, "start_win": 0.52, "start_score": 24000.0, "shape": 1.7},
}


def _full_points() -> list[int]:
    return list(
        range(int(config.CURVE_EVAL_INTERVAL), int(config.TRAIN_GAMES), int(config.CURVE_EVAL_INTERVAL))
    ) + [int(config.TRAIN_GAMES)]


def _full_records(n_runs: int | None = None, *, seed: int = 2048) -> list[campaign.RunRecord]:
    """Deterministic synthetic records with the exact paper protocol shape."""
    n_runs = int(config.NUM_RUNS if n_runs is None else n_runs)
    points = _full_points()
    rng = random.Random(seed)
    records: list[campaign.RunRecord] = []
    for algorithm, target in FULL_TARGETS.items():
        for run in range(n_runs):
            run_factor = rng.gauss(0.0, 1.0)
            evaluations: list[dict] = []
            for index, point in enumerate(points):
                fraction = point / float(points[-1])
                progress = 1.0 - (1.0 - fraction) ** target["shape"]
                is_final = index == len(points) - 1
                if is_final:
                    win = max(0.0, min(1.0, target["win"] + 0.045 * run_factor))
                    win = round(win * config.EVAL_GAMES) / float(config.EVAL_GAMES)
                    score = max(1000.0, target["score"] * (1.0 + 0.06 * run_factor + rng.gauss(0.0, 0.025)))
                    cpu = max(1.0, target["cpu"] * (1.0 + 0.08 * rng.gauss(0.0, 1.0)))
                    eval_games = int(config.EVAL_GAMES)
                else:
                    base_win = target["start_win"] + (target["win"] - target["start_win"]) * progress
                    base_score = target["start_score"] + (target["score"] - target["start_score"]) * progress
                    win = max(0.0, min(1.0, base_win + 0.06 * run_factor + rng.gauss(0.0, 0.03)))
                    win = round(win * config.CURVE_EVAL_GAMES) / float(config.CURVE_EVAL_GAMES)
                    score = max(1000.0, base_score * (1.0 + 0.07 * run_factor + rng.gauss(0.0, 0.05)))
                    cpu = max(0.1, target["cpu"] * fraction * (1.0 + 0.08 * rng.gauss(0.0, 1.0)))
                    eval_games = int(config.CURVE_EVAL_GAMES)
                evaluations.append(
                    {
                        "trained_games": int(point),
                        "win_rate": float(win),
                        "mean_score": round(float(score), 2),
                        "std_score": 10000.0,
                        "max_tile": 4096,
                        "eval_games": int(eval_games),
                        "cpu_time_seconds": round(float(cpu), 3),
                    }
                )
            final = dict(evaluations[-1])
            records.append(
                campaign.RunRecord(
                    algorithm=algorithm,
                    run=run,
                    json_path=Path(f"{algorithm}_run{run:02d}.json"),
                    status="completed",
                    evaluations=evaluations,
                    final=final,
                    config={"algorithm": algorithm, "run": run, "games": int(config.TRAIN_GAMES), "alpha": config.ALPHA},
                    extra={"checkpoint_final": None},
                )
            )
    return records


def _write_full_summary(directory: Path, records: list[campaign.RunRecord] | None = None) -> tuple[Path, Path, dict]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = list(records) if records is not None else _full_records()
    algorithms: dict[str, dict] = {}
    curves: list[dict] = []
    table_rows: list[list[str]] = []
    for algorithm in config.ALGORITHMS:
        algorithm_records = [record for record in records if record.algorithm == algorithm]
        stats = campaign.summarize_algorithm(algorithm, algorithm_records)
        algorithms[algorithm] = stats
        curves.extend(campaign.build_learning_curves(algorithm, algorithm_records))
        table_rows.append(
            [
                config.ALGORITHM_LABELS[algorithm],
                campaign.format_pm(stats["win_rate"], 4),
                campaign.format_pm(stats["total_score"], 1),
                campaign.format_pm(stats["cpu_time_seconds"], 1),
            ]
        )
    csv_path = campaign.write_learning_curves_csv(directory / "learning_curves.csv", curves)
    summary = {
        "generated_at": "2026-12-15T23:59:59+08:00",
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
        "completed_runs": {algorithm: algorithms[algorithm]["n_runs"] for algorithm in config.ALGORITHMS},
        "algorithms": algorithms,
        "table": {"header": list(common.TABLE_HEADER), "rows": table_rows},
        "promotions": [],
        "learning_curves_csv": str(csv_path),
        "learning_curves": curves,
        "log_dir": str(directory),
        "checkpoint_dir": str(directory),
    }
    summary_path = _write_json(directory / "summary.json", summary)
    return summary_path, csv_path, summary


# ===========================================================================
# 1. Statistics
# ===========================================================================
class StatisticsTests(unittest.TestCase):
    """Known values for the t critical values, mean/CI and formatting helpers."""

    def test_t_critical_known_values(self) -> None:
        self.assertAlmostEqual(campaign.t_critical_975(29), 2.0452, places=12)
        self.assertAlmostEqual(campaign.t_critical_975(1), 12.7062, places=12)
        self.assertAlmostEqual(campaign.t_critical_975(2), 4.3027, places=12)
        self.assertAlmostEqual(campaign.t_critical_975(4), 2.7764, places=12)
        self.assertAlmostEqual(campaign.t_critical_975(30), 2.0423, places=12)
        self.assertAlmostEqual(campaign.t_critical_975(120), 1.9799, places=12)
        self.assertAlmostEqual(campaign.t_critical_975(121), 1.96, places=12)
        self.assertAlmostEqual(campaign.t_critical_975(500), 1.96, places=12)
        with self.assertRaises(ValueError):
            campaign.t_critical_975(0)
        with self.assertRaises(ValueError):
            campaign.t_critical_975(-3)

    def test_t_critical_interpolation_between_table_rows(self) -> None:
        # df=31 lies between df=30 (2.0423) and df=35 (2.0301).
        expected = 2.0423 + (2.0301 - 2.0423) * (31 - 30) / (35 - 30)
        self.assertAlmostEqual(campaign.t_critical_975(31), expected, places=10)
        self.assertGreater(campaign.t_critical_975(31), campaign.t_critical_975(35))
        self.assertLess(campaign.t_critical_975(31), campaign.t_critical_975(30))
        # Monotonically decreasing in df up to the 1.96 asymptote.
        values = [campaign.t_critical_975(df) for df in (1, 2, 5, 10, 20, 29, 30, 40, 60, 120, 500)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_mean_ci_known_values(self) -> None:
        values = [0.8, 0.9, 1.0]
        result = campaign.mean_ci(values)
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mean"], 0.9, places=12)
        self.assertAlmostEqual(result["std"], 0.1, places=12)
        expected_ci = 4.3027 * 0.1 / math.sqrt(3)
        self.assertAlmostEqual(result["ci_half"], expected_ci, places=12)
        self.assertAlmostEqual(result["min"], 0.8, places=12)
        self.assertAlmostEqual(result["max"], 1.0, places=12)
        # 30 runs: the paper's t_{0.975,29} = 2.0452.
        data = [100.0 + index for index in range(30)]
        result = campaign.mean_ci(data)
        expected = 2.0452 * statistics.stdev(data) / math.sqrt(30)
        self.assertAlmostEqual(result["ci_half"], expected, places=12)
        self.assertEqual(result["n"], 30)

    def test_mean_ci_edge_cases(self) -> None:
        single = campaign.mean_ci([0.75])
        self.assertEqual(single["n"], 1)
        self.assertAlmostEqual(single["mean"], 0.75)
        self.assertEqual(single["std"], 0.0)
        self.assertEqual(single["ci_half"], 0.0)
        empty = campaign.mean_ci([])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["mean"])
        self.assertIsNone(empty["ci_half"])
        self.assertEqual(campaign.format_pm(empty, 4), "n/a")
        no_ci = campaign.mean_ci([1.0, 2.0, 3.0], include_ci=False)
        self.assertAlmostEqual(no_ci["mean"], 2.0)
        self.assertEqual(no_ci["ci_half"], 0.0)
        self.assertAlmostEqual(no_ci["std"], 1.0)

    def test_format_pm(self) -> None:
        stats = {"mean": 0.4796, "ci_half": 0.0058}
        self.assertEqual(_normalise_pm(campaign.format_pm(stats, 4)), "0.4796 ± 0.0058")
        self.assertEqual(_normalise_pm(campaign.format_pm(stats, 4, scale=100.0)), "47.9600 ± 0.5800")
        self.assertEqual(_normalise_pm(campaign.format_pm(stats, 2)), "0.48 ± 0.01")
        score = {"mean": 20453.40, "ci_half": 122.38}
        self.assertEqual(_normalise_pm(campaign.format_pm(score, 1)), "20453.4 ± 122.4")
        self.assertEqual(_normalise_pm(campaign.format_pm({"mean": 7967.5, "ci_half": 165.3}, 1)), "7967.5 ± 165.3")
        self.assertEqual(_normalise_pm(campaign.format_pm({"mean": 1.0}, 3)), "1.000 ± 0.000")
        self.assertEqual(_normalise_pm(campaign.format_pm({"mean": 1.23456, "ci_half": None}, 2)), "1.23 ± 0.00")
        self.assertEqual(campaign.format_pm({"mean": None, "ci_half": None}, 2), "n/a")


# ===========================================================================
# 2. Small synthetic campaign: loading, aggregation, promotion
# ===========================================================================
class SyntheticCampaignTests(unittest.TestCase):
    """Campaign statistics on synthetic run logs in a temporary directory."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rl2048_report_campaign_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.log_dir, cls.checkpoint_dir, cls.best_paths = _build_small_campaign(cls.tmp / "fixture")

    def test_load_run_records_filters_and_tolerates_bad_files(self) -> None:
        td_state = campaign.load_run_records(self.log_dir, "td-state")
        self.assertEqual([record.run for record in td_state], [0, 1, 2, 3])
        self.assertEqual([record.status for record in td_state], ["completed", "completed", "completed", "running"])
        self.assertEqual([record.completed for record in td_state], [True, True, True, False])
        self.assertIsNone(td_state[-1].final)
        self.assertIsNotNone(td_state[0].final)
        self.assertEqual(td_state[0].final["trained_games"], SMALL_POINTS[-1])
        self.assertEqual(
            td_state[0].extra["checkpoint_final"],
            str(self.checkpoint_dir / "cache" / "td-state_run00_final.npz"),
        )
        # The malformed q-learning_run09.json is skipped; the td-state_run08.json
        # file actually contains algorithm "q-learning" and is ignored for td-state.
        q_learning = campaign.load_run_records(self.log_dir, "q-learning")
        self.assertEqual([record.run for record in q_learning], [0, 1, 2])
        afterstate = campaign.load_run_records(self.log_dir, "td-afterstate")
        self.assertEqual([record.run for record in afterstate], [0, 1, 2])
        # Run filter, missing directory and unknown algorithm.
        self.assertEqual([record.run for record in campaign.load_run_records(self.log_dir, "td-state", runs=[0, 2])], [0, 2])
        self.assertEqual(campaign.load_run_records(self.tmp / "does-not-exist", "td-state"), [])
        self.assertEqual(campaign.load_run_records(self.log_dir, "sgd"), [])

    def test_summarize_algorithm_known_statistics(self) -> None:
        records = campaign.load_run_records(self.log_dir, "td-state")
        summary = campaign.summarize_algorithm("td-state", records)
        self.assertEqual(summary["algorithm"], "td-state")
        self.assertEqual(summary["label"], config.ALGORITHM_LABELS["td-state"])
        self.assertEqual(summary["n_runs"], 3)
        self.assertEqual(summary["runs_requested"], 4)
        self.assertEqual(summary["incomplete_runs"], [3])
        # Completed runs only: win rates 0.80 / 0.85 / 0.90, scores 47k/48k/49k, CPU 300/400/500.
        win = summary["win_rate"]
        self.assertEqual(win["n"], 3)
        self.assertAlmostEqual(win["mean"], 0.85, places=12)
        self.assertAlmostEqual(win["std"], 0.05, places=12)
        self.assertAlmostEqual(win["ci_half"], 4.3027 * 0.05 / math.sqrt(3), places=12)
        score = summary["total_score"]
        self.assertAlmostEqual(score["mean"], 48000.0, places=9)
        self.assertAlmostEqual(score["std"], 1000.0, places=9)
        self.assertAlmostEqual(score["ci_half"], 4.3027 * 1000.0 / math.sqrt(3), places=9)
        cpu = summary["cpu_time_seconds"]
        self.assertAlmostEqual(cpu["mean"], 400.0, places=9)
        self.assertAlmostEqual(cpu["std"], 100.0, places=9)
        self.assertAlmostEqual(cpu["ci_half"], 4.3027 * 100.0 / math.sqrt(3), places=9)
        self.assertEqual([row["run"] for row in summary["runs"]], [0, 1, 2])
        self.assertAlmostEqual(summary["runs"][2]["win_rate"], 0.90)

    def test_build_learning_curves_known_values(self) -> None:
        records = campaign.load_run_records(self.log_dir, "td-state")
        curves = campaign.build_learning_curves("td-state", records)
        self.assertEqual([row["trained_games"] for row in curves], list(SMALL_POINTS))
        self.assertEqual([row["n_runs"] for row in curves], [3, 3, 3])
        self.assertEqual([row["eval_games"] for row in curves], [100, 100, 1000])
        # Point 10k: wins 0.55/0.60/0.65 and scores 0.7*47k/48k/49k.
        first = curves[0]
        self.assertAlmostEqual(first["win_rate_mean"], 0.60, places=12)
        self.assertAlmostEqual(first["win_rate_ci_half"], 4.3027 * statistics.stdev([0.55, 0.60, 0.65]) / math.sqrt(3), places=12)
        self.assertAlmostEqual(first["score_mean"], 33600.0, places=9)
        self.assertAlmostEqual(first["score_ci_half"], 4.3027 * statistics.stdev([32900.0, 33600.0, 34300.0]) / math.sqrt(3), places=9)
        # Final point equals the completed runs' final metrics.
        final = curves[-1]
        self.assertEqual(final["n_runs"], 3)
        self.assertAlmostEqual(final["win_rate_mean"], 0.85, places=12)
        self.assertAlmostEqual(final["score_mean"], 48000.0, places=9)
        self.assertAlmostEqual(final["score_ci_half"], 4.3027 * 1000.0 / math.sqrt(3), places=9)
        self.assertEqual(
            set(final),
            {
                "algorithm", "trained_games", "n_runs", "eval_games",
                "win_rate_mean", "win_rate_std", "win_rate_ci_half",
                "score_mean", "score_std", "score_ci_half",
            },
        )

    def test_learning_curves_csv_roundtrip(self) -> None:
        curves: list[dict] = []
        for algorithm in config.ALGORITHMS:
            records = campaign.load_run_records(self.log_dir, algorithm)
            curves.extend(campaign.build_learning_curves(algorithm, records))
        target = self.tmp / "roundtrip" / "learning_curves.csv"
        written = campaign.write_learning_curves_csv(target, curves)
        self.assertEqual(Path(written), target)
        with target.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            rows = list(reader)
        self.assertEqual(header, list(common.CURVE_FIELDS))
        self.assertEqual(len(rows), 9)
        self.assertEqual([row["algorithm"] for row in rows], ["q-learning"] * 3 + ["td-state"] * 3 + ["td-afterstate"] * 3)
        self.assertEqual([int(row["trained_games"]) for row in rows[-3:]], [10000, 20000, 30000])
        self.assertAlmostEqual(float(rows[-1]["win_rate_mean"]), 0.90, places=12)
        points, _protocol = common.load_curves_from_csv(target)
        self.assertEqual([point.trained_games for point in points["td-afterstate"]], [10000, 20000, 30000])
        self.assertAlmostEqual(points["td-afterstate"][-1].score_mean, 50000.0, places=9)
        data = common.load_curves(summary_path=None, curves_path=target, source="csv")
        self.assertEqual(data.source, "csv")
        self.assertEqual(data.grid(), [10000, 20000, 30000])
        self.assertEqual(data.n_runs_values(), [3])
        self.assertEqual(data.alpha, config.ALPHA)
        # A CSV containing only one algorithm is rejected by the strict loader
        # (the figures always compare all three methods).
        single = self.tmp / "roundtrip" / "single.csv"
        campaign.write_learning_curves_csv(single, campaign.build_learning_curves("td-afterstate", campaign.load_run_records(self.log_dir, "td-afterstate")))
        with self.assertRaises(common.DataValidationError) as context:
            common.load_curves(summary_path=None, curves_path=single, source="csv")
        self.assertIn("no learning-curve rows for algorithm(s)", str(context.exception))

    def test_select_best_run(self) -> None:
        def record(run: int, win: float, score: float, status: str = "completed") -> campaign.RunRecord:
            final = (
                {"trained_games": 30000, "win_rate": win, "mean_score": score, "std_score": 0.0, "max_tile": 4096, "eval_games": 1000, "cpu_time_seconds": 1.0}
                if status == "completed"
                else None
            )
            return campaign.RunRecord(
                algorithm="td-afterstate",
                run=run,
                json_path=Path(f"run{run}.json"),
                status=status,
                evaluations=[],
                final=final,
                config={},
                extra={},
            )

        records = [record(0, 0.80, 100.0), record(1, 0.90, 100.0), record(2, 0.85, 200.0), record(3, 0.99, 999.0, status="running")]
        best = campaign.select_best_run(records)
        self.assertIsNotNone(best)
        self.assertEqual(best.run, 1)
        # Equal win rate: higher total score wins.
        self.assertEqual(campaign.select_best_run([record(0, 0.90, 100.0), record(1, 0.90, 200.0)]).run, 1)
        # Equal win rate and score: the lower run index wins (deterministic).
        self.assertEqual(campaign.select_best_run([record(2, 0.90, 100.0), record(0, 0.90, 100.0), record(1, 0.90, 100.0)]).run, 0)
        self.assertIsNone(campaign.select_best_run([record(0, 0.99, 1.0, status="running")]))
        self.assertIsNone(campaign.select_best_run([]))

    def test_promote_best_writes_checkpoint_with_metadata(self) -> None:
        records = campaign.load_run_records(self.log_dir, "td-afterstate")
        target_dir = self.tmp / "promoted"
        result = campaign.promote_best("td-afterstate", records, target_dir)
        self.assertEqual(result["algorithm"], "td-afterstate")
        self.assertEqual(result["selected_run"], 2)
        self.assertAlmostEqual(result["win_rate"], 0.94, places=12)
        self.assertAlmostEqual(result["mean_score"], 51000.0, places=9)
        promoted = Path(result["promoted"])
        self.assertEqual(promoted, target_dir / "td-afterstate.npz")
        self.assertTrue(promoted.exists())
        self.assertEqual(Path(result["source_checkpoint"]), self.best_paths["td-afterstate"])
        value_fn, metadata = load_checkpoint(promoted)
        self.assertEqual(value_fn.weights.shape, (config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        self.assertEqual(metadata["algorithm"], "td-afterstate")
        self.assertEqual(metadata["selected_run"], 2)
        self.assertEqual(metadata["selection"], "best-final-winning-rate")
        self.assertAlmostEqual(metadata["selected_win_rate"], 0.94, places=12)
        self.assertAlmostEqual(metadata["selected_mean_score"], 51000.0, places=9)
        self.assertEqual(metadata["source_checkpoint"], str(self.best_paths["td-afterstate"]))
        self.assertEqual(metadata["trained_games"], SMALL_POINTS[-1])
        self.assertEqual(metadata["eval_games"], SMALL_FINAL_EVAL_GAMES)
        self.assertIn("promoted_at", metadata)

    def test_promote_best_q_learning_shape(self) -> None:
        records = campaign.load_run_records(self.log_dir, "q-learning")
        target_dir = self.tmp / "promoted_q"
        result = campaign.promote_best("q-learning", records, target_dir)
        self.assertEqual(result["selected_run"], 2)
        value_fn, metadata = load_checkpoint(result["promoted"])
        self.assertEqual(value_fn.weights.shape, (4, config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        self.assertEqual(metadata["algorithm"], "q-learning")

    def test_promote_best_missing_checkpoint_and_no_completed_runs(self) -> None:
        def record(run: int, status: str = "completed", checkpoint: str | None = None) -> campaign.RunRecord:
            final = (
                {"trained_games": 30000, "win_rate": 0.5, "mean_score": 1000.0, "std_score": 0.0, "max_tile": 4096, "eval_games": 1000, "cpu_time_seconds": 1.0}
                if status == "completed"
                else None
            )
            return campaign.RunRecord(
                algorithm="td-afterstate",
                run=run,
                json_path=Path(f"run{run}.json"),
                status=status,
                evaluations=[],
                final=final,
                config={},
                extra={"checkpoint_final": checkpoint},
            )

        empty_cache = self.tmp / "empty_cache"
        with mock.patch.object(config, "CHECKPOINT_CACHE_DIR", empty_cache):
            result = campaign.promote_best("td-afterstate", [record(7, checkpoint=str(self.tmp / "missing.npz"))], self.tmp / "out_missing")
            self.assertIsNone(result["promoted"])
            self.assertIn("not found", result["reason"])
            none_result = campaign.promote_best("td-afterstate", [record(0, status="running")], self.tmp / "out_none")
            self.assertIsNone(none_result["promoted"])
            self.assertIn("no completed runs", none_result["reason"])

    def test_promote_best_falls_back_to_cache_directory(self) -> None:
        cache_dir = self.tmp / "fallback_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        source = cache_dir / "td-afterstate_run05_final.npz"
        save_checkpoint(
            np.zeros((config.NUM_TUPLES, config.TUPLE_WEIGHTS), dtype=np.float64),
            source,
            metadata={"algorithm": "td-afterstate", "run": 5, "trained_games": 30000, "win_rate": 0.9, "mean_score": 50000.0, "seed": 1},
        )
        record = campaign.RunRecord(
            algorithm="td-afterstate",
            run=5,
            json_path=Path("run05.json"),
            status="completed",
            evaluations=[],
            final={"trained_games": 30000, "win_rate": 0.9, "mean_score": 50000.0, "std_score": 0.0, "max_tile": 4096, "eval_games": 1000, "cpu_time_seconds": 1.0},
            config={},
            extra={"checkpoint_final": None},
        )
        with mock.patch.object(config, "CHECKPOINT_CACHE_DIR", cache_dir):
            result = campaign.promote_best("td-afterstate", [record], self.tmp / "fallback_out")
        self.assertIsNotNone(result["promoted"])
        self.assertEqual(result["selected_run"], 5)
        self.assertEqual(Path(result["source_checkpoint"]), source)
        metadata = read_checkpoint_metadata(result["promoted"])
        self.assertEqual(metadata["selected_run"], 5)

    def test_aggregate_campaign_end_to_end(self) -> None:
        output_checkpoints = self.tmp / "aggregated_checkpoints"
        result = campaign.aggregate_campaign(
            log_dir=self.log_dir, checkpoint_dir=output_checkpoints, promote=True
        )
        summary_path = Path(result["summary_path"])
        self.assertEqual(summary_path, self.log_dir / "summary.json")
        self.assertTrue(summary_path.exists())
        data = _read_json(summary_path)
        self.assertEqual(data["completed_runs"], {"q-learning": 3, "td-state": 3, "td-afterstate": 3})
        self.assertEqual(list(data["completed_runs"]), list(config.ALGORITHMS))
        self.assertEqual(data["table"]["header"], list(common.TABLE_HEADER))
        self.assertEqual(len(data["table"]["rows"]), 3)
        q = data["algorithms"]["q-learning"]
        self.assertEqual(q["n_runs"], 3)
        self.assertEqual(q["runs_requested"], 3)
        self.assertAlmostEqual(q["win_rate"]["mean"], 0.50, places=12)
        self.assertAlmostEqual(q["win_rate"]["ci_half"], 4.3027 * 0.10 / math.sqrt(3), places=12)
        self.assertAlmostEqual(q["total_score"]["mean"], 20000.0, places=9)
        self.assertAlmostEqual(q["cpu_time_seconds"]["mean"], 80.0, places=9)
        self.assertEqual(data["table"]["rows"][0][0], "Q-Learning")
        self.assertEqual(_normalise_pm(data["table"]["rows"][0][1]), "0.5000 ± 0.2484")
        td_state = data["algorithms"]["td-state"]
        self.assertEqual(td_state["n_runs"], 3)
        self.assertEqual(td_state["incomplete_runs"], [3])
        self.assertEqual([row["run"] for row in td_state["runs"]], [0, 1, 2])
        # Promotions: best run (run 2) per algorithm.
        self.assertEqual(len(data["promotions"]), 3)
        for promotion in data["promotions"]:
            self.assertIsNotNone(promotion["promoted"], msg=str(promotion))
            self.assertTrue(Path(promotion["promoted"]).exists())
            self.assertEqual(promotion["selected_run"], 2)
        # learning_curves.csv: full schema, 9 rows, 3 algorithms x 3 points.
        csv_path = Path(result["learning_curves_csv"])
        self.assertEqual(csv_path, self.log_dir / "learning_curves.csv")
        self.assertTrue(csv_path.exists())
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            rows = list(reader)
        self.assertEqual(header, list(common.CURVE_FIELDS))
        self.assertEqual(len(rows), 9)
        self.assertEqual(
            [row["algorithm"] for row in rows],
            ["q-learning"] * 3 + ["td-state"] * 3 + ["td-afterstate"] * 3,
        )
        self.assertEqual([int(row["trained_games"]) for row in rows[:3]], list(SMALL_POINTS))
        self.assertEqual([int(row["n_runs"]) for row in rows], [3] * 9)
        # The CSV and summary.json carry the same numbers (cross-checked by the loaders).
        curves = common.load_curves(summary_path=summary_path, curves_path=csv_path, source="summary")
        self.assertEqual(curves.source, "summary")
        self.assertEqual(len(curves.points["td-afterstate"]), 3)
        self.assertEqual(curves.n_runs_values(), [3])
        self.assertEqual(curves.grid(), list(SMALL_POINTS))
        # table_results accepts the generated summary (table vs curve consistency).
        loaded = table_results.load_summary(summary_path)
        self.assertEqual(loaded.completed_runs, {"q-learning": 3, "td-state": 3, "td-afterstate": 3})
        self.assertEqual(loaded.table_rows, data["table"]["rows"])

    def test_aggregate_campaign_run_subset_and_ci(self) -> None:
        subset_logs = self.tmp / "subset_logs"
        _copy_run_jsons(self.log_dir, subset_logs)
        output_checkpoints = self.tmp / "subset_checkpoints"
        result = campaign.aggregate_campaign(
            log_dir=subset_logs, checkpoint_dir=output_checkpoints, runs=[0, 2], promote=True
        )
        data = _read_json(Path(result["summary_path"]))
        self.assertEqual(data["completed_runs"], {"q-learning": 2, "td-state": 2, "td-afterstate": 2})
        td_state = data["algorithms"]["td-state"]
        self.assertEqual(td_state["n_runs"], 2)
        self.assertEqual(td_state["incomplete_runs"], [])
        # Two runs a, b: s = |a-b|/sqrt(2), CI = t_{0.975,1} * s / sqrt(2) = t * |a-b| / 2.
        self.assertAlmostEqual(td_state["win_rate"]["mean"], 0.85, places=12)
        self.assertAlmostEqual(td_state["win_rate"]["ci_half"], 12.7062 * 0.1 / 2.0, places=12)
        self.assertAlmostEqual(td_state["total_score"]["mean"], 48000.0, places=9)
        self.assertAlmostEqual(td_state["total_score"]["ci_half"], 12.7062 * 2000.0 / 2.0, places=6)
        self.assertAlmostEqual(td_state["cpu_time_seconds"]["mean"], 400.0, places=9)
        self.assertAlmostEqual(td_state["cpu_time_seconds"]["ci_half"], 12.7062 * 200.0 / 2.0, places=6)
        curves = common.load_curves(
            summary_path=result["summary_path"],
            curves_path=result["learning_curves_csv"],
            source="summary",
            expect_runs=2,
            expect_games=30000,
        )
        self.assertEqual(curves.n_runs_values(), [2])
        first = curves.points["td-state"][0]
        # run 0: 0.55, run 2: 0.65 at 10k games -> mean 0.60, CI = 12.7062 * 0.1 / 2.
        self.assertAlmostEqual(first.win_rate_mean, 0.60, places=12)
        self.assertAlmostEqual(first.win_rate_ci_half, 12.7062 * 0.1 / 2.0, places=12)
        final = curves.points["td-state"][-1]
        self.assertAlmostEqual(final.score_mean, 48000.0, places=9)
        self.assertAlmostEqual(final.score_ci_half, 12.7062 * 2000.0 / 2.0, places=6)
        self.assertEqual([promotion["selected_run"] for promotion in data["promotions"]], [2, 2, 2])
        # Also accepted by table_results (consistency checks only, no protocol check).
        table_results.load_summary(result["summary_path"])


# ===========================================================================
# 3. Full synthetic summary: validation, table rendering, check-tex
# ===========================================================================
class FullSummaryTests(unittest.TestCase):
    """schema validation and table rendering on a synthetic 30-run summary."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rl2048_report_summary_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.summary_path, cls.csv_path, cls.summary = _write_full_summary(cls.tmp / "campaign")

    def _write_bad(self, name: str, mutate) -> Path:
        data = copy.deepcopy(self.summary)
        mutate(data)
        return _write_json(self.tmp / "bad" / name / "summary.json", data)

    def test_load_summary_valid_full_protocol(self) -> None:
        data = table_results.load_summary(self.summary_path, expect_protocol=True)
        self.assertEqual(data.path, self.summary_path)
        self.assertEqual(data.completed_runs, {"q-learning": 30, "td-state": 30, "td-afterstate": 30})
        self.assertEqual(data.n_runs(), 30)
        self.assertAlmostEqual(data.alpha(), config.ALPHA, places=12)
        self.assertEqual(data.table_header, list(common.TABLE_HEADER))
        self.assertEqual(len(data.table_rows), 3)
        self.assertEqual(data.table_rows, table_results.expected_table_rows(data))
        self.assertEqual(len(data.learning_curves), 3 * 20)
        for algorithm in config.ALGORITHMS:
            stats = data.algorithms[algorithm]
            self.assertEqual(stats["n_runs"], 30)
            self.assertEqual(stats["win_rate"]["n"], 30)
            self.assertEqual(stats["label"], config.ALGORITHM_LABELS[algorithm])
        # Synthetic means are close to the real paper targets.
        self.assertAlmostEqual(data.algorithms["q-learning"]["win_rate"]["mean"], 0.48, delta=0.03)
        self.assertAlmostEqual(data.algorithms["td-state"]["win_rate"]["mean"], 0.87, delta=0.03)
        self.assertAlmostEqual(data.algorithms["td-afterstate"]["win_rate"]["mean"], 0.91, delta=0.03)
        self.assertGreater(data.algorithms["td-afterstate"]["total_score"]["mean"], data.algorithms["td-state"]["total_score"]["mean"])

    def test_comparison_rows_and_paper_values(self) -> None:
        data = table_results.load_summary(self.summary_path)
        rows = table_results.comparison_rows(data)
        self.assertEqual([row["label"] for row in rows], ["Q-Learning", "TD-State", "TD-Afterstate"])
        for row, algorithm in zip(rows, config.ALGORITHMS):
            stats = data.algorithms[algorithm]
            self.assertEqual(row["win_ours"], campaign.format_pm(stats["win_rate"], 4))
            self.assertEqual(row["score_paper"], campaign.format_pm(common.paper_stat(algorithm, "total_score"), 1))
            win_delta = stats["win_rate"]["mean"] - common.paper_stat(algorithm, "win_rate")["mean"]
            self.assertEqual(row["win_delta"], f"{win_delta:+.4f}")
            score_delta = stats["total_score"]["mean"] - common.paper_stat(algorithm, "total_score")["mean"]
            self.assertEqual(row["score_delta"], f"{score_delta:+.1f}")
            expected_ratio = stats["cpu_time_seconds"]["mean"] / table_results.PAPER_TABLE_II_CPU[algorithm][0]
            self.assertEqual(row["cpu_ratio"], f"{expected_ratio:.2f}")
            expected_win_combined = math.hypot(
                stats["win_rate"]["ci_half"], common.paper_stat(algorithm, "win_rate")["ci_half"]
            )
            expected_score_combined = math.hypot(
                stats["total_score"]["ci_half"], common.paper_stat(algorithm, "total_score")["ci_half"]
            )
            self.assertEqual(row["win_combined"], f"{expected_win_combined:.4f}")
            self.assertEqual(row["score_combined"], f"{expected_score_combined:.1f}")
        self.assertEqual(_normalise_pm(rows[0]["win_paper"]), "0.4796 ± 0.0058")
        self.assertEqual(_normalise_pm(rows[1]["win_paper"]), "0.8672 ± 0.0122")
        self.assertEqual(_normalise_pm(rows[2]["score_paper"]), "51320.9 ± 358.4")

    def test_latex_helpers(self) -> None:
        self.assertEqual(table_results.latex_number(20453.4, 1), r"20\,453.4")
        self.assertEqual(table_results.latex_number(860625, 0), r"860\,625")
        self.assertEqual(table_results.latex_number(1125.0, 1), r"1\,125.0")
        self.assertEqual(table_results.latex_number(122.4, 1), "122.4")
        self.assertEqual(table_results.latex_number(0.4796, 4), "0.4796")
        self.assertEqual(table_results.latex_number(-1234.5, 1), r"-1\,234.5")
        self.assertEqual(table_results.format_pm_latex({"mean": 20453.4, "ci_half": 122.4}, 1), r"$20\,453.4 \pm 122.4$")
        self.assertEqual(table_results.format_pm_latex({"mean": 0.4796, "ci_half": 0.0058}, 4), r"$0.4796 \pm 0.0058$")
        self.assertEqual(table_results.format_pm_latex({"mean": 60.7, "ci_half": 1.8}, 1), r"$60.7 \pm 1.8$")
        self.assertEqual(table_results.format_pm_latex({"mean": None}, 1), "n/a")
        self.assertEqual(table_results.normalize_tex(r"$20\,453.4 \pm 122.4$"), "20453.4±122.4")
        self.assertEqual(table_results.normalize_tex(r"$3\,136.8\pm61.7$"), "3136.8±61.7")
        self.assertEqual(table_results.normalize_tex(r"$24\,334.7 \pm 405.7$"), "24334.7±405.7")
        self.assertEqual(table_results.normalize_tex("0.4783 +/- 0.0119"), "0.4783±0.0119")
        self.assertEqual(table_results.normalize_tex("Winning rate & Total score"), "Winningrate&Totalscore")
        self.assertEqual(table_results.paper_cpu_stat("td-state"), {"mean": 24334.7, "ci_half": 405.7})
        q_best = table_results.paper_q_best_stats()
        self.assertAlmostEqual(q_best["win_rate"]["mean"], 0.4980)
        self.assertAlmostEqual(q_best["total_score"]["mean"], 20504.6)

    def test_render_text_markdown_latex(self) -> None:
        data = table_results.load_summary(self.summary_path)
        text = table_results.render_text(data)
        self.assertIn("Table II reproduction", text)
        for name in common.TABLE_HEADER:
            self.assertIn(name, text)
        for algorithm in config.ALGORITHMS:
            label = config.ALGORITHM_LABELS[algorithm]
            stats = data.algorithms[algorithm]
            self.assertIn(label, text)
            self.assertIn(campaign.format_pm(stats["win_rate"], 4), text)
            self.assertIn(campaign.format_pm(stats["total_score"], 1), text)
            self.assertIn(campaign.format_pm(stats["cpu_time_seconds"], 1), text)
        self.assertIn("Comparison with the paper", text)
        self.assertIn("Deviation vs the combined 95% CI half-width", text)
        self.assertIn("comb win", text)
        self.assertIn("Q-Learning row uses its best learning rate", text)
        self.assertIn(campaign.format_pm(table_results.paper_q_best_stats()["win_rate"], 4), text)
        no_comp = table_results.render_text(data, include_comparison=False)
        self.assertNotIn("Comparison with the paper", no_comp)
        self.assertIn("Table II reproduction", no_comp)

        markdown = table_results.render_markdown(data)
        self.assertIn("| Algorithm | Winning rate | Total score | CPU time [s] |", markdown)
        self.assertIn("| Q-Learning |", markdown)
        self.assertIn("| TD-Afterstate |", markdown)
        self.assertIn("Comparison with the paper", markdown)
        self.assertIn("combined 95% CI half-width", markdown)

        body = table_results.render_latex(data, include_comparison=True, latex_float=False)
        self.assertTrue(body.startswith(r"\toprule"))
        self.assertIn(r"\cmidrule(lr){2-3}", body)
        self.assertIn(r"\multicolumn{2}{c}{Winning rate}", body)
        self.assertIn("Algorithm & Winning rate & Total score & CPU time [s]", body)
        stats = data.algorithms["td-afterstate"]
        self.assertIn(table_results.format_pm_latex(stats["win_rate"], 4), body)
        self.assertIn(table_results.format_pm_latex(stats["total_score"], 1), body)
        self.assertIn(table_results.format_pm_latex(stats["cpu_time_seconds"], 1), body)
        self.assertIn(table_results.format_pm_latex(common.paper_stat("td-afterstate", "win_rate"), 4), body)

        floats = table_results.render_latex(data, include_comparison=True, latex_float=True, caption="CAP", label="LBL", comparison_caption="CMP", comparison_label="CLBL")
        self.assertEqual(floats.count(r"\begin{table}"), 2)
        self.assertEqual(floats.count(r"\end{table}"), 2)
        self.assertIn(r"\caption{CAP}", floats)
        self.assertIn(r"\label{LBL}", floats)
        self.assertIn(r"\caption{CMP}", floats)
        self.assertIn(r"\label{CLBL}", floats)
        self.assertIn(r"\begin{tabular}{@{}lccc@{}}", floats)
        self.assertIn(r"\begin{tabular}{@{}lcccc@{}}", floats)

    def test_table_cli_in_process_and_subprocess(self) -> None:
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(self.summary_path), "--format", "text"])
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("Table II reproduction", stdout)
        self.assertIn("TD-Afterstate", stdout)
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(self.summary_path), "--format", "markdown"])
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("| Algorithm | Winning rate | Total score | CPU time [s] |", stdout)
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(self.summary_path), "--format", "latex", "--latex-float", "--comparison"])
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn(r"\begin{table}", stdout)
        self.assertIn(r"\label{tab:table-ii}", stdout)
        self.assertIn(r"\label{tab:paper-comparison}", stdout)
        out_path = self.tmp / "out" / "table.tex"
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(self.summary_path), "--format", "latex", "--out", str(out_path)])
        self.assertEqual(code, 0, msg=stderr)
        self.assertTrue(out_path.exists())
        self.assertIn(r"\toprule", out_path.read_text(encoding="utf-8"))
        self.assertIn("wrote", stdout)
        # Real CLI entry point.
        completed = subprocess.run(
            [sys.executable, str(TABLE_SCRIPT), "--summary", str(self.summary_path), "--format", "markdown"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        self.assertIn("| Q-Learning |", completed.stdout)

    def test_table_cli_handles_bad_summary(self) -> None:
        bad = self._write_bad("na", lambda data: data["algorithms"]["q-learning"]["win_rate"].__setitem__("mean", float("nan")))
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(bad)])
        self.assertEqual(code, 1)
        self.assertIn("error:", stderr)
        self.assertIn("finite", stderr)
        missing = self.tmp / "bad" / "missing.json"
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(missing)])
        self.assertEqual(code, 1)
        self.assertIn("error:", stderr)
        self.assertIn("not found", stderr)

    def test_load_summary_validation_errors(self) -> None:
        cases = [
            ("missing-algorithm", lambda data: data["algorithms"].pop("td-state"), "missing algorithm"),
            ("table-row", lambda data: data["table"]["rows"][0].__setitem__(1, "9.9999 +/- 0.0000"), "does not match the per-algorithm statistics"),
            ("completed-runs", lambda data: data["completed_runs"].__setitem__("q-learning", 29), "does not match"),
            ("final-curve", lambda data: data["learning_curves"][-1].__setitem__("score_mean", data["learning_curves"][-1]["score_mean"] + 100.0), "final learning-curve point"),
            ("missing-table", lambda data: data.pop("table"), "missing top-level key"),
            ("bad-header", lambda data: data["table"].__setitem__("header", ["Algorithm", "Best winning rate", "Total score", "CPU time [s]"]), "unexpected table header"),
            ("nan", lambda data: data["algorithms"]["td-state"]["total_score"].__setitem__("mean", float("nan")), "finite"),
            ("negative-ci", lambda data: data["algorithms"]["td-state"]["win_rate"].__setitem__("ci_half", -0.1), "ci_half must be >= 0"),
            ("win-rate-range", lambda data: data["algorithms"]["q-learning"]["win_rate"].__setitem__("mean", 1.5), "must be in [0, 1]"),
        ]
        for name, mutate, expected in cases:
            with self.subTest(case=name):
                path = self._write_bad(name, mutate)
                with self.assertRaises(common.DataValidationError) as context:
                    table_results.load_summary(path)
                self.assertIn(expected, str(context.exception))

    def test_load_summary_expect_protocol_failures(self) -> None:
        bad_games = self._write_bad("protocol-games", lambda data: data["protocol"].__setitem__("games", 400000))
        with self.assertRaises(common.DataValidationError) as context:
            table_results.load_summary(bad_games, expect_protocol=True)
        self.assertIn("protocol.games", str(context.exception))
        bad_runs = self._write_bad("protocol-runs", lambda data: data["protocol"].__setitem__("runs", 10))
        with self.assertRaises(common.DataValidationError) as context:
            table_results.load_summary(bad_runs, expect_protocol=True)
        self.assertIn("protocol.runs", str(context.exception))
        bad_alpha = self._write_bad("protocol-alpha", lambda data: data["protocol"].__setitem__("alpha", 0.005))
        with self.assertRaises(common.DataValidationError) as context:
            table_results.load_summary(bad_alpha, expect_protocol=True)
        self.assertIn("alpha", str(context.exception))

    def test_check_tex_passes_on_consistent_report_snippet(self) -> None:
        data = table_results.load_summary(self.summary_path)
        lines = [
            r"\documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}",
            r"\begin{document}",
            r"\includegraphics[width=0.9\textwidth]{figures/learning_curves_winning_rate.pdf}",
            r"\includegraphics[width=0.9\textwidth]{figures/learning_curves_total_score.pdf}",
            table_results.render_latex(data, include_comparison=True, latex_float=False),
        ]
        for algorithm in config.ALGORITHMS:
            lines.append(table_results.format_pm_latex(table_results.paper_cpu_stat(algorithm), 1))
        q_best = table_results.paper_q_best_stats()
        lines.append(table_results.format_pm_latex(q_best["win_rate"], 4) + " " + table_results.format_pm_latex(q_best["total_score"], 1))
        for row in table_results.comparison_rows(data):
            lines.append("$" + row["win_delta"] + "$ $" + row["score_delta"] + "$")
            lines.append("$" + row["win_combined"] + "$ $" + row["score_combined"] + "$")
        lines.append(r"$\alpha = 0.0025$，$500\,000$ 局训练，$1\,000$ 局评估，30 次独立运行，$860\,625$ 个权重，$t_{0.975,29} = 2.0452$。")
        lines.append(r"\end{document}")
        good_tex = self.tmp / "good.tex"
        good_tex.write_text("\n".join(lines), encoding="utf-8")
        checks = table_results.check_tex(data, good_tex)
        self.assertGreater(len(checks), 30)
        failed = [label for label, ok in checks if not ok]
        self.assertEqual(failed, [])
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(self.summary_path), "--check-tex", str(good_tex)])
        self.assertEqual(code, 0, msg=stderr)
        self.assertIn("all", stdout)
        self.assertIn("checks passed", stdout)

        # Remove the Q-Learning winning-rate value everywhere -> check must fail.
        q_win = table_results.format_pm_latex(data.algorithms["q-learning"]["win_rate"], 4)
        bad_text = "\n".join(lines).replace(q_win, r"$9.9999 \pm 0.0000$")
        bad_tex = self.tmp / "bad.tex"
        bad_tex.write_text(bad_text, encoding="utf-8")
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(self.summary_path), "--check-tex", str(bad_tex)])
        self.assertEqual(code, 1)
        self.assertIn("MISSING", stdout)
        self.assertIn("Q-Learning winning rate", stdout)
        # Missing file -> clear error.
        code, stdout, stderr = _run_in_process(table_results.main, ["--summary", str(self.summary_path), "--check-tex", str(self.tmp / "nope.tex")])
        self.assertEqual(code, 1)
        self.assertIn("cannot read", stderr)


# ===========================================================================
# 4. Plotting script: structure, validation, CLI, outputs
# ===========================================================================
class PlotScriptTests(unittest.TestCase):
    """Figures and data validation for tests/report/plot_results.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rl2048_report_plot_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.summary_path, cls.csv_path, cls.summary = _write_full_summary(cls.tmp / "campaign")
        cls.data = common.load_curves(
            summary_path=cls.summary_path,
            curves_path=cls.csv_path,
            source="summary",
            expect_protocol=True,
        )

    def _write_bad_summary(self, name: str, mutate) -> Path:
        data = copy.deepcopy(self.summary)
        mutate(data)
        return _write_json(self.tmp / "bad" / name / "summary.json", data)

    def _write_bad_csv(self, name: str, mutate_rows, mutate_header=None) -> Path:
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            rows = [dict(row) for row in reader]
        if mutate_header is not None:
            header = mutate_header(header)
        mutate_rows(rows)
        target = self.tmp / "bad" / name / "learning_curves.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n", extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in header})
        return target

    def _plot_args(self, *, name: str) -> list[str]:
        out_dir = self.tmp / "out" / name
        return ["--out-dir", str(out_dir), "--no-copy", "--quiet"]

    def test_data_loaded_from_summary_and_cross_checked(self) -> None:
        self.assertEqual(self.data.source, "summary")
        self.assertIn("cross-checked", self.data.source_detail)
        self.assertEqual(self.data.algorithms, ["q-learning", "td-state", "td-afterstate"])
        self.assertEqual(len(self.data.grid()), 20)
        self.assertEqual(self.data.grid()[0], 25_000)
        self.assertEqual(self.data.grid()[-1], 500_000)
        self.assertEqual(self.data.n_runs_values(), [30])
        self.assertEqual(self.data.eval_games_values(), [200, 1000])
        self.assertEqual(self.data.n_runs_label(), "30 runs")
        self.assertAlmostEqual(self.data.alpha, config.ALPHA)

    def test_csv_only_loading_with_expect_protocol(self) -> None:
        data = common.load_curves(
            summary_path=self.tmp / "does-not-exist.json",
            curves_path=self.csv_path,
            source="auto",
            expect_protocol=True,
        )
        self.assertEqual(data.source, "csv")
        self.assertIn("learning_curves.csv", data.source_detail)
        self.assertEqual(data.grid(), self.data.grid())
        self.assertEqual(data.n_runs_values(), [30])
        explicit = common.load_curves(summary_path=None, curves_path=self.csv_path, source="csv", expect_protocol=True)
        self.assertEqual(explicit.source, "csv")
        self.assertEqual([point.win_rate_mean for point in explicit.points["td-state"]], [point.win_rate_mean for point in self.data.points["td-state"]])

    def test_x_axis_and_y_axis_helpers(self) -> None:
        x_max, xticks = plot_results.x_axis(self.data)
        self.assertEqual(x_max, 500.0)
        self.assertEqual(xticks, [0.0, 125.0, 250.0, 375.0, 500.0])
        ylim, yticks, formatter = plot_results.y_axis(self.data, "winning_rate", paper_ref=True)
        self.assertEqual(ylim, (0.0, 1.0))
        self.assertEqual(yticks, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ylim, yticks, formatter = plot_results.y_axis(self.data, "total_score", paper_ref=True)
        self.assertEqual(ylim, (0.0, 60000.0))
        self.assertEqual(yticks, [0.0, 10000.0, 20000.0, 30000.0, 40000.0, 50000.0, 60000.0])
        self.assertEqual(formatter(60000.0, 0), "60,000")
        self.assertEqual(formatter(10000.0, 0), "10,000")
        # Higher scores extend the axis to the next 10k step.
        high = copy.copy(self.data)
        high_points = {
            algorithm: [
                common.CurvePoint(
                    algorithm=algorithm, trained_games=500_000, eval_games=1000, n_runs=30,
                    win_rate_mean=0.9, win_rate_std=0.01, win_rate_ci_half=0.01,
                    score_mean=66000.0, score_std=1000.0, score_ci_half=1000.0,
                )
            ]
            for algorithm in config.ALGORITHMS
        }
        high.points = high_points
        ylim, yticks, _formatter = plot_results.y_axis(high, "total_score", paper_ref=True)
        self.assertEqual(ylim, (0.0, 70000.0))
        self.assertEqual(yticks[-1], 70000.0)
        self.assertEqual(yticks[0], 0.0)
        with self.assertRaises(KeyError):
            plot_results.y_axis(self.data, "unknown")
        with self.assertRaises(KeyError):
            plot_results.build_figure(self.data, "unknown")

    def test_build_figure_winning_rate(self) -> None:
        import matplotlib.pyplot as plt

        fig = plot_results.build_figure(self.data, "winning_rate", paper_ref=True)
        try:
            self.assertEqual(len(fig.axes), 1)
            ax = fig.axes[0]
            self.assertEqual(ax.get_xlim(), (0.0, 500.0))
            self.assertEqual(list(ax.get_xticks()), [0.0, 125.0, 250.0, 375.0, 500.0])
            self.assertEqual(ax.get_ylim(), (0.0, 1.0))
            self.assertEqual(list(ax.get_yticks()), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            self.assertEqual(ax.get_xlabel(), "Training games (×1000)")
            self.assertEqual(ax.get_ylabel(), "Winning rate")
            labels = {config.ALGORITHM_LABELS[algorithm] for algorithm in config.ALGORITHMS}
            data_lines = [line for line in ax.get_lines() if line.get_label() in labels]
            self.assertEqual({line.get_label() for line in data_lines}, labels)
            for line in data_lines:
                algorithm = next(key for key, label in config.ALGORITHM_LABELS.items() if label == line.get_label())
                xdata, ydata = line.get_xdata(), line.get_ydata()
                self.assertEqual(len(xdata), 20)
                self.assertEqual(len(ydata), 20)
                self.assertTrue(np.isfinite(ydata).all())
                self.assertAlmostEqual(float(xdata[0]), 25.0)
                self.assertAlmostEqual(float(xdata[-1]), 500.0)
                expected = [point.win_rate_mean for point in self.data.points[algorithm]]
                np.testing.assert_allclose(ydata, expected, rtol=0.0, atol=1e-12)
                self.assertTrue(((ydata >= 0.0) & (ydata <= 1.0)).all())
            # Three shaded 95% CI bands, finite and clipped to [0, 1].
            self.assertEqual(len(ax.collections), 3)
            for collection in ax.collections:
                vertices = collection.get_paths()[0].vertices
                self.assertTrue(np.isfinite(vertices).all())
                self.assertGreaterEqual(float(vertices[:, 1].min()), -1e-9)
                self.assertLessEqual(float(vertices[:, 1].max()), 1.0 + 1e-9)
            # Three subtle paper-reference lines at the Table I means.
            reference_lines = [line for line in ax.get_lines() if line not in data_lines]
            self.assertEqual(len(reference_lines), 3)
            reference_y = sorted(float(line.get_ydata()[0]) for line in reference_lines)
            expected_y = sorted(
                common.paper_stat(algorithm, "win_rate")["mean"] for algorithm in config.ALGORITHMS
            )
            np.testing.assert_allclose(reference_y, expected_y, rtol=0.0, atol=1e-12)
            legend = ax.get_legend()
            self.assertIsNotNone(legend)
            legend_texts = [text.get_text() for text in legend.get_texts()]
            for label in labels:
                self.assertIn(label, legend_texts)
            self.assertIn("Paper mean (final)", legend_texts)
            self.assertIn("α = 0.0025", legend.get_title().get_text())
            self.assertIn("30 runs", legend.get_title().get_text())
            self.assertIn("shaded: 95% CI", legend.get_title().get_text())
        finally:
            plt.close(fig)

    def test_build_figure_total_score(self) -> None:
        import matplotlib.pyplot as plt

        fig = plot_results.build_figure(self.data, "total_score", paper_ref=True)
        try:
            ax = fig.axes[0]
            self.assertEqual(ax.get_ylim(), (0.0, 60000.0))
            self.assertEqual(ax.get_ylabel(), "Total score")
            self.assertEqual(ax.get_xlabel(), "Training games (×1000)")
            labels = {config.ALGORITHM_LABELS[algorithm] for algorithm in config.ALGORITHMS}
            data_lines = [line for line in ax.get_lines() if line.get_label() in labels]
            self.assertEqual(len(data_lines), 3)
            for line in data_lines:
                algorithm = next(key for key, label in config.ALGORITHM_LABELS.items() if label == line.get_label())
                expected = [point.score_mean for point in self.data.points[algorithm]]
                np.testing.assert_allclose(line.get_ydata(), expected, rtol=0.0, atol=1e-9)
                self.assertTrue(np.isfinite(line.get_ydata()).all())
            self.assertEqual(len(ax.collections), 3)
            for collection in ax.collections:
                vertices = collection.get_paths()[0].vertices
                self.assertTrue(np.isfinite(vertices).all())
                self.assertGreaterEqual(float(vertices[:, 1].min()), -1e-9)
                self.assertLessEqual(float(vertices[:, 1].max()), 60000.0 + 1e-9)
            reference_lines = [line for line in ax.get_lines() if line not in data_lines]
            self.assertEqual(len(reference_lines), 3)
            expected_y = sorted(
                common.paper_stat(algorithm, "total_score")["mean"] for algorithm in config.ALGORITHMS
            )
            np.testing.assert_allclose(sorted(float(line.get_ydata()[0]) for line in reference_lines), expected_y, rtol=0.0, atol=1e-9)
        finally:
            plt.close(fig)

    def test_build_figure_without_paper_reference(self) -> None:
        import matplotlib.pyplot as plt

        fig = plot_results.build_figure(self.data, "winning_rate", paper_ref=False)
        try:
            ax = fig.axes[0]
            labels = {config.ALGORITHM_LABELS[algorithm] for algorithm in config.ALGORITHMS}
            self.assertEqual(len(ax.get_lines()), 3)
            self.assertEqual({line.get_label() for line in ax.get_lines()}, labels)
            self.assertEqual(len(ax.collections), 3)
            legend = ax.get_legend()
            self.assertIsNotNone(legend)
            self.assertNotIn("Paper mean (final)", [text.get_text() for text in legend.get_texts()])
        finally:
            plt.close(fig)

    def test_plot_script_cli_subprocess_produces_pdf_and_png(self) -> None:
        out_dir = self.tmp / "cli_out"
        copy_dir = self.tmp / "cli_copy"
        completed = subprocess.run(
            [
                sys.executable,
                str(PLOT_SCRIPT),
                "--summary", str(self.summary_path),
                "--curves", str(self.csv_path),
                "--out-dir", str(out_dir),
                "--copy-to", str(copy_dir),
                "--expect-protocol",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            encoding="utf-8",
            errors="replace",
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + completed.stderr)
        self.assertIn("summary.json (cross-checked against learning_curves.csv)", completed.stdout)
        self.assertIn("30 runs", completed.stdout)
        expected = [
            out_dir / "learning_curves_winning_rate.pdf",
            out_dir / "learning_curves_winning_rate.png",
            out_dir / "learning_curves_total_score.pdf",
            out_dir / "learning_curves_total_score.png",
        ]
        for path in expected:
            self.assertTrue(path.exists(), msg=str(path))
            self.assertGreater(path.stat().st_size, 10_000, msg=str(path))
        for name in ("learning_curves_winning_rate.pdf", "learning_curves_total_score.pdf"):
            source = out_dir / name
            copied = copy_dir / name
            self.assertTrue(copied.exists(), msg=str(copied))
            self.assertEqual(copied.read_bytes(), source.read_bytes())
            content = source.read_bytes()
            self.assertTrue(content.startswith(b"%PDF-"))
            self.assertGreater(len(content), 20_000)
        for name in ("learning_curves_winning_rate.png", "learning_curves_total_score.png"):
            content = (out_dir / name).read_bytes()
            self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(content), 20_000)
        # Rendered images are not blank (Pillow is available in the rl env).
        try:
            from PIL import Image
        except ImportError:  # pragma: no cover - optional dependency
            Image = None
        if Image is not None:
            for name in ("learning_curves_winning_rate.png", "learning_curves_total_score.png"):
                with Image.open(out_dir / name) as image:
                    self.assertGreaterEqual(image.size[0], 1500)
                    self.assertGreaterEqual(image.size[1], 800)
                    gray = image.convert("L")
                    low, high = gray.getextrema()
                    self.assertLess(low, 100)
                    self.assertGreater(high, 200)
                    histogram = gray.histogram()
                    non_white = 1.0 - histogram[255] / float(sum(histogram))
                    self.assertGreater(non_white, 0.02)
                    self.assertLess(non_white, 0.80)
        # Vector PDF text remains extractable (TrueType-embedded DejaVu Sans).
        try:
            import pypdfium2 as pdfium
        except ImportError:  # pragma: no cover - optional dependency
            pdfium = None
        if pdfium is not None:
            for name, needle in (
                ("learning_curves_winning_rate.pdf", "Winning rate"),
                ("learning_curves_total_score.pdf", "Total score"),
            ):
                document = pdfium.PdfDocument(str(out_dir / name))
                self.assertEqual(len(document), 1)
                text = document[0].get_textpage().get_text_range()
                self.assertIn(needle, text)
                self.assertIn("Training games", text)
                self.assertIn("Q-Learning", text)
                self.assertIn("TD-Afterstate", text)
                document.close()

    def test_plot_script_in_process_csv_only_and_no_paper_ref(self) -> None:
        out_dir = self.tmp / "inproc_csv"
        copy_dir = self.tmp / "inproc_csv_copy"
        code, stdout, stderr = _run_in_process(
            plot_results.main,
            [
                "--summary", str(self.tmp / "missing.json"),
                "--curves", str(self.csv_path),
                "--source", "csv",
                "--out-dir", str(out_dir),
                "--copy-to", str(copy_dir),
                "--expect-protocol",
                "--no-paper-ref",
                "--quiet",
            ],
        )
        self.assertEqual(code, 0, msg=stderr)
        self.assertEqual(stdout, "")
        for name in ("learning_curves_winning_rate.pdf", "learning_curves_total_score.pdf"):
            self.assertTrue((out_dir / name).exists())
            self.assertTrue((copy_dir / name).exists())
        self.assertEqual(sorted(path.name for path in copy_dir.iterdir()), ["learning_curves_total_score.pdf", "learning_curves_winning_rate.pdf"])
        self.assertEqual(len(list(out_dir.glob("*.png"))), 2)

    def test_plot_script_rejects_invalid_data(self) -> None:
        def expect_failure(argv: list[str], needle: str, case: str) -> None:
            code, stdout, stderr = _run_in_process(plot_results.main, argv + ["--no-copy", "--quiet", "--out-dir", str(self.tmp / "bad_out" / case)])
            self.assertEqual(code, 1, msg=f"{case}: expected failure, stdout={stdout!r} stderr={stderr!r}")
            self.assertIn("error:", stderr, msg=case)
            self.assertIn(needle, stderr, msg=case)

        # 1) Missing CSV column.
        bad_csv = self._write_bad_csv("missing_column", lambda rows: None, mutate_header=lambda header: [name for name in header if name != "score_ci_half"])
        expect_failure(["--source", "csv", "--curves", str(bad_csv)], "missing column", "missing_column")
        # 2) NaN in summary.json.
        bad_nan = self._write_bad_summary("nan", lambda data: data["learning_curves"][0].__setitem__("win_rate_mean", float("nan")))
        expect_failure(["--summary", str(bad_nan), "--curves", str(self.csv_path), "--no-cross-check"], "must be finite", "nan")
        # 3) Too few runs when the full protocol is expected.
        bad_runs = self._write_bad_summary("runs", lambda data: [row.__setitem__("n_runs", 29) for row in data["learning_curves"]])
        expect_failure(["--summary", str(bad_runs), "--curves", str(self.csv_path), "--no-cross-check", "--expect-runs", "30"], "expected n_runs=30", "runs")
        # 4) Wrong final training-game count.
        expect_failure(["--summary", str(self.summary_path), "--curves", str(self.csv_path), "--expect-games", "400000"], "expected 400000", "games")
        # 5) summary.json and learning_curves.csv disagree (cross-check).
        bad_csv = self._write_bad_csv("mismatch", lambda rows: rows[0].__setitem__("win_rate_mean", str(float(rows[0]["win_rate_mean"]) + 0.05)))
        expect_failure(["--summary", str(self.summary_path), "--curves", str(bad_csv)], "disagree", "mismatch")
        # 6) Missing algorithm.
        bad_csv = self._write_bad_csv("missing_algo", lambda rows: rows.__delitem__(slice(20, 40)))
        expect_failure(["--source", "csv", "--curves", str(bad_csv)], "no learning-curve rows for algorithm(s) ['td-state']", "missing_algo")
        # 7) Empty learning_curves.
        bad_empty = self._write_bad_summary("empty", lambda data: data.__setitem__("learning_curves", []))
        expect_failure(["--summary", str(bad_empty)], "missing or empty", "empty")
        # 8) Neither file exists.
        expect_failure(["--summary", str(self.tmp / "none1.json"), "--curves", str(self.tmp / "none2.csv")], "neither summary.json", "missing_files")
        # 9) Full protocol check fails on a 3-run synthetic summary.
        small_summary, small_csv, _ = _write_full_summary(self.tmp / "small_campaign", _full_records(3))
        expect_failure(["--summary", str(small_summary), "--curves", str(small_csv), "--expect-protocol"], "expected n_runs=30", "small_protocol")


# ===========================================================================
# 5. Final report assets (only when generated; skipped otherwise)
# ===========================================================================
class ReportAssetTests(unittest.TestCase):
    """Checks the generated report once it exists (skipped before generation)."""

    @classmethod
    def setUpClass(cls) -> None:
        if not (REPORT_TEX.exists() and REPORT_PDF.exists() and REPORT_SUMMARY.exists()):
            raise unittest.SkipTest("report assets not generated yet (outputs/reports/reproduce/)")
        if not REPORT_CURVES.exists():
            raise unittest.SkipTest("outputs/logs/reproduce/training/learning_curves.csv missing")

    def test_check_tex_against_real_summary(self) -> None:
        data = table_results.load_summary(REPORT_SUMMARY, expect_protocol=True)
        checks = table_results.check_tex(data, REPORT_TEX)
        failed = [label for label, ok in checks if not ok]
        self.assertEqual(failed, [])
        code, stdout, stderr = _run_in_process(
            table_results.main, ["--summary", str(REPORT_SUMMARY), "--check-tex", str(REPORT_TEX), "--expect-protocol"]
        )
        self.assertEqual(code, 0, msg=stdout + stderr)
        self.assertIn("checks passed", stdout)

    def test_report_figures_and_pdf(self) -> None:
        expected_figures = {
            "learning_curves_winning_rate.pdf": "winning_rate",
            "learning_curves_total_score.pdf": "total_score",
        }
        for name in expected_figures:
            source = Path(config.FIGURE_DIR) / name
            copied = REPORT_FIGURE_DIR / name
            self.assertTrue(source.exists(), msg=str(source))
            self.assertTrue(copied.exists(), msg=str(copied))
            content = copied.read_bytes()
            self.assertTrue(content.startswith(b"%PDF-"))
            self.assertEqual(copied.read_bytes(), source.read_bytes())
        for suffix in (".png",):
            for stem in ("learning_curves_winning_rate", "learning_curves_total_score"):
                png = Path(config.FIGURE_DIR) / (stem + suffix)
                self.assertTrue(png.exists(), msg=str(png))
                self.assertGreater(png.stat().st_size, 20_000)
        pdf_bytes = REPORT_PDF.read_bytes()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 50_000)
        tex = REPORT_TEX.read_text(encoding="utf-8")
        self.assertIn("figures/learning_curves_winning_rate.pdf", tex)
        self.assertIn("figures/learning_curves_total_score.pdf", tex)
        self.assertNotIn("Best", tex.split("\\begin{tabular}")[1].split("\\end{tabular}")[0])
        try:
            import pypdfium2 as pdfium
        except ImportError:  # pragma: no cover - optional dependency
            return
        document = pdfium.PdfDocument(str(REPORT_PDF))
        try:
            self.assertGreaterEqual(len(document), 2)
            self.assertLessEqual(len(document), 6)
            text = "".join(document[index].get_textpage().get_text_range() for index in range(len(document)))
            for needle in ("2048", "Table II", "Winning rate", "Total score", "CPU time [s]", "Q-Learning", "TD-State", "TD-Afterstate", "复现"):
                self.assertIn(needle, text, msg=f"missing {needle!r} in report PDF text")
        finally:
            document.close()


if __name__ == "__main__":
    unittest.main()
