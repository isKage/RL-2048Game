"""Report/statistics helpers, summary building and CLI smoke tests."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.post_decision import config, report
from src.post_decision.trainer import metrics_from_arrays
from main import post_decision as pd_cli


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class StatisticsHelperTests(unittest.TestCase):
    """wilson_interval / mean_ci95 / metrics_from_arrays sanity checks."""

    def test_wilson_interval_known_values(self) -> None:
        low, high = report.wilson_interval(5, 10)
        self.assertAlmostEqual(low, 0.2365930905, places=8)
        self.assertAlmostEqual(high, 0.7634069095, places=8)
        low, high = report.wilson_interval(3, 100)
        self.assertAlmostEqual(low, 0.0102545240, places=8)
        self.assertAlmostEqual(high, 0.0845193643, places=8)

    def test_wilson_interval_edges(self) -> None:
        self.assertEqual(report.wilson_interval(0, 0), (0.0, 0.0))
        self.assertEqual(report.wilson_interval(3, 0), (0.0, 0.0))
        low, high = report.wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertLess(high, 1.0)
        low, high = report.wilson_interval(10, 10)
        self.assertAlmostEqual(high, 1.0, places=12)
        self.assertGreater(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_wilson_interval_properties(self) -> None:
        previous_low = -1.0
        for successes in range(0, 11):
            low, high = report.wilson_interval(successes, 10)
            self.assertGreaterEqual(low, 0.0)
            self.assertLessEqual(high, 1.0)
            self.assertLessEqual(low, high)
            self.assertLessEqual(low, successes / 10.0 + 1e-15)
            self.assertGreaterEqual(high, successes / 10.0 - 1e-15)
            self.assertGreaterEqual(low, previous_low)
            previous_low = low
        small_low, small_high = report.wilson_interval(50, 100)
        large_low, large_high = report.wilson_interval(500, 1000)
        self.assertLess(large_high - large_low, small_high - small_low)

    def test_mean_ci95(self) -> None:
        self.assertEqual(report.mean_ci95(np.array([1.0])), (0.0, 0.0))
        self.assertEqual(report.mean_ci95(np.array([])), (0.0, 0.0))
        values = np.array([1.0, 2.0, 3.0, 4.0])
        mean, half = report.mean_ci95(values)
        self.assertAlmostEqual(mean, 2.5)
        self.assertAlmostEqual(half, 1.959963984540054 * values.std(ddof=1) / 2.0)

    def test_metrics_from_arrays(self) -> None:
        scores = np.array([2, 4, 4, 8], dtype=np.int64)
        max_exponents = np.array([1, 2, 2, 3], dtype=np.int64)
        moves = np.array([1, 2, 3, 4], dtype=np.int64)
        metrics = metrics_from_arrays(
            scores, max_exponents, moves, eval_seed=17, elapsed=0.5, win_exponent=11,
        )
        self.assertEqual(metrics["num_games"], 4)
        self.assertEqual(metrics["eval_seed"], 17)
        self.assertEqual(metrics["wins"], 0)
        self.assertEqual(metrics["win_rate"], 0.0)
        self.assertEqual(metrics["mean_score"], 4.5)
        self.assertAlmostEqual(metrics["std_score"], float(np.std(scores, ddof=1)))
        self.assertEqual(metrics["median_score"], 4.0)
        self.assertEqual(metrics["min_score"], 2.0)
        self.assertEqual(metrics["max_score"], 8.0)
        self.assertEqual(metrics["max_tile"], 8)
        self.assertEqual(metrics["mean_moves"], 2.5)
        self.assertEqual(metrics["elapsed_seconds"], 0.5)
        distribution = metrics["max_tile_distribution"]
        self.assertEqual([d["max_exponent"] for d in distribution], [1, 2, 3])
        self.assertEqual([d["count"] for d in distribution], [1, 2, 1])
        self.assertEqual([d["max_tile"] for d in distribution], [2, 4, 8])
        self.assertAlmostEqual(sum(d["fraction"] for d in distribution), 1.0)

        won = metrics_from_arrays(
            scores, max_exponents, moves, eval_seed=1, elapsed=0.0, win_exponent=2,
        )
        self.assertEqual(won["wins"], 3)
        self.assertEqual(won["win_rate"], 0.75)

        single = metrics_from_arrays(
            np.array([10]), np.array([4]), np.array([7]), eval_seed=3, elapsed=0.0, win_exponent=11,
        )
        self.assertEqual(single["std_score"], 0.0)
        self.assertEqual(single["num_games"], 1)


def _fake_history() -> list[dict]:
    return [
        {
            "trained_games": 4,
            "win_rate": 0.0,
            "mean_score": 100.0,
            "std_score": 10.0,
            "median_score": 95.0,
            "max_tile": 64,
            "eval_games": 2,
            "mean_moves": 50.0,
            "eval_seed": 10240618,
            "eval_elapsed_seconds": 0.01,
            "cpu_time_seconds": 1.0,
            "wall_time_seconds": 1.1,
        },
        {
            "trained_games": 8,
            "win_rate": 0.0,
            "mean_score": 200.0,
            "std_score": 20.0,
            "median_score": 190.0,
            "max_tile": 128,
            "eval_games": 2,
            "mean_moves": 70.0,
            "eval_seed": 10240618,
            "eval_elapsed_seconds": 0.02,
            "cpu_time_seconds": 2.0,
            "wall_time_seconds": 2.2,
        },
    ]


def _fake_final_eval() -> dict:
    return {
        "num_games": 100,
        "eval_seed": 10240617,
        "win_rate": 0.1,
        "wins": 10,
        "mean_score": 1000.0,
        "std_score": 200.0,
        "median_score": 950.0,
        "min_score": 100.0,
        "max_score": 3000.0,
        "max_tile": 512,
        "mean_moves": 300.0,
        "max_tile_distribution": [
            {"max_tile": 256, "max_exponent": 8, "count": 90, "fraction": 0.9},
            {"max_tile": 512, "max_exponent": 9, "count": 10, "fraction": 0.1},
        ],
        "elapsed_seconds": 0.5,
        "eval_kind": "final",
    }


class BuildSummaryTests(unittest.TestCase):
    """build_summary / plot_all on a fully isolated temp config dir tree."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="pd_report_")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.log_dir = cls.root / "logs"
        cls.train_dir = cls.log_dir / "training"
        cls.eval_dir = cls.log_dir / "evaluation"
        cls.figure_dir = cls.root / "figures"
        cls.latest_dir = cls.root / "latest"
        for directory in (cls.train_dir, cls.eval_dir, cls.figure_dir, cls.latest_dir):
            directory.mkdir(parents=True, exist_ok=True)
        for method in config.METHODS:
            cfg = config.get_config(method)
            history = _fake_history()
            final = _fake_final_eval()
            final.update({"method": method, "label": cfg.label, "trained_games": 8})
            log = {
                "method": method,
                "label": cfg.label,
                "config": cfg.to_dict(),
                "completed": True,
                "trained_games": 8,
                "history": history,
                "final_eval": final,
                "timing": {
                    "cpu_time_seconds": 2.5,
                    "wall_time_seconds": 3.0,
                    "eval_time_seconds": 0.4,
                },
            }
            (cls.train_dir / f"{method}_train_log.json").write_text(json.dumps(log))
            (cls.eval_dir / f"{method}_final_eval.json").write_text(json.dumps(final))
        cls.patcher = mock.patch.multiple(
            config,
            TRAIN_LOG_DIR=cls.train_dir,
            EVAL_LOG_DIR=cls.eval_dir,
            LOG_DIR=cls.log_dir,
            FIGURE_DIR=cls.figure_dir,
            CHECKPOINT_LATEST_DIR=cls.latest_dir,
            ensure_output_dirs=lambda: None,
        )
        cls.patcher.start()
        cls.addClassCleanup(cls.patcher.stop)
        cls.summary = report.build_summary(write=True)

    def test_build_summary_structure_and_protocol(self) -> None:
        summary = self.summary
        self.assertEqual(summary["branch"], "post_decision")
        self.assertEqual(summary["schema"], "2048-post-decision-summary/v1")
        protocol = summary["protocol"]
        self.assertEqual(protocol["games"], 25000)
        self.assertEqual(protocol["runs"], 1)
        self.assertEqual(protocol["alpha"], 0.0025)
        self.assertEqual(protocol["epsilon"], 0.0)
        self.assertEqual(protocol["eval_games"], 1000)
        self.assertEqual(protocol["curve_eval_interval"], 2500)
        self.assertEqual(protocol["curve_eval_games"], 200)
        self.assertEqual(protocol["num_tuples"], 17)
        self.assertEqual(protocol["total_weights_per_table"], 860625)
        self.assertEqual(protocol["win_tile"], 2048)
        self.assertEqual(set(summary["methods"]), set(config.METHODS))
        self.assertEqual(len(summary["comparison"]), 2)
        self.assertEqual([row["method"] for row in summary["comparison"]], list(config.METHODS))

    def test_build_summary_method_metrics_and_wilson_ci(self) -> None:
        for method in config.METHODS:
            with self.subTest(method=method):
                item = self.summary["methods"][method]
                self.assertEqual(item["method"], method)
                self.assertEqual(item["label"], config.METHOD_LABELS[method])
                self.assertEqual(item["trained_games"], 8)
                self.assertEqual(item["eval_games"], 100)
                self.assertEqual(item["eval_seed"], 10240617)
                self.assertEqual(item["win_rate"], 0.1)
                self.assertEqual(item["wins"], 10)
                self.assertAlmostEqual(item["mean_score"], 1000.0)
                self.assertEqual(item["max_tile"], 512)
                self.assertEqual(len(item["history"]), 2)
                low, high = report.wilson_interval(10, 100)
                self.assertAlmostEqual(item["win_rate_ci95_low"], low)
                self.assertAlmostEqual(item["win_rate_ci95_high"], high)
                self.assertLess(item["win_rate_ci95_low"], item["win_rate"])
                self.assertGreater(item["win_rate_ci95_high"], item["win_rate"])
                self.assertAlmostEqual(
                    item["mean_score_ci95_halfwidth"],
                    1.959963984540054 * 200.0 / 10.0,
                )
                self.assertEqual(
                    item["checkpoint_latest"],
                    str(self.latest_dir / config.LATEST_CHECKPOINT_NAMES[method]),
                )
                self.assertEqual(item["train_log"], str(self.train_dir / f"{method}_train_log.json"))
                self.assertEqual(item["final_eval_log"], str(self.eval_dir / f"{method}_final_eval.json"))

    def test_build_summary_writes_summary_json_and_comparison_csv(self) -> None:
        payload = json.loads((self.log_dir / "summary.json").read_text())
        self.assertEqual(payload["branch"], "post_decision")
        self.assertEqual(set(payload["methods"]), set(config.METHODS))
        self.assertIn("comparison", payload)
        with open(self.log_dir / "final_comparison.csv", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["method"] for row in rows], list(config.METHODS))
        for row in rows:
            self.assertAlmostEqual(float(row["win_rate"]), 0.1)
            self.assertAlmostEqual(float(row["mean_score"]), 1000.0)
            self.assertEqual(int(row["trained_games"]), 8)
        self.assertIn("win_rate_ci95_low", rows[0])
        self.assertIn("mean_score_ci95_halfwidth", rows[0])

    def test_learning_curves_csv(self) -> None:
        with open(self.train_dir / "learning_curves.csv", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            [(row["method"], int(row["trained_games"])) for row in rows],
            [("td_afterstate", 4), ("td_afterstate", 8), ("td_coupled_dual", 4), ("td_coupled_dual", 8)],
        )
        self.assertEqual(float(rows[0]["mean_score"]), 100.0)
        self.assertEqual(float(rows[-1]["mean_score"]), 200.0)

    def test_plot_all_writes_figures_in_temp_dir(self) -> None:
        mpl_config = self.root / "mplconfig"
        mpl_config.mkdir(exist_ok=True)
        # The sandbox may block writing ~/.matplotlib; copy an existing font
        # cache (if any) so matplotlib does not rebuild it from scratch.
        user_mpl_cache = Path.home() / ".matplotlib"
        if user_mpl_cache.is_dir():
            for cached in user_mpl_cache.glob("fontlist*.json"):
                try:
                    shutil.copyfile(cached, mpl_config / cached.name)
                except OSError:
                    pass
        old_mpl = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = str(mpl_config)
        try:
            summary = report.plot_all(write_summary=True)
        finally:
            if old_mpl is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old_mpl
        figures = [Path(path) for path in summary["figures"]]
        self.assertEqual(len(figures), 10)
        self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in figures))
        names = {path.name for path in figures}
        self.assertIn("learning_curves.png", names)
        self.assertIn("learning_curves.pdf", names)
        self.assertIn("final_comparison.png", names)
        self.assertIn("max_tile_distribution.png", names)
        self.assertTrue(str(self.figure_dir) in str(figures[0]))
        with open(figures[0], "rb") as handle:
            self.assertEqual(handle.read(8)[:4], b"\x89PNG")
        payload = json.loads((self.log_dir / "summary.json").read_text())
        self.assertEqual(len(payload["figures"]), 10)


class CliTests(unittest.TestCase):
    """argparse-level and subprocess smoke tests for main/post_decision.py."""

    def test_build_parser_train_defaults(self) -> None:
        args = pd_cli.build_parser().parse_args(["train"])
        self.assertEqual(args.command, "train")
        self.assertEqual(args.method, "both")
        self.assertFalse(args.resume)
        self.assertFalse(args.quiet)
        self.assertIsNone(args.games)
        self.assertIs(args.func, pd_cli.cmd_train)

    def test_build_parser_subcommands(self) -> None:
        parser = pd_cli.build_parser()
        args = parser.parse_args([
            "train", "--method", "td_coupled_dual", "--games", "32", "--resume", "--quiet",
        ])
        self.assertEqual(args.method, "td_coupled_dual")
        self.assertEqual(args.games, 32)
        self.assertTrue(args.resume)
        self.assertTrue(args.quiet)
        args = parser.parse_args([
            "evaluate", "--method", "td_afterstate", "--games", "5", "--seed", "7",
            "--checkpoint", "some.npz",
        ])
        self.assertEqual(args.method, "td_afterstate")
        self.assertEqual(args.games, 5)
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.checkpoint, "some.npz")
        self.assertIs(args.func, pd_cli.cmd_evaluate)
        args = parser.parse_args(["report", "--no-plot"])
        self.assertTrue(args.no_plot)
        self.assertIs(args.func, pd_cli.cmd_report)
        args = parser.parse_args(["all", "--games", "100", "--fresh", "--quiet"])
        self.assertEqual(args.games, 100)
        self.assertTrue(args.fresh)
        self.assertTrue(args.quiet)
        args = parser.parse_args(["status"])
        self.assertIs(args.func, pd_cli.cmd_status)

    def test_build_parser_rejects_bad_choice(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                pd_cli.build_parser().parse_args(["train", "--method", "bogus"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                pd_cli.build_parser().parse_args([])

    def test_resolve_methods_helper(self) -> None:
        self.assertEqual(pd_cli._resolve_methods("both"), list(config.METHODS))
        self.assertEqual(pd_cli._resolve_methods("all"), list(config.METHODS))
        self.assertEqual(pd_cli._resolve_methods("td_afterstate"), ["td_afterstate"])
        self.assertEqual(pd_cli._resolve_methods("td_coupled_dual"), ["td_coupled_dual"])

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "main.post_decision", *args],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )

    def test_help_subprocess_exits_zero(self) -> None:
        proc = self._run_cli("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("post_decision", proc.stdout)
        for command in ("train", "evaluate", "report", "all", "status"):
            self.assertIn(command, proc.stdout)
        proc = self._run_cli("train", "--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--resume", proc.stdout)

    def test_status_subprocess_exits_zero(self) -> None:
        proc = self._run_cli("status")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("td_afterstate", proc.stdout)
        self.assertIn("td_coupled_dual", proc.stdout)
        self.assertIn("target= 25000", proc.stdout)

    def test_cmd_status_reads_paths_without_writing(self) -> None:
        missing = Path("/nonexistent-post-decision-test")
        out = io.StringIO()
        with mock.patch.object(config, "resume_checkpoint_path", lambda method: missing / method / "latest.npz"), \
                mock.patch.object(config, "latest_checkpoint_path", lambda method: missing / f"{method}.npz"):
            with contextlib.redirect_stdout(out):
                code = pd_cli.cmd_status(pd_cli.build_parser().parse_args(["status"]))
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("td_afterstate", text)
        self.assertIn("td_coupled_dual", text)
        self.assertIn("not started", text)
        self.assertIn("trained=     0", text)


if __name__ == "__main__":
    unittest.main()
