"""Report / summary / plotting and CLI parser tests."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.stochastic_reward import config
from src.stochastic_reward import report
from src.stochastic_reward.trainer import read_json, write_json_atomic

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_payload(method: str) -> tuple[dict, dict]:
    cfg = config.get_config(method)
    history = []
    for i in range(1, 5):
        history.append(
            {
                "trained_games": i * 125000,
                "win_rate": 0.5 + 0.1 * i,
                "mean_score": 20000.0 + 5000.0 * i,
                "std_score": 5000.0,
                "median_score": 25000.0,
                "max_tile": 2048,
                "eval_games": 200 if i < 4 else 1000,
                "mean_moves": 1500.0 + 100.0 * i,
                "eval_seed": cfg.curve_eval_seed,
                "eval_elapsed_seconds": 0.1,
                "cpu_time_seconds": 100.0 * i,
                "wall_time_seconds": 110.0 * i,
            }
        )
    final = {
        "num_games": 1000,
        "eval_seed": cfg.eval_seed,
        "win_rate": 0.9,
        "wins": 900,
        "mean_score": 50000.0,
        "std_score": 10000.0,
        "median_score": 52000.0,
        "min_score": 5000.0,
        "max_score": 120000.0,
        "max_tile": 4096,
        "mean_moves": 2400.0,
        "max_tile_distribution": [
            {"max_tile": 2048, "max_exponent": 11, "count": 100, "fraction": 0.1},
            {"max_tile": 4096, "max_exponent": 12, "count": 900, "fraction": 0.9},
        ],
        "elapsed_seconds": 0.4,
        "eval_kind": "final",
    }
    log = {
        "method": method,
        "label": config.METHOD_LABELS[method],
        "config": cfg.to_dict(),
        "completed": True,
        "trained_games": 500000,
        "history": history,
        "final_eval": final,
        "timing": {"cpu_time_seconds": 400.0, "wall_time_seconds": 420.0, "eval_time_seconds": 1.0},
    }
    final_payload = dict(final)
    final_payload.update(
        {
            "method": method,
            "label": config.METHOD_LABELS[method],
            "trained_games": 500000,
            "eval_games": 1000,
            "eval_seed": cfg.eval_seed,
            "cpu_time_seconds": 400.0,
            "wall_time_seconds": 420.0,
            "eval_time_seconds": 1.0,
        }
    )
    return log, final_payload


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="sr_report_")
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.train_dir = root / "train_logs"
        cls.eval_dir = root / "eval_logs"
        cls.log_dir = root / "logs"
        cls.fig_dir = root / "figures"
        cls.report_dir = root / "report"
        cls.train_dir.mkdir(parents=True)
        cls.eval_dir.mkdir(parents=True)
        for method in config.METHODS:
            log, final = _synthetic_payload(method)
            write_json_atomic(cls.train_dir / f"{method}_train_log.json", log)
            write_json_atomic(cls.eval_dir / f"{method}_final_eval.json", final)

    def test_wilson_interval_bounds(self) -> None:
        low, high = report.wilson_interval(900, 1000)
        self.assertLess(low, 0.9)
        self.assertGreater(high, 0.9)
        self.assertGreater(low, 0.87)
        self.assertLess(high, 0.93)
        self.assertEqual(report.wilson_interval(0, 0), (0.0, 0.0))
        low0, high0 = report.wilson_interval(0, 100)
        self.assertAlmostEqual(low0, 0.0, places=12)
        self.assertGreater(high0, 0.0)

    def test_build_summary_schema_and_values(self) -> None:
        summary = report.build_summary(
            write=False,
            train_log_dir=self.train_dir,
            eval_log_dir=self.eval_dir,
            include_baselines=False,
        )
        self.assertEqual(summary["branch"], "stochastic_reward")
        self.assertEqual(len(summary["comparison"]), 3)
        self.assertEqual(set(summary["methods"]), set(config.METHODS))
        for m in config.METHODS:
            item = summary["methods"][m]
            self.assertEqual(item["win_rate"], 0.9)
            self.assertEqual(item["wins"], 900)
            self.assertEqual(item["mean_score"], 50000.0)
            self.assertEqual(item["trained_games"], 500000)
            self.assertEqual(len(item["history"]), 4)
            self.assertAlmostEqual(item["win_rate_ci95_low"], report.wilson_interval(900, 1000)[0])
        self.assertEqual(summary["protocol"]["games"], 500000)
        self.assertEqual(len(summary["deltas"]), 3)

    def test_plot_all_writes_figures_and_markdown(self) -> None:
        summary = report.plot_all(
            write_summary=True,
            train_log_dir=self.train_dir,
            eval_log_dir=self.eval_dir,
            log_dir=self.log_dir,
            figure_dir=self.fig_dir,
            report_dir=self.report_dir,
        )
        self.assertTrue((self.log_dir / "summary.json").is_file())
        self.assertTrue((self.log_dir / "final_comparison.csv").is_file())
        self.assertTrue((self.log_dir / "learning_curves.csv").is_file())
        self.assertTrue((self.report_dir / "summary.json").is_file())
        self.assertTrue((self.report_dir / "report.md").is_file())
        self.assertTrue((self.report_dir / "final_comparison.csv").is_file())
        self.assertTrue((self.report_dir / "baseline_reference.csv").is_file())
        names = {Path(p).name for p in summary["figures"]}
        for name in (
            "learning_curves.png", "learning_curves.pdf",
            "learning_curve_win_rate.png", "learning_curve_mean_score.png",
            "final_comparison.png", "final_comparison.pdf",
            "max_tile_distribution.png", "max_tile_distribution.pdf",
        ):
            self.assertIn(name, names)
        for path in summary["figures"]:
            p = Path(path)
            self.assertTrue(p.is_file() and p.stat().st_size > 0, path)
        with open(self.fig_dir / "learning_curves.png", "rb") as handle:
            self.assertEqual(handle.read(8)[:4], b"\x89PNG")
        payload = json.loads((self.log_dir / "summary.json").read_text())
        self.assertEqual(len(payload["figures"]), len(summary["figures"]))
        md = (self.report_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("Stochastic Reward 分支实验报告", md)
        self.assertIn("PBRS TD-Afterstate", md)
        self.assertIn("post_decision", md)
        self.assertIn("50,000.0", md)

    def test_markdown_includes_baseline_comparison_when_present(self) -> None:
        summary = report.plot_all(
            write_summary=False,
            train_log_dir=self.train_dir,
            eval_log_dir=self.eval_dir,
            log_dir=self.log_dir,
            figure_dir=self.fig_dir,
            report_dir=self.report_dir,
        )
        md = report.render_markdown(summary)
        self.assertIn("与 post_decision 500,000 局基线对比", md)
        self.assertIn("TD-Afterstate", md)
        self.assertIn("Coupled Dual-TD", md)
        self.assertIn("Δ胜率", md)

    def test_load_baselines_reads_documented_values(self) -> None:
        baselines = report.load_baselines()
        self.assertIn("td_afterstate", baselines["multirun"])
        b = baselines["multirun"]["td_afterstate"]
        self.assertAlmostEqual(b["win_rate_mean"], 0.9033, places=3)
        self.assertAlmostEqual(b["total_score_mean"], 51282.7, places=0)
        c = baselines["multirun"]["td_coupled_dual"]
        self.assertAlmostEqual(c["win_rate_mean"], 0.8811, places=3)
        self.assertAlmostEqual(c["total_score_mean"], 46701.4, places=0)


class CliTests(unittest.TestCase):
    def test_build_parser_train_defaults(self) -> None:
        from main import stochastic_reward as cli

        args = cli.build_parser().parse_args(["train"])
        self.assertEqual(args.command, "train")
        self.assertEqual(args.method, "all")
        self.assertFalse(args.resume)
        self.assertFalse(args.quiet)
        self.assertIsNone(args.games)
        self.assertIs(args.func, cli.cmd_train)

    def test_build_parser_subcommands(self) -> None:
        from main import stochastic_reward as cli

        parser = cli.build_parser()
        args = parser.parse_args([
            "train", "--method", "pbrs_td_afterstate", "--games", "32", "--resume", "--quiet",
        ])
        self.assertEqual(args.method, "pbrs_td_afterstate")
        self.assertEqual(args.games, 32)
        self.assertTrue(args.resume)
        self.assertTrue(args.quiet)
        self.assertIs(args.func, cli.cmd_train)
        args = parser.parse_args([
            "evaluate", "--method", "asym_coupled_dual", "--games", "5", "--seed", "7",
            "--checkpoint", "some.npz",
        ])
        self.assertEqual(args.method, "asym_coupled_dual")
        self.assertEqual(args.games, 5)
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.checkpoint, "some.npz")
        self.assertIs(args.func, cli.cmd_evaluate)
        args = parser.parse_args(["report", "--no-plot"])
        self.assertTrue(args.no_plot)
        self.assertIs(args.func, cli.cmd_report)
        args = parser.parse_args(["run-all", "--games", "100", "--fresh", "--quiet"])
        self.assertEqual(args.games, 100)
        self.assertTrue(args.fresh)
        self.assertTrue(args.quiet)
        self.assertIs(args.func, cli.cmd_run_all)
        args = parser.parse_args(["status"])
        self.assertIs(args.func, cli.cmd_status)

    def test_build_parser_rejects_bad_choice(self) -> None:
        from main import stochastic_reward as cli

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.build_parser().parse_args(["train", "--method", "bogus"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.build_parser().parse_args([])

    def test_resolve_methods_helper(self) -> None:
        from main import stochastic_reward as cli

        self.assertEqual(cli._resolve_methods("all"), list(config.METHODS))
        self.assertEqual(cli._resolve_methods("pbrs_coupled_dual"), ["pbrs_coupled_dual"])

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "main.stochastic_reward", *args],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )

    def test_help_subprocess_exits_zero(self) -> None:
        proc = self._run_cli("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("stochastic_reward", proc.stdout)
        for command in ("train", "evaluate", "report", "run-all", "status"):
            self.assertIn(command, proc.stdout)
        proc = self._run_cli("train", "--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--resume", proc.stdout)

    def test_status_subprocess_exits_zero(self) -> None:
        proc = self._run_cli("status")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for method in config.METHODS:
            self.assertIn(method, proc.stdout)
        self.assertIn("target= 500000", proc.stdout)

    def test_cmd_status_reads_paths_without_writing(self) -> None:
        from main import stochastic_reward as cli

        missing = Path("/nonexistent-stochastic-reward-test")
        out = io.StringIO()
        with mock.patch.object(
            config, "resume_checkpoint_path", lambda method: missing / method / "latest.npz"
        ), mock.patch.object(
            config, "latest_checkpoint_path", lambda method: missing / f"{method}.npz"
        ):
            with contextlib.redirect_stdout(out):
                code = cli.cmd_status(cli.build_parser().parse_args(["status"]))
        self.assertEqual(code, 0)
        text = out.getvalue()
        for method in config.METHODS:
            self.assertIn(method, text)
        self.assertIn("not started", text)

    def test_cmd_report_with_patched_paths(self) -> None:
        from main import stochastic_reward as cli

        tmp = tempfile.TemporaryDirectory(prefix="sr_cli_report_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        train_dir = root / "train_logs"
        eval_dir = root / "eval_logs"
        log_dir = root / "logs"
        fig_dir = root / "figures"
        report_dir = root / "report"
        train_dir.mkdir(parents=True)
        eval_dir.mkdir(parents=True)
        for method in config.METHODS:
            log, final = _synthetic_payload(method)
            write_json_atomic(train_dir / f"{method}_train_log.json", log)
            write_json_atomic(eval_dir / f"{method}_final_eval.json", final)
        out = io.StringIO()
        with mock.patch.multiple(
            config,
            TRAIN_LOG_DIR=train_dir,
            EVAL_LOG_DIR=eval_dir,
            LOG_DIR=log_dir,
            FIGURE_DIR=fig_dir,
            REPORT_DIR=report_dir,
        ):
            with contextlib.redirect_stdout(out):
                code = cli.cmd_report(cli.build_parser().parse_args(["report"]))
        self.assertEqual(code, 0)
        self.assertTrue((log_dir / "summary.json").is_file())
        self.assertTrue((report_dir / "report.md").is_file())
        self.assertTrue((fig_dir / "learning_curves.png").is_file())
        self.assertIn("PBRS TD-Afterstate", out.getvalue())


if __name__ == "__main__":
    unittest.main()
