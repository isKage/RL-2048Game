"""30-run aggregation helpers (mean ± t-based CI) and plotting smoke tests."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.post_decision import config, multirun as mr


class MultirunHelperTests(unittest.TestCase):
    def test_eval_points_cover_25k_grid(self):
        pts = mr.eval_points(500_000, 25_000)
        self.assertEqual(pts[0], 25_000)
        self.assertEqual(pts[-1], 500_000)
        self.assertEqual(len(pts), 20)

    def test_mean_ci_uses_t29_half_width(self):
        values = [1.0, 2.0, 3.0, 4.0]
        mean, half = mr._mean_ci(values)
        self.assertAlmostEqual(mean, 2.5)
        std = (sum((v - mean) ** 2 for v in values) / 3) ** 0.5
        self.assertAlmostEqual(half, mr.T_CRIT_29 * std / math.sqrt(4))

    def test_aggregate_and_plots_from_synthetic_runs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            log_dir = tmp / "logs"
            fig_dir = tmp / "fig"
            log_dir.mkdir(parents=True)
            points = [25000, 50000, 500000]
            for method in config.METHODS:
                for run in range(mr.N_RUNS):
                    hist = [
                        {
                            "trained_games": g,
                            "win_rate": 0.5 + 0.01 * run,
                            "mean_score": 20000.0 + 100.0 * run,
                        }
                        for g in points
                    ]
                    rec = {
                        "method": method,
                        "run": run,
                        "games": 500000,
                        "history": hist,
                        "final_eval": {"win_rate": 0.5 + 0.01 * run,
                                       "mean_score": 20000.0 + 100.0 * run},
                        "cpu_time_seconds": 300.0 + run,
                    }
                    (log_dir / f"{method}_run{run:02d}.json").write_text(json.dumps(rec))
            with mock.patch.object(mr, "MULTIRUN_LOG_DIR", log_dir):
                summary = mr.aggregate(mr.N_RUNS, save=True)
                self.assertTrue((log_dir / "summary.json").exists())
                self.assertTrue((log_dir / "learning_curves.csv").exists())
                self.assertEqual(len(summary["curves"]["td_afterstate"]), 3)
                self.assertAlmostEqual(
                    summary["final"]["td_afterstate"]["win_rate_mean"],
                    0.5 + 0.01 * 14.5,
                )
                figs = mr.plot_curves(summary, out_dir=fig_dir)
                self.assertEqual(len(figs), 4)
                for p in figs:
                    self.assertTrue(p.exists() and p.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
