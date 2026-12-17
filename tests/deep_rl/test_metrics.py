"""Tests for evaluation confidence intervals, summary metrics and hardware info.

Statistical scope: one training run per method, 1,000 evaluation games;
winning rate uses a Wilson score interval and average total score a percentile
bootstrap CI (fixed seed, 10,000 resamples by default).
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path
from statistics import NormalDist

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.metrics import (
    ACHIEVEMENT_TILES,
    Z_95,
    bootstrap_mean_ci,
    collect_hardware_info,
    compute_evaluation_metrics,
    max_tile_rates,
    wilson_interval,
)

# Reference values from the closed-form Wilson score formula (z = 1.959964).
WILSON_REFERENCE = {
    (0, 1000): (None, 0.003826758485555124),
    (500, 1000): (0.4690696003681042, 0.5309303996318958),
    (1000, 1000): (0.9961732415144449, 1.0),
    (1, 1): (0.20654931437723742, 1.0),
    (1, 10): (0.01787621309507289, 0.4041500267952385),
    (37, 100): (0.28182360534324535, 0.46779470419057084),
    (10, 20): (0.29929800819821234, 0.7007019918017877),
    (800, 1000): (0.7740810353518655, 0.8236229095568016),
    (900, 1000): (0.8798480368046516, 0.9170905564069043),
}


class TestWilsonInterval(unittest.TestCase):
    def test_known_values_match_closed_form(self):
        for (k, n), (lo_ref, hi_ref) in WILSON_REFERENCE.items():
            with self.subTest(k=k, n=n):
                lo, hi = wilson_interval(k, n)
                self.assertIsInstance(lo, float)
                self.assertIsInstance(hi, float)
                self.assertGreaterEqual(lo, 0.0)
                self.assertLessEqual(hi, 1.0)
                if lo_ref is None:
                    # 0/1000: formula's cancellation leaves ~2e-19; effectively 0
                    self.assertGreaterEqual(lo, 0.0)
                    self.assertLess(lo, 1e-12)
                else:
                    self.assertAlmostEqual(lo, lo_ref, delta=1e-6)
                self.assertAlmostEqual(hi, hi_ref, delta=1e-6)

    def test_known_table_approximations(self):
        # commonly tabulated 95% Wilson intervals
        lo, hi = wilson_interval(500, 1000)
        self.assertAlmostEqual(lo, 0.469, delta=5e-4)
        self.assertAlmostEqual(hi, 0.531, delta=5e-4)
        lo, hi = wilson_interval(0, 1000)
        self.assertAlmostEqual(lo, 0.0, delta=1e-12)
        self.assertAlmostEqual(hi, 0.00383, delta=5e-6)
        lo, hi = wilson_interval(1000, 1000)
        self.assertAlmostEqual(lo, 0.99617, delta=5e-6)
        self.assertAlmostEqual(hi, 1.0, delta=1e-12)
        lo, hi = wilson_interval(1, 1)
        self.assertAlmostEqual(lo, 0.20655, delta=5e-6)
        self.assertEqual(hi, 1.0)

    def test_boundaries_zero_and_one(self):
        lo, hi = wilson_interval(0, 1)
        self.assertAlmostEqual(lo, 0.0, delta=1e-12)
        self.assertAlmostEqual(hi, 0.7934506856227626, delta=1e-6)
        lo, hi = wilson_interval(1, 1)
        self.assertAlmostEqual(lo, 0.20654931437723742, delta=1e-6)
        self.assertEqual(hi, 1.0)
        # all failures / all successes on a larger n
        lo, hi = wilson_interval(0, 1000)
        self.assertLess(lo, 1e-12)
        self.assertGreater(hi, 0.0)
        lo, hi = wilson_interval(1000, 1000)
        self.assertGreater(lo, 0.99)
        self.assertEqual(hi, 1.0)
        # 95% upper bound for 0/n is z^2 / (n + z^2)
        _, hi0 = wilson_interval(0, 1000)
        self.assertAlmostEqual(hi0, Z_95**2 / (1000 + Z_95**2), places=12)

    def test_interval_contains_point_estimate(self):
        for k, n in [(0, 10), (1, 10), (3, 17), (37, 100), (500, 1000), (999, 1000), (10, 10)]:
            with self.subTest(k=k, n=n):
                lo, hi = wilson_interval(k, n)
                phat = k / n
                self.assertLessEqual(lo, phat + 1e-12)
                self.assertGreaterEqual(hi, phat - 1e-12)
                self.assertLessEqual(lo, hi)

    def test_symmetry_under_complement(self):
        for k, n in [(0, 10), (1, 10), (3, 17), (37, 100), (500, 1000), (800, 1000), (10, 10)]:
            with self.subTest(k=k, n=n):
                lo, hi = wilson_interval(k, n)
                lo_comp, hi_comp = wilson_interval(n - k, n)
                self.assertAlmostEqual(lo, 1.0 - hi_comp, places=12)
                self.assertAlmostEqual(hi, 1.0 - lo_comp, places=12)

    def test_z_parameter_controls_width(self):
        narrow = wilson_interval(500, 1000, z=1.0)
        wide = wilson_interval(500, 1000, z=Z_95)
        self.assertLess(narrow[1] - narrow[0], wide[1] - wide[0])
        self.assertLessEqual(narrow[0], 0.5)
        self.assertGreaterEqual(narrow[1], 0.5)
        self.assertEqual(wilson_interval(5, 10, z=0.0), (0.5, 0.5))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            wilson_interval(0, 0)
        with self.assertRaises(ValueError):
            wilson_interval(0, -1)
        with self.assertRaises(ValueError):
            wilson_interval(-1, 10)
        with self.assertRaises(ValueError):
            wilson_interval(11, 10)
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)

    def test_z_95_constant(self):
        self.assertAlmostEqual(Z_95, 1.959963984540054, places=12)


class TestBootstrapMeanCI(unittest.TestCase):
    def test_default_settings(self):
        params = inspect.signature(bootstrap_mean_ci).parameters
        self.assertEqual(params["n_resamples"].default, 10_000)
        self.assertEqual(params["seed"].default, 20261216)
        self.assertEqual(params["confidence"].default, 0.95)
        params_eval = inspect.signature(compute_evaluation_metrics).parameters
        self.assertEqual(params_eval["bootstrap_resamples"].default, 10_000)
        self.assertEqual(params_eval["bootstrap_seed"].default, 20261216)
        self.assertEqual(params_eval["confidence"].default, 0.95)

    def test_fixed_seed_reproducible_and_covers_mean(self):
        rng = np.random.default_rng(7)
        values = np.round(rng.normal(5000.0, 1500.0, size=120), 1)
        mean = float(values.mean())
        lo, hi = bootstrap_mean_ci(values, n_resamples=2000, seed=123)
        again = bootstrap_mean_ci(values, n_resamples=2000, seed=123)
        self.assertEqual((lo, hi), again)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        self.assertLess(lo, hi)
        # list input gives the same result as ndarray input
        self.assertEqual((lo, hi), bootstrap_mean_ci(values.tolist(), n_resamples=2000, seed=123))
        # a different bootstrap seed changes the resampled means
        other = bootstrap_mean_ci(values, n_resamples=2000, seed=124)
        self.assertNotEqual((lo, hi), other)
        # default call equals explicit default arguments
        default = bootstrap_mean_ci(values)
        explicit = bootstrap_mean_ci(values, n_resamples=10_000, seed=20261216, confidence=0.95)
        self.assertEqual(default, explicit)
        self.assertLessEqual(default[0], mean)
        self.assertGreaterEqual(default[1], mean)

    def test_constant_sample_has_degenerate_interval(self):
        lo, hi = bootstrap_mean_ci([7.25] * 25, n_resamples=1000)
        self.assertEqual((lo, hi), (7.25, 7.25))
        lo, hi = bootstrap_mean_ci(np.zeros(10), n_resamples=1000)
        self.assertEqual((lo, hi), (0.0, 0.0))
        lo, hi = bootstrap_mean_ci([42.0], n_resamples=1000)
        self.assertEqual((lo, hi), (42.0, 42.0))

    def test_higher_confidence_gives_wider_interval(self):
        rng = np.random.default_rng(11)
        values = rng.normal(0.0, 100.0, size=80)
        lo90, hi90 = bootstrap_mean_ci(values, n_resamples=2000, seed=5, confidence=0.90)
        lo95, hi95 = bootstrap_mean_ci(values, n_resamples=2000, seed=5, confidence=0.95)
        self.assertGreaterEqual(lo90, lo95)
        self.assertLessEqual(hi90, hi95)
        self.assertLess(hi90 - lo90, hi95 - lo95)
        # same bootstrap draws, so the narrower level is nested in the wider one
        self.assertLessEqual(lo95, lo90)
        self.assertGreaterEqual(hi95, hi90)

    def test_negative_and_skewed_values(self):
        values = [-10.0, -5.0, -1.0, 0.0, 1.0, 2.0, 3.0, 100.0]
        lo, hi = bootstrap_mean_ci(values, n_resamples=2000, seed=3)
        mean = float(np.mean(values))
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        self.assertLess(lo, hi)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([])
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1.0, 2.0], n_resamples=999)
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1.0, 2.0], confidence=0.0)
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1.0, 2.0], confidence=1.0)
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1.0, 2.0], confidence=1.5)
        # minimum allowed n_resamples works
        lo, hi = bootstrap_mean_ci([1.0, 2.0, 3.0], n_resamples=1000, seed=1)
        self.assertLessEqual(lo, 2.0)
        self.assertGreaterEqual(hi, 2.0)


class TestMaxTileRates(unittest.TestCase):
    def test_achievement_tiles_constant(self):
        self.assertEqual(ACHIEVEMENT_TILES, (2048, 4096, 8192, 16384, 32768))

    def test_rates_are_correct(self):
        max_tiles = [512, 1024, 2048, 2048, 4096, 8192, 16384, 32768, 100, 2048]
        rates = max_tile_rates(max_tiles)
        self.assertEqual(
            set(rates),
            {"rate_2048", "rate_4096", "rate_8192", "rate_16384", "rate_32768"},
        )
        self.assertAlmostEqual(rates["rate_2048"], 0.7, places=12)
        self.assertAlmostEqual(rates["rate_4096"], 0.4, places=12)
        self.assertAlmostEqual(rates["rate_8192"], 0.3, places=12)
        self.assertAlmostEqual(rates["rate_16384"], 0.2, places=12)
        self.assertAlmostEqual(rates["rate_32768"], 0.1, places=12)
        ordered = [rates[f"rate_{tile}"] for tile in ACHIEVEMENT_TILES]
        self.assertEqual(ordered, sorted(ordered, reverse=True))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in rates.values()))
        self.assertTrue(all(isinstance(v, float) for v in rates.values()))

    def test_numpy_input(self):
        arr = np.array([2048, 2048, 4096, 1024], dtype=np.int64)
        rates = max_tile_rates(arr)
        self.assertAlmostEqual(rates["rate_2048"], 0.75, places=12)
        self.assertAlmostEqual(rates["rate_4096"], 0.25, places=12)
        self.assertAlmostEqual(rates["rate_8192"], 0.0, places=12)

    def test_zero_and_full_rates(self):
        low = max_tile_rates([2, 4, 512, 1024])
        self.assertTrue(all(v == 0.0 for v in low.values()))
        high = max_tile_rates([32768] * 5)
        self.assertTrue(all(v == 1.0 for v in high.values()))

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            max_tile_rates([])


def _eval_data():
    scores = [100.0 * (i + 1) for i in range(20)]
    steps = [10 * (i + 1) for i in range(20)]
    max_tiles = (
        [512] * 4
        + [1024] * 3
        + [2048] * 3
        + [4096] * 3
        + [8192] * 3
        + [16384] * 2
        + [32768] * 2
    )
    return scores, max_tiles, steps


REQUIRED_EVAL_FIELDS = {
    "eval_games",
    "winning_rate",
    "winning_rate_ci_low",
    "winning_rate_ci_high",
    "mean_total_score",
    "mean_total_score_ci_low",
    "mean_total_score_ci_high",
    "std_total_score",
    "median_total_score",
    "mean_episode_steps",
    "median_episode_steps",
    "max_tile",
    "rate_2048",
    "rate_4096",
    "rate_8192",
    "rate_16384",
    "rate_32768",
    "ci_method",
}


class TestComputeEvaluationMetrics(unittest.TestCase):
    def test_fields_and_values(self):
        scores, max_tiles, steps = _eval_data()
        metrics = compute_evaluation_metrics(
            scores, max_tiles, steps, bootstrap_resamples=2000, bootstrap_seed=7
        )
        self.assertTrue(REQUIRED_EVAL_FIELDS.issubset(set(metrics)), msg=REQUIRED_EVAL_FIELDS - set(metrics))
        self.assertEqual(metrics["eval_games"], 20)
        self.assertEqual(metrics["winning_rate"], 13 / 20)
        self.assertEqual(metrics["rate_2048"], 13 / 20)
        # win count = 3+3+3+2+2 = 13
        self.assertEqual(metrics["winning_rate"], metrics["rate_2048"])
        self.assertAlmostEqual(metrics["rate_4096"], 10 / 20, places=12)
        self.assertAlmostEqual(metrics["rate_8192"], 7 / 20, places=12)
        self.assertAlmostEqual(metrics["rate_16384"], 4 / 20, places=12)
        self.assertAlmostEqual(metrics["rate_32768"], 2 / 20, places=12)
        self.assertEqual(metrics["max_tile"], 32768)
        # scores 100..2000 and steps 10..200
        self.assertAlmostEqual(metrics["mean_total_score"], 1050.0, places=12)
        self.assertAlmostEqual(metrics["median_total_score"], 1050.0, places=12)
        self.assertAlmostEqual(metrics["mean_episode_steps"], 105.0, places=12)
        self.assertAlmostEqual(metrics["median_episode_steps"], 105.0, places=12)
        self.assertAlmostEqual(
            metrics["std_total_score"], float(np.std(scores, ddof=1)), places=10
        )
        self.assertEqual(
            set(metrics["ci_method"]),
            {"scope", "winning_rate", "mean_total_score", "std_total_score"},
        )
        self.assertIn("evaluation-game-level", metrics["ci_method"]["scope"])

    def test_winning_rate_ci_is_wilson(self):
        scores, max_tiles, steps = _eval_data()
        metrics = compute_evaluation_metrics(
            scores, max_tiles, steps, bootstrap_resamples=2000, bootstrap_seed=7
        )
        lo, hi = wilson_interval(13, 20)
        self.assertAlmostEqual(metrics["winning_rate_ci_low"], lo, places=12)
        self.assertAlmostEqual(metrics["winning_rate_ci_high"], hi, places=12)
        self.assertLessEqual(metrics["winning_rate_ci_low"], metrics["winning_rate"])
        self.assertGreaterEqual(metrics["winning_rate_ci_high"], metrics["winning_rate"])
        self.assertGreaterEqual(metrics["winning_rate_ci_low"], 0.0)
        self.assertLessEqual(metrics["winning_rate_ci_high"], 1.0)

    def test_score_ci_is_seeded_bootstrap_containing_mean(self):
        scores, max_tiles, steps = _eval_data()
        metrics = compute_evaluation_metrics(
            scores, max_tiles, steps, bootstrap_resamples=2000, bootstrap_seed=7
        )
        lo, hi = bootstrap_mean_ci(scores, n_resamples=2000, seed=7, confidence=0.95)
        self.assertAlmostEqual(metrics["mean_total_score_ci_low"], lo, places=12)
        self.assertAlmostEqual(metrics["mean_total_score_ci_high"], hi, places=12)
        self.assertGreaterEqual(metrics["mean_total_score_ci_low"], 0.0)
        self.assertLessEqual(
            metrics["mean_total_score_ci_low"], metrics["mean_total_score"]
        )
        self.assertGreaterEqual(
            metrics["mean_total_score_ci_high"], metrics["mean_total_score"]
        )

    def test_default_bootstrap_settings_are_applied(self):
        scores, max_tiles, steps = _eval_data()
        default = compute_evaluation_metrics(scores, max_tiles, steps)
        explicit = compute_evaluation_metrics(
            scores, max_tiles, steps, bootstrap_resamples=10_000, bootstrap_seed=20261216
        )
        self.assertEqual(default, explicit)
        lo, hi = bootstrap_mean_ci(scores)
        self.assertAlmostEqual(default["mean_total_score_ci_low"], lo, places=12)
        self.assertAlmostEqual(default["mean_total_score_ci_high"], hi, places=12)
        self.assertIn("10000 resamples", default["ci_method"]["mean_total_score"])
        self.assertIn("20261216", default["ci_method"]["mean_total_score"])
        self.assertLessEqual(lo, 1050.0)
        self.assertGreaterEqual(hi, 1050.0)

    def test_reproducible(self):
        scores, max_tiles, steps = _eval_data()
        kwargs = dict(bootstrap_resamples=2000, bootstrap_seed=7)
        a = compute_evaluation_metrics(scores, max_tiles, steps, **kwargs)
        b = compute_evaluation_metrics(scores, max_tiles, steps, **kwargs)
        self.assertEqual(a, b)

    def test_consistent_explicit_reached_2048_matches_default(self):
        scores, max_tiles, steps = _eval_data()
        flags = [tile >= 2048 for tile in max_tiles]
        kwargs = dict(bootstrap_resamples=2000, bootstrap_seed=7)
        default = compute_evaluation_metrics(scores, max_tiles, steps, **kwargs)
        explicit = compute_evaluation_metrics(
            scores, max_tiles, steps, reached_2048=flags, **kwargs
        )
        self.assertEqual(default, explicit)

    def test_explicit_reached_2048_overrides_winning_rate(self):
        scores, max_tiles, steps = _eval_data()
        flags = [i >= 10 for i in range(20)]  # 10 of 20 flags -> winning_rate 0.5
        metrics = compute_evaluation_metrics(
            scores,
            max_tiles,
            steps,
            reached_2048=flags,
            bootstrap_resamples=2000,
            bootstrap_seed=7,
        )
        self.assertEqual(metrics["winning_rate"], 0.5)
        lo, hi = wilson_interval(10, 20)
        self.assertAlmostEqual(metrics["winning_rate_ci_low"], lo, places=12)
        self.assertAlmostEqual(metrics["winning_rate_ci_high"], hi, places=12)
        # achievement rates are always computed from max_tiles
        self.assertEqual(metrics["rate_2048"], 13 / 20)

    def test_non_default_confidence(self):
        scores, max_tiles, steps = _eval_data()
        kwargs = dict(bootstrap_resamples=2000, bootstrap_seed=7)
        m95 = compute_evaluation_metrics(scores, max_tiles, steps, **kwargs)
        m90 = compute_evaluation_metrics(scores, max_tiles, steps, confidence=0.90, **kwargs)
        z90 = NormalDist().inv_cdf(0.95)
        lo90, hi90 = wilson_interval(13, 20, z=z90)
        self.assertAlmostEqual(m90["winning_rate_ci_low"], lo90, places=8)
        self.assertAlmostEqual(m90["winning_rate_ci_high"], hi90, places=8)
        self.assertGreaterEqual(m90["winning_rate_ci_low"], m95["winning_rate_ci_low"])
        self.assertLessEqual(m90["winning_rate_ci_high"], m95["winning_rate_ci_high"])
        self.assertLess(
            m90["winning_rate_ci_high"] - m90["winning_rate_ci_low"],
            m95["winning_rate_ci_high"] - m95["winning_rate_ci_low"],
        )
        slo, shi = bootstrap_mean_ci(scores, n_resamples=2000, seed=7, confidence=0.90)
        self.assertAlmostEqual(m90["mean_total_score_ci_low"], slo, places=12)
        self.assertAlmostEqual(m90["mean_total_score_ci_high"], shi, places=12)
        self.assertIn("90%", m90["ci_method"]["winning_rate"])

    def test_single_evaluation_game(self):
        metrics = compute_evaluation_metrics(
            [123.0], [2048], [7], bootstrap_resamples=1000
        )
        self.assertEqual(metrics["eval_games"], 1)
        self.assertEqual(metrics["winning_rate"], 1.0)
        self.assertEqual(metrics["rate_2048"], 1.0)
        self.assertEqual(metrics["rate_4096"], 0.0)
        self.assertEqual(metrics["std_total_score"], 0.0)
        self.assertEqual(metrics["mean_total_score"], 123.0)
        self.assertEqual(metrics["mean_total_score_ci_low"], 123.0)
        self.assertEqual(metrics["mean_total_score_ci_high"], 123.0)
        lo, hi = wilson_interval(1, 1)
        self.assertAlmostEqual(metrics["winning_rate_ci_low"], lo, places=12)
        self.assertEqual(metrics["winning_rate_ci_high"], hi)
        self.assertEqual(metrics["max_tile"], 2048)
        self.assertEqual(metrics["mean_episode_steps"], 7.0)

    def test_all_zero_win_rate(self):
        metrics = compute_evaluation_metrics(
            [10.0, 20.0, 30.0],
            [512, 1024, 1024],
            [1, 2, 3],
            bootstrap_resamples=1000,
        )
        self.assertEqual(metrics["winning_rate"], 0.0)
        self.assertGreaterEqual(metrics["winning_rate_ci_low"], 0.0)
        self.assertLess(metrics["winning_rate_ci_low"], 1e-12)
        self.assertGreater(metrics["winning_rate_ci_high"], 0.0)
        self.assertTrue(all(metrics[f"rate_{t}"] == 0.0 for t in ACHIEVEMENT_TILES))
        self.assertEqual(metrics["max_tile"], 1024)

    def test_invalid_inputs_raise(self):
        scores, max_tiles, steps = _eval_data()
        with self.assertRaises(ValueError):
            compute_evaluation_metrics([], [], [], bootstrap_resamples=1000)
        with self.assertRaises(ValueError):
            compute_evaluation_metrics(scores, max_tiles[:-1], steps, bootstrap_resamples=1000)
        with self.assertRaises(ValueError):
            compute_evaluation_metrics(scores, max_tiles, steps[:-1], bootstrap_resamples=1000)
        with self.assertRaises(ValueError):
            compute_evaluation_metrics(
                scores, max_tiles, steps, reached_2048=[True] * 19, bootstrap_resamples=1000
            )


class TestCollectHardwareInfo(unittest.TestCase):
    def test_returns_metadata_dict(self):
        info = collect_hardware_info()
        self.assertIsInstance(info, dict)
        for key in (
            "platform",
            "system",
            "machine",
            "python_version",
            "python_executable",
            "cpu_name",
            "cpu_logical_cores",
            "total_memory_bytes",
            "nvidia_smi",
            "collected_at",
        ):
            self.assertIn(key, info)
        for key in ("platform", "system", "machine", "python_version", "python_executable"):
            self.assertIsInstance(info[key], str)
            self.assertTrue(info[key], msg=key)
        self.assertIsInstance(info["cpu_name"], str)
        self.assertTrue(info["cpu_name"])
        self.assertIsInstance(info["cpu_logical_cores"], int)
        self.assertGreaterEqual(info["cpu_logical_cores"], 1)
        if info["total_memory_bytes"] is not None:
            self.assertIsInstance(info["total_memory_bytes"], int)
            self.assertGreater(info["total_memory_bytes"], 0)
        self.assertIsInstance(info["nvidia_smi"], dict)
        self.assertIsInstance(info["collected_at"], str)
        # optional software metadata available in this project environment
        self.assertIn("numpy_version", info)
        self.assertIn("torch_version", info)
        self.assertIn("numba_version", info)
        if "cuda_available" in info:
            self.assertIsInstance(info["cuda_available"], bool)


if __name__ == "__main__":
    unittest.main()
