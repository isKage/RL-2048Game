"""Checkpoint roundtrip, save/resume consistency and training artifacts.

The core requirement: an interrupted run (stop_after_games=8) resumed from its
interval checkpoint must reproduce a fresh uninterrupted 16-game run exactly --
bitwise-equal V/U weights, the same SplitMix64 state and the same deterministic
history rows (wall-clock fields are allowed to differ).
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.stochastic_reward import config
from src.stochastic_reward.checkpoint import (
    CHECKPOINT_SCHEMA,
    load_checkpoint,
    read_metadata,
    save_checkpoint,
)
from src.stochastic_reward.trainer import (
    TRAIN_LOG_FIELDS,
    StochasticRewardTrainer,
    evaluate_checkpoint,
    read_json,
)

DETERMINISTIC_HISTORY_FIELDS = (
    "trained_games",
    "win_rate",
    "mean_score",
    "std_score",
    "median_score",
    "max_tile",
    "eval_games",
    "mean_moves",
    "eval_seed",
)

DETERMINISTIC_FINAL_FIELDS = (
    "num_games",
    "eval_seed",
    "win_rate",
    "wins",
    "mean_score",
    "std_score",
    "median_score",
    "min_score",
    "max_score",
    "max_tile",
    "mean_moves",
)


def small_config(method: str):
    """The 16-game shrink of one config used by the resume tests."""
    return replace(
        config.get_config(method),
        games=16,
        curve_eval_interval=4,
        curve_eval_games=2,
        eval_games=3,
        save_every=4,
        chunk_games=3,
    )


def _paths(root: Path, method: str) -> dict[str, Path]:
    return {
        "checkpoint_dir": root / "checkpoints" / method,
        "latest_dir": root / "latest",
        "train_log_dir": root / "train_logs",
        "eval_log_dir": root / "eval_logs",
    }


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _load_latest(root: Path, method: str) -> dict:
    return load_checkpoint(root / "latest" / config.LATEST_CHECKPOINT_NAMES[method])


class ResumeConsistencyTests(unittest.TestCase):
    """Interrupted run + resume == fresh uninterrupted run, for all 3 methods."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.runs: dict[str, dict] = {}
        for method in config.METHODS:
            cls.runs[method] = cls._run_method(method)

    @classmethod
    def _run_method(cls, method: str) -> dict:
        cfg = small_config(method)
        root_tmp = tempfile.TemporaryDirectory(prefix=f"sr_resume_{method}_")
        cls.addClassCleanup(root_tmp.cleanup)
        root = Path(root_tmp.name)
        paths = _paths(root, method)

        trainer = StochasticRewardTrainer(cfg, verbose=False, **paths)
        summary_stop = trainer.run(stop_after_games=8)
        files_after_stop = _files(root)
        log_stop = read_json(root / "train_logs" / f"{method}_train_log.json")
        stop_meta = read_metadata(root / "checkpoints" / method / "latest.npz")

        resumed_trainer = StochasticRewardTrainer(cfg, resume=True, verbose=False, **paths)
        summary_resumed = resumed_trainer.run()
        files_after_resume = _files(root)

        again_trainer = StochasticRewardTrainer(cfg, resume=True, verbose=False, **paths)
        summary_again = again_trainer.run()

        fresh_tmp = tempfile.TemporaryDirectory(prefix=f"sr_fresh_{method}_")
        cls.addClassCleanup(fresh_tmp.cleanup)
        root_fresh = Path(fresh_tmp.name)
        fresh_summary = StochasticRewardTrainer(
            cfg, verbose=False, **_paths(root_fresh, method)
        ).run()

        return {
            "cfg": cfg,
            "root": root,
            "root_fresh": root_fresh,
            "summary_stop": summary_stop,
            "summary_resumed": summary_resumed,
            "summary_again": summary_again,
            "summary_fresh": fresh_summary,
            "files_after_stop": files_after_stop,
            "files_after_resume": files_after_resume,
            "log_stop": log_stop,
            "stop_meta": stop_meta,
            "latest": _load_latest(root, method),
            "latest_fresh": _load_latest(root_fresh, method),
            "step4": load_checkpoint(root / "checkpoints" / method / "step_000004.npz"),
            "step8": load_checkpoint(root / "checkpoints" / method / "step_000008.npz"),
            "step16": load_checkpoint(root / "checkpoints" / method / "step_000016.npz"),
        }

    # -- interrupted state -------------------------------------------------
    def test_interrupted_run_reports_pause_state(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                summary = run["summary_stop"]
                self.assertFalse(summary["completed"])
                self.assertEqual(summary["trained_games"], 8)
                self.assertFalse(summary["resumed"])
                self.assertIsNone(summary["final_eval"])
                self.assertEqual([row["trained_games"] for row in summary["history"]], [4, 8])
                self.assertEqual(run["stop_meta"]["status"], "running")
                self.assertEqual(run["stop_meta"]["trained_games"], 8)

    def test_interval_checkpoints_written_at_save_boundaries(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                files = run["files_after_stop"]
                self.assertIn(f"checkpoints/{method}/step_000004.npz", files)
                self.assertIn(f"checkpoints/{method}/step_000008.npz", files)
                self.assertIn(f"checkpoints/{method}/latest.npz", files)
                self.assertNotIn(f"checkpoints/{method}/step_000016.npz", files)
                self.assertNotIn(f"latest/{config.LATEST_CHECKPOINT_NAMES[method]}", files)

    def test_resume_matches_fresh_run_bitwise(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                fresh = run["summary_fresh"]
                resumed = run["summary_resumed"]
                self.assertTrue(resumed["completed"])
                self.assertEqual(resumed["trained_games"], 16)
                self.assertTrue(resumed["resumed"])
                self.assertEqual(fresh["trained_games"], 16)
                # weights: bitwise equality with the uninterrupted run
                fresh_data = load_checkpoint(
                    run["root_fresh"] / "latest" / config.LATEST_CHECKPOINT_NAMES[method]
                )
                resumed_data = load_checkpoint(
                    run["root"] / "latest" / config.LATEST_CHECKPOINT_NAMES[method]
                )
                for key in ("weights", "v_weights", "u_weights"):
                    self.assertEqual(
                        fresh_data[key] is None, resumed_data[key] is None, key
                    )
                    if fresh_data[key] is not None:
                        self.assertTrue(
                            np.array_equal(fresh_data[key], resumed_data[key]),
                            f"{method}: {key} differ between fresh and resumed run",
                        )
                # history rows
                self.assertEqual(len(resumed["history"]), len(fresh["history"]))
                for got, want in zip(resumed["history"], fresh["history"]):
                    for field in DETERMINISTIC_HISTORY_FIELDS:
                        self.assertEqual(got[field], want[field], f"{method}: {field}")
                # final evaluation
                for field in DETERMINISTIC_FINAL_FIELDS:
                    self.assertEqual(
                        resumed["final_eval"][field], fresh["final_eval"][field],
                        f"{method}: final {field}",
                    )
                self.assertEqual(
                    resumed["final_eval"]["max_tile_distribution"],
                    fresh["final_eval"]["max_tile_distribution"],
                )

    def test_resume_again_is_idempotent_and_already_complete(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                again = run["summary_again"]
                self.assertTrue(again["already_complete"])
                self.assertTrue(again["completed"])
                self.assertEqual(again["trained_games"], 16)
                fresh = run["summary_fresh"]
                for field in DETERMINISTIC_FINAL_FIELDS:
                    self.assertEqual(again["final_eval"][field], fresh["final_eval"][field])
                self.assertEqual([r["trained_games"] for r in again["history"]],
                                 [r["trained_games"] for r in fresh["history"]])

    def test_final_artifacts_and_metadata(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                root = run["root"]
                files = run["files_after_resume"]
                self.assertIn(f"checkpoints/{method}/step_000016.npz", files)
                self.assertIn(f"latest/{config.LATEST_CHECKPOINT_NAMES[method]}", files)
                self.assertIn(f"train_logs/{method}_train_log.json", files)
                self.assertIn(f"train_logs/{method}_train_log.csv", files)
                self.assertIn(f"eval_logs/{method}_final_eval.json", files)

                meta = read_metadata(root / "latest" / config.LATEST_CHECKPOINT_NAMES[method])
                self.assertEqual(meta["schema"], CHECKPOINT_SCHEMA)
                self.assertEqual(meta["method"], method)
                self.assertEqual(meta["trained_games"], 16)
                self.assertEqual(meta["status"], "completed")
                self.assertEqual(meta["games"], 16)
                self.assertEqual(meta["config"]["method"], method)
                self.assertIn("rng_state", meta)
                self.assertEqual(len(meta["history"]), 4)

                latest = _load_latest(root, method)
                self.assertEqual(latest["schema"], CHECKPOINT_SCHEMA)
                self.assertEqual(latest["method"], method)
                self.assertEqual(latest["tuple_cells"].shape, (17, 4))
                if method == "pbrs_td_afterstate":
                    self.assertEqual(latest["weights"].shape, (17, 50625))
                    self.assertIsNone(latest["v_weights"])
                else:
                    self.assertEqual(latest["v_weights"].shape, (17, 50625))
                    self.assertEqual(latest["u_weights"].shape, (17, 50625))
                    self.assertIsNone(latest["weights"])

                log = read_json(root / "train_logs" / f"{method}_train_log.json")
                self.assertTrue(log["completed"])
                self.assertEqual(log["trained_games"], 16)
                self.assertEqual(len(log["history"]), 4)
                self.assertEqual(set(log["history"][0]), set(TRAIN_LOG_FIELDS))
                csv_text = (root / "train_logs" / f"{method}_train_log.csv").read_text()
                self.assertIn("trained_games", csv_text.splitlines()[0])
                self.assertEqual(len(csv_text.strip().splitlines()), 5)

                final = read_json(root / "eval_logs" / f"{method}_final_eval.json")
                self.assertEqual(final["num_games"], 3)
                self.assertEqual(final["eval_seed"], run["cfg"].eval_seed)
                self.assertEqual(final["trained_games"], 16)

    def test_evaluate_checkpoint_matches_final_eval(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                path = run["root"] / "latest" / config.LATEST_CHECKPOINT_NAMES[method]
                metrics = evaluate_checkpoint(path)
                final = run["summary_fresh"]["final_eval"]
                for field in ("num_games", "win_rate", "wins", "mean_score", "std_score",
                              "median_score", "max_tile", "mean_moves"):
                    self.assertEqual(metrics[field], final[field], f"{method}: {field}")
                self.assertEqual(metrics["method"], method)
                self.assertEqual(metrics["trained_games"], 16)

    def test_resume_rejects_mismatched_hyperparameters(self) -> None:
        cases = {
            "pbrs_td_afterstate": {"beta": 0.5},
            "pbrs_coupled_dual": {"w_diff": 1.0},
            "asym_coupled_dual": {"lambda_neg": 0.5},
        }
        for method, change in cases.items():
            run = self.runs[method]
            cfg = replace(run["cfg"], **change)
            trainer = StochasticRewardTrainer(
                cfg, resume=True, verbose=False, **_paths(run["root"], method)
            )
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    trainer.run()

    def test_resume_from_curve_eval_point_without_step_file(self) -> None:
        # curve_eval_interval=2 < save_every=6: latest.npz is written at every
        # evaluation point, so a run paused at trained=2 can resume exactly even
        # though no step_000002.npz interval checkpoint exists.
        cfg = replace(
            config.get_config("asym_coupled_dual"),
            games=8,
            curve_eval_interval=2,
            curve_eval_games=2,
            eval_games=2,
            save_every=6,
            chunk_games=2,
        )
        tmp_resume = tempfile.TemporaryDirectory(prefix="sr_evalpoint_resume_")
        tmp_fresh = tempfile.TemporaryDirectory(prefix="sr_evalpoint_fresh_")
        self.addCleanup(tmp_resume.cleanup)
        self.addCleanup(tmp_fresh.cleanup)
        root_resume = Path(tmp_resume.name)
        root_fresh = Path(tmp_fresh.name)

        trainer = StochasticRewardTrainer(
            cfg, verbose=False, **_paths(root_resume, "asym_coupled_dual")
        )
        stopped = trainer.run(stop_after_games=2)
        self.assertEqual(stopped["trained_games"], 2)
        self.assertFalse(
            (root_resume / "checkpoints" / "asym_coupled_dual" / "step_000002.npz").exists()
        )
        self.assertTrue(
            (root_resume / "checkpoints" / "asym_coupled_dual" / "latest.npz").exists()
        )
        resumed = StochasticRewardTrainer(
            cfg, resume=True, verbose=False, **_paths(root_resume, "asym_coupled_dual")
        ).run()
        fresh = StochasticRewardTrainer(
            cfg, verbose=False, **_paths(root_fresh, "asym_coupled_dual")
        ).run()
        for field in DETERMINISTIC_FINAL_FIELDS:
            self.assertEqual(resumed["final_eval"][field], fresh["final_eval"][field], field)
        self.assertEqual(
            [r["trained_games"] for r in resumed["history"]],
            [r["trained_games"] for r in fresh["history"]],
        )
        resumed_ckpt = load_checkpoint(
            root_resume / "latest" / config.LATEST_CHECKPOINT_NAMES["asym_coupled_dual"]
        )
        fresh_ckpt = load_checkpoint(
            root_fresh / "latest" / config.LATEST_CHECKPOINT_NAMES["asym_coupled_dual"]
        )
        self.assertTrue(np.array_equal(resumed_ckpt["v_weights"], fresh_ckpt["v_weights"]))
        self.assertTrue(np.array_equal(resumed_ckpt["u_weights"], fresh_ckpt["u_weights"]))


class CheckpointRoundtripTests(unittest.TestCase):
    def test_save_load_roundtrip_single_and_dual(self) -> None:
        cfg1 = config.get_config("pbrs_td_afterstate")
        cfg2 = config.get_config("pbrs_coupled_dual")
        rng = np.random.default_rng(3)
        w = rng.normal(0.0, 0.1, cfg1.total_weights)
        v = rng.normal(0.0, 0.1, cfg2.total_weights)
        u = rng.normal(0.0, 0.1, cfg2.total_weights)
        with tempfile.TemporaryDirectory(prefix="sr_ckpt_roundtrip_") as tmp:
            p1 = Path(tmp) / "one.npz"
            save_checkpoint(
                p1, "pbrs_td_afterstate", weights=w,
                metadata={"schema": CHECKPOINT_SCHEMA, "method": "pbrs_td_afterstate", "x": 1},
                tuple_cells=np.asarray(cfg1.tuple_cells),
            )
            loaded = load_checkpoint(p1)
            self.assertEqual(loaded["method"], "pbrs_td_afterstate")
            self.assertTrue(np.array_equal(loaded["weights"], w.reshape(17, 50625)))
            self.assertEqual(loaded["metadata"]["x"], 1)

            p2 = Path(tmp) / "dual.npz"
            save_checkpoint(
                p2, "pbrs_coupled_dual", v_weights=v, u_weights=u,
                metadata={"schema": CHECKPOINT_SCHEMA, "method": "pbrs_coupled_dual"},
                tuple_cells=np.asarray(cfg2.tuple_cells),
            )
            loaded2 = load_checkpoint(p2)
            self.assertTrue(np.array_equal(loaded2["v_weights"], v.reshape(17, 50625)))
            self.assertTrue(np.array_equal(loaded2["u_weights"], u.reshape(17, 50625)))
            self.assertIsNone(loaded2["weights"])

    def test_load_rejects_wrong_schema_or_method(self) -> None:
        cfg = config.get_config("pbrs_td_afterstate")
        with tempfile.TemporaryDirectory(prefix="sr_ckpt_bad_") as tmp:
            p = Path(tmp) / "bad.npz"
            save_checkpoint(
                p, "pbrs_td_afterstate", weights=np.zeros(cfg.total_weights),
                metadata={"schema": "wrong", "method": "pbrs_td_afterstate"},
                tuple_cells=np.asarray(cfg.tuple_cells),
            )
            with self.assertRaises(ValueError):
                load_checkpoint(p)
            p2 = Path(tmp) / "bad2.npz"
            save_checkpoint(
                p2, "pbrs_td_afterstate", weights=np.zeros(cfg.total_weights),
                metadata={"schema": CHECKPOINT_SCHEMA, "method": "nope"},
                tuple_cells=np.asarray(cfg.tuple_cells),
            )
            with self.assertRaises(ValueError):
                load_checkpoint(p2)


if __name__ == "__main__":
    unittest.main()
