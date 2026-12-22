"""Checkpoint roundtrip, save/resume consistency and training artifact tests.

The core requirement: an interrupted run (stop_after_games=8) resumed from its
interval checkpoint must reproduce a fresh uninterrupted 16-game run exactly --
bitwise-equal V/U weights, the same SplitMix64 state and the same deterministic
history rows (the wall-clock fields are allowed to differ).
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.post_decision import config
from src.post_decision.checkpoint import (
    CHECKPOINT_SCHEMA,
    load_checkpoint,
    read_metadata,
    save_checkpoint,
)
from src.post_decision.trainer import (
    PostDecisionTrainer,
    TRAIN_LOG_FIELDS,
    evaluate_checkpoint,
    evaluate_weights,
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
    """Interrupted run + resume == fresh uninterrupted run, for both methods."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.runs: dict[str, dict] = {}
        for method in config.METHODS:
            cls.runs[method] = cls._run_method(method)

    @classmethod
    def _run_method(cls, method: str) -> dict:
        cfg = small_config(method)

        root_tmp = tempfile.TemporaryDirectory(prefix=f"pd_resume_{method}_")
        cls.addClassCleanup(root_tmp.cleanup)
        root = Path(root_tmp.name)
        paths = _paths(root, method)

        trainer = PostDecisionTrainer(cfg, verbose=False, **paths)
        summary_stop = trainer.run(stop_after_games=8)
        files_after_stop = _files(root)
        log_stop = read_json(root / "train_logs" / f"{method}_train_log.json")
        stop_meta = read_metadata(root / "checkpoints" / method / "latest.npz")

        resumed_trainer = PostDecisionTrainer(cfg, resume=True, verbose=False, **paths)
        summary_resumed = resumed_trainer.run()
        files_after_resume = _files(root)

        again_trainer = PostDecisionTrainer(cfg, resume=True, verbose=False, **paths)
        summary_again = again_trainer.run()

        fresh_tmp = tempfile.TemporaryDirectory(prefix=f"pd_fresh_{method}_")
        cls.addClassCleanup(fresh_tmp.cleanup)
        root_fresh = Path(fresh_tmp.name)
        fresh_summary = PostDecisionTrainer(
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
            "step4": load_checkpoint(root / "checkpoints" / method / "step_00004.npz"),
            "step8": load_checkpoint(root / "checkpoints" / method / "step_00008.npz"),
            "step16": load_checkpoint(root / "checkpoints" / method / "step_00016.npz"),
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

    def test_interrupted_run_writes_interval_checkpoints_only(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                files = set(run["files_after_stop"])
                self.assertIn(f"checkpoints/{method}/step_00004.npz", files)
                self.assertIn(f"checkpoints/{method}/step_00008.npz", files)
                self.assertIn(f"checkpoints/{method}/latest.npz", files)
                self.assertNotIn(f"checkpoints/{method}/step_00012.npz", files)
                self.assertNotIn(f"checkpoints/{method}/step_00016.npz", files)
                self.assertNotIn(f"latest/{config.LATEST_CHECKPOINT_NAMES[method]}", files)
                self.assertNotIn(f"eval_logs/{method}_final_eval.json", files)
                self.assertIn(f"train_logs/{method}_train_log.json", files)
                self.assertIn(f"train_logs/{method}_train_log.csv", files)
                log = run["log_stop"]
                self.assertFalse(log["completed"])
                self.assertEqual(log["trained_games"], 8)
                self.assertEqual(len(log["history"]), 2)
                self.assertIsNone(log["final_eval"])
                meta = run["stop_meta"]
                self.assertEqual(meta["trained_games"], 8)
                self.assertEqual(meta["status"], "running")
                self.assertEqual(len(meta["history"]), 2)
                self.assertNotIn("final_eval", meta)

    # -- resumed state -----------------------------------------------------
    def test_resumed_run_completes_from_eight_to_sixteen(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                summary = run["summary_resumed"]
                self.assertTrue(summary["completed"])
                self.assertTrue(summary["resumed"])
                self.assertEqual(summary["trained_games"], 16)
                self.assertEqual(
                    [row["trained_games"] for row in summary["history"]], [4, 8, 12, 16]
                )
                self.assertIsNotNone(summary["final_eval"])
                self.assertEqual(summary["final_eval"]["eval_kind"], "final")
                self.assertEqual(summary["final_eval"]["num_games"], 3)

    def test_resumed_and_fresh_final_weights_are_bitwise_equal(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                resumed = run["latest"]
                fresh = run["latest_fresh"]
                if method == "td_afterstate":
                    self.assertIsNotNone(resumed["weights"])
                    self.assertIsNone(resumed["v_weights"])
                    self.assertTrue(np.array_equal(resumed["weights"], fresh["weights"]))
                else:
                    self.assertIsNotNone(resumed["v_weights"])
                    self.assertIsNotNone(resumed["u_weights"])
                    self.assertTrue(np.array_equal(resumed["v_weights"], fresh["v_weights"]))
                    self.assertTrue(np.array_equal(resumed["u_weights"], fresh["u_weights"]))
                    # the two tables must be different learned objects
                    self.assertFalse(np.array_equal(resumed["v_weights"], resumed["u_weights"]))
                self.assertEqual(
                    run["step16"]["metadata"]["rng_state"],
                    run["latest_fresh"]["metadata"]["rng_state"],
                )

    def test_resumed_and_fresh_rng_state_and_history_match(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                resumed = run["summary_resumed"]
                fresh = run["summary_fresh"]
                self.assertEqual(
                    run["latest"]["metadata"]["rng_state"],
                    run["latest_fresh"]["metadata"]["rng_state"],
                )
                self.assertEqual(len(resumed["history"]), len(fresh["history"]))
                self.assertEqual(len(resumed["history"]), 4)
                for got, want in zip(resumed["history"], fresh["history"]):
                    for field in DETERMINISTIC_HISTORY_FIELDS:
                        self.assertEqual(got[field], want[field], msg=f"{field}: {got} != {want}")
                for field in DETERMINISTIC_FINAL_FIELDS:
                    self.assertEqual(
                        resumed["final_eval"][field],
                        fresh["final_eval"][field],
                        msg=f"final_eval.{field}",
                    )

    def test_resumed_and_fresh_intermediate_history_match(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                fresh = run["summary_fresh"]
                for row_index in range(3):
                    for field in DETERMINISTIC_HISTORY_FIELDS:
                        self.assertEqual(
                            run["summary_resumed"]["history"][row_index][field],
                            fresh["history"][row_index][field],
                            msg=f"row {row_index}.{field}",
                        )

    # -- artifacts after completion ----------------------------------------
    def test_artifacts_after_completion(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                files = set(run["files_after_resume"])
                expected = {
                    f"checkpoints/{method}/step_00004.npz",
                    f"checkpoints/{method}/step_00008.npz",
                    f"checkpoints/{method}/step_00012.npz",
                    f"checkpoints/{method}/step_00016.npz",
                    f"checkpoints/{method}/latest.npz",
                    f"latest/{config.LATEST_CHECKPOINT_NAMES[method]}",
                    f"train_logs/{method}_train_log.json",
                    f"train_logs/{method}_train_log.csv",
                    f"eval_logs/{method}_final_eval.json",
                }
                self.assertEqual(files, expected)
                self.assertTrue(run["root"].joinpath(f"checkpoints/{method}/latest.npz").exists())

    def test_train_log_json_and_csv_after_completion(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                root = run["root"]
                log = read_json(root / "train_logs" / f"{method}_train_log.json")
                self.assertTrue(log["completed"])
                self.assertEqual(log["trained_games"], 16)
                self.assertEqual(len(log["history"]), 4)
                self.assertIsNotNone(log["final_eval"])
                self.assertEqual(log["method"], method)
                self.assertEqual(log["config"], run["cfg"].to_dict())
                for key in ("cpu_time_seconds", "wall_time_seconds", "eval_time_seconds"):
                    self.assertIn(key, log["timing"])
                with open(root / "train_logs" / f"{method}_train_log.csv", newline="") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames, TRAIN_LOG_FIELDS)
                    rows = list(reader)
                self.assertEqual(len(rows), 4)
                self.assertEqual([int(row["trained_games"]) for row in rows], [4, 8, 12, 16])
                for row, hist in zip(rows, log["history"]):
                    self.assertEqual(float(row["mean_score"]), hist["mean_score"])
                    self.assertEqual(int(row["max_tile"]), hist["max_tile"])
                    self.assertEqual(int(row["eval_games"]), hist["eval_games"])
                    self.assertEqual(int(row["eval_seed"]), hist["eval_seed"])

    def test_final_eval_json_after_completion(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                cfg = run["cfg"]
                path = run["root"] / "eval_logs" / f"{method}_final_eval.json"
                self.assertTrue(path.exists())
                payload = read_json(path)
                self.assertEqual(payload["method"], method)
                self.assertEqual(payload["eval_kind"], "final")
                self.assertEqual(payload["trained_games"], 16)
                self.assertEqual(payload["num_games"], cfg.eval_games)
                self.assertEqual(payload["eval_seed"], cfg.eval_seed)
                expected_latest = run["root"] / "latest" / config.LATEST_CHECKPOINT_NAMES[method]
                self.assertEqual(payload["checkpoint_latest"], str(expected_latest))
                self.assertEqual(payload["eval_games"], cfg.eval_games)
                self.assertEqual(sum(d["count"] for d in payload["max_tile_distribution"]), cfg.eval_games)
                self.assertAlmostEqual(sum(d["fraction"] for d in payload["max_tile_distribution"]), 1.0)
                for key in ("win_rate", "mean_score", "std_score", "median_score", "max_tile", "mean_moves"):
                    self.assertEqual(payload[key], run["summary_resumed"]["final_eval"][key])

    # -- checkpoint metadata and roundtrip --------------------------------
    def test_trained_checkpoint_shapes_and_tuple_cells(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                cfg = run["cfg"]
                data = run["latest"]
                self.assertEqual(data["schema"], CHECKPOINT_SCHEMA)
                self.assertEqual(data["method"], method)
                np.testing.assert_array_equal(data["tuple_cells"], np.asarray(cfg.tuple_cells, dtype=np.int64))
                if method == "td_afterstate":
                    self.assertEqual(data["weights"].shape, (17, 50625))
                    self.assertIsNone(data["v_weights"])
                    self.assertIsNone(data["u_weights"])
                else:
                    self.assertEqual(data["v_weights"].shape, (17, 50625))
                    self.assertEqual(data["u_weights"].shape, (17, 50625))
                    self.assertIsNone(data["weights"])
                meta = data["metadata"]
                self.assertEqual(meta["schema"], CHECKPOINT_SCHEMA)
                self.assertEqual(meta["method"], method)
                self.assertEqual(meta["trained_games"], 16)
                self.assertEqual(meta["status"], "completed")
                self.assertEqual(meta["games"], cfg.games)
                self.assertEqual(meta["eval_games"], cfg.eval_games)
                self.assertEqual(meta["curve_eval_interval"], cfg.curve_eval_interval)
                self.assertEqual(meta["curve_eval_games"], cfg.curve_eval_games)
                self.assertEqual(meta["train_seed"], cfg.train_seed)
                self.assertEqual(meta["eval_seed"], cfg.eval_seed)
                self.assertEqual(meta["curve_eval_seed"], cfg.curve_eval_seed)
                self.assertEqual(meta["alpha"], cfg.alpha)
                self.assertEqual(meta["alpha_v"], cfg.effective_alpha_v)
                self.assertEqual(meta["alpha_u"], cfg.effective_alpha_u)
                self.assertEqual(meta["config"], cfg.to_dict())
                self.assertEqual(len(meta["history"]), 4)
                self.assertEqual(meta["history"][-1]["trained_games"], 16)
                self.assertIn("final_eval", meta)
                self.assertEqual(meta["final_eval"]["eval_kind"], "final")
                self.assertIsInstance(meta["rng_state"], str)
                int(meta["rng_state"])  # decimal uint64 string
                latest_path = run["root"] / "latest" / config.LATEST_CHECKPOINT_NAMES[method]
                self.assertEqual(read_metadata(latest_path)["trained_games"], 16)

    def test_step_checkpoint_metadata_status_and_contents(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                self.assertEqual(run["step4"]["metadata"]["trained_games"], 4)
                self.assertEqual(run["step4"]["metadata"]["status"], "running")
                self.assertEqual(len(run["step4"]["metadata"]["history"]), 1)
                self.assertNotIn("final_eval", run["step4"]["metadata"])
                self.assertEqual(run["step8"]["metadata"]["trained_games"], 8)
                self.assertEqual(run["step8"]["metadata"]["status"], "running")
                self.assertEqual(len(run["step8"]["metadata"]["history"]), 2)
                self.assertEqual(run["step16"]["metadata"]["trained_games"], 16)
                self.assertEqual(run["step16"]["metadata"]["status"], "completed")
                self.assertEqual(len(run["step16"]["metadata"]["history"]), 4)
                # step_00016, latest.npz and the latest-model file carry the same weights
                latest = run["latest"]
                step16 = run["step16"]
                if method == "td_afterstate":
                    self.assertTrue(np.array_equal(step16["weights"], latest["weights"]))
                else:
                    self.assertTrue(np.array_equal(step16["v_weights"], latest["v_weights"]))
                    self.assertTrue(np.array_equal(step16["u_weights"], latest["u_weights"]))
                resume_meta = read_metadata(run["root"] / "checkpoints" / method / "latest.npz")
                self.assertEqual(resume_meta["trained_games"], 16)
                self.assertEqual(resume_meta["status"], "completed")
                self.assertEqual(resume_meta["rng_state"], latest["metadata"]["rng_state"])

    def test_already_complete_resume_is_idempotent(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                summary = run["summary_again"]
                self.assertTrue(summary["completed"])
                self.assertTrue(summary["already_complete"])
                self.assertTrue(summary["resumed"])
                self.assertEqual(summary["trained_games"], 16)
                self.assertEqual(summary["final_eval"]["win_rate"], run["summary_resumed"]["final_eval"]["win_rate"])
                again = _load_latest(run["root"], method)
                if method == "td_afterstate":
                    self.assertTrue(np.array_equal(again["weights"], run["latest"]["weights"]))
                else:
                    self.assertTrue(np.array_equal(again["v_weights"], run["latest"]["v_weights"]))
                    self.assertTrue(np.array_equal(again["u_weights"], run["latest"]["u_weights"]))

    def test_evaluate_weights_and_checkpoint_on_trained_checkpoint(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                cfg = run["cfg"]
                data = run["latest"]
                u_flat = (
                    data["weights"] if method == "td_afterstate" else data["u_weights"]
                ).ravel()
                metrics = evaluate_weights(method, u_flat, 2, 12345, cfg)
                self.assertEqual(metrics["num_games"], 2)
                self.assertEqual(metrics["eval_seed"], 12345)
                self.assertEqual(sum(d["count"] for d in metrics["max_tile_distribution"]), 2)
                self.assertGreaterEqual(metrics["mean_score"], 0.0)
                path = run["root"] / "latest" / config.LATEST_CHECKPOINT_NAMES[method]
                again = evaluate_checkpoint(path, num_games=2, seed=12345)
                self.assertEqual(again["method"], method)
                self.assertEqual(again["trained_games"], 16)
                for key in ("win_rate", "mean_score", "std_score", "median_score", "max_tile", "mean_moves"):
                    self.assertEqual(again[key], metrics[key])

    def test_resume_validation_rejects_mismatched_train_seed(self) -> None:
        for method, run in self.runs.items():
            with self.subTest(method=method):
                with tempfile.TemporaryDirectory(prefix="pd_bad_resume_") as td:
                    root = Path(td)
                    shutil.copyfile(
                        run["root"] / "checkpoints" / method / "latest.npz",
                        root / "latest.npz",
                    )
                    bad_cfg = replace(run["cfg"], train_seed=run["cfg"].train_seed + 1)
                    trainer = PostDecisionTrainer(
                        bad_cfg,
                        resume=True,
                        verbose=False,
                        checkpoint_dir=root,
                        latest_dir=root / "latest",
                        train_log_dir=root / "logs",
                        eval_log_dir=root / "eval",
                    )
                    with self.assertRaisesRegex(ValueError, "train_seed"):
                        trainer.run()


class CheckpointRoundtripTests(unittest.TestCase):
    """save_checkpoint/load_checkpoint roundtrip for both checkpoint flavours."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg_after = config.get_config("td_afterstate")
        cls.cfg_coupled = config.get_config("td_coupled_dual")
        cls.tuple_cells = np.asarray(cls.cfg_after.tuple_cells, dtype=np.int64)
        cls.tmp = tempfile.TemporaryDirectory(prefix="pd_ckpt_roundtrip_")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        rng = np.random.default_rng(2024)
        cls.after_weights = rng.normal(0.0, 0.25, (17, 50625))
        cls.v_weights = rng.normal(0.0, 0.25, (17, 50625))
        cls.u_weights = rng.normal(0.0, 0.25, (17, 50625))

    def test_afterstate_checkpoint_roundtrip(self) -> None:
        path = self.root / "afterstate.npz"
        metadata = {"schema": CHECKPOINT_SCHEMA, "method": "td_afterstate", "trained_games": 7}
        save_checkpoint(
            path, "td_afterstate", weights=self.after_weights,
            metadata=metadata, tuple_cells=self.tuple_cells,
        )
        data = load_checkpoint(path)
        self.assertEqual(data["schema"], CHECKPOINT_SCHEMA)
        self.assertEqual(data["method"], "td_afterstate")
        self.assertTrue(np.array_equal(data["weights"], self.after_weights))
        self.assertIsNone(data["v_weights"])
        self.assertIsNone(data["u_weights"])
        np.testing.assert_array_equal(data["tuple_cells"], self.tuple_cells)
        self.assertEqual(data["metadata"], metadata)
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(
                set(archive.files),
                {"weights", "tuple_cells", "num_tuples", "tuple_length", "num_values", "metadata"},
            )
            self.assertEqual(int(archive["num_tuples"]), 17)
            self.assertEqual(int(archive["tuple_length"]), 4)
            self.assertEqual(int(archive["num_values"]), 15)

    def test_coupled_dual_checkpoint_roundtrip(self) -> None:
        path = self.root / "coupled.npz"
        metadata = {"schema": CHECKPOINT_SCHEMA, "method": "td_coupled_dual", "trained_games": 9}
        save_checkpoint(
            path, "td_coupled_dual", v_weights=self.v_weights, u_weights=self.u_weights,
            metadata=metadata, tuple_cells=self.tuple_cells,
        )
        data = load_checkpoint(path)
        self.assertEqual(data["schema"], CHECKPOINT_SCHEMA)
        self.assertEqual(data["method"], "td_coupled_dual")
        self.assertIsNone(data["weights"])
        self.assertTrue(np.array_equal(data["v_weights"], self.v_weights))
        self.assertTrue(np.array_equal(data["u_weights"], self.u_weights))
        np.testing.assert_array_equal(data["tuple_cells"], self.tuple_cells)
        self.assertEqual(data["metadata"], metadata)
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(
                set(archive.files),
                {"v_weights", "u_weights", "tuple_cells", "num_tuples", "tuple_length", "num_values", "metadata"},
            )

    def test_checkpoint_accepts_flat_weights(self) -> None:
        path = self.root / "flat_coupled.npz"
        save_checkpoint(
            path, "td_coupled_dual",
            v_weights=self.v_weights.ravel(), u_weights=self.u_weights.ravel(),
            metadata={"schema": CHECKPOINT_SCHEMA, "method": "td_coupled_dual"},
        )  # tuple_cells defaults to the config topology
        data = load_checkpoint(path)
        self.assertEqual(data["v_weights"].shape, (17, 50625))
        self.assertEqual(data["u_weights"].shape, (17, 50625))
        self.assertTrue(np.array_equal(data["v_weights"], self.v_weights))
        self.assertTrue(np.array_equal(data["u_weights"], self.u_weights))
        np.testing.assert_array_equal(
            data["tuple_cells"], np.asarray(self.cfg_coupled.tuple_cells, dtype=np.int64)
        )

    def test_load_checkpoint_rejects_bad_schema(self) -> None:
        path = self.root / "bad_schema.npz"
        metadata = np.array(json.dumps({"schema": "other", "method": "td_afterstate"}))
        np.savez(path, weights=self.after_weights, tuple_cells=self.tuple_cells, metadata=metadata)
        with self.assertRaises(ValueError):
            load_checkpoint(path)

    def test_load_checkpoint_rejects_missing_metadata(self) -> None:
        path = self.root / "no_metadata.npz"
        np.savez(path, weights=self.after_weights)
        with self.assertRaises(ValueError):
            load_checkpoint(path)

    def test_save_checkpoint_rejects_unknown_method(self) -> None:
        with self.assertRaises(ValueError):
            save_checkpoint(self.root / "unknown.npz", "no_such_method", weights=self.after_weights)




class ScheduleAndValidationTests(unittest.TestCase):
    """save_every drives interval checkpoints; resume validation covers the schedule."""

    def test_save_every_writes_checkpoints_between_evaluation_points(self) -> None:
        for method in config.METHODS:
            with self.subTest(method=method):
                cfg = replace(
                    config.get_config(method),
                    games=8,
                    curve_eval_interval=4,
                    curve_eval_games=2,
                    eval_games=2,
                    save_every=2,
                    chunk_games=2,
                )
                with tempfile.TemporaryDirectory(prefix="pd_save_every_") as td:
                    root = Path(td)
                    paths = _paths(root, method)
                    summary = PostDecisionTrainer(cfg, verbose=False, **paths).run()
                    self.assertTrue(summary["completed"])
                    files = _files(root)
                    for n in (2, 4, 6, 8):
                        self.assertIn(f"checkpoints/{method}/step_{n:05d}.npz", files)
                    self.assertEqual(
                        [row["trained_games"] for row in summary["history"]], [4, 8]
                    )

    def test_resume_validation_rejects_changed_schedule(self) -> None:
        cfg = small_config("td_afterstate")
        with tempfile.TemporaryDirectory(prefix="pd_bad_sched_") as td:
            root = Path(td)
            paths = _paths(root, "td_afterstate")
            PostDecisionTrainer(cfg, verbose=False, **paths).run(stop_after_games=8)
            bad = replace(cfg, curve_eval_interval=8)
            trainer = PostDecisionTrainer(bad, resume=True, verbose=False, **paths)
            with self.assertRaisesRegex(ValueError, "curve_eval_interval"):
                trainer.run()


if __name__ == "__main__":
    unittest.main()
