"""Shared formal-training loop for the two Deep RL methods.

Both methods run **one** training run of exactly 500,000 completed games with a
1,000-game greedy evaluation at games 0, 10k, ..., 500k.  This base class owns:

* the boundary-exact training loop (normal lock-step rounds + a short drain to
  land at exact multiples of 10k and exactly 500,000);
* the epoch-independent greedy evaluation + progress / episode logging;
* atomic resume checkpoints (``cache/latest.pt`` every 10k, ``cache/episode_XXXXXX.pt``
  every 50k), resume with exact restore of model / optimizer / RNG / buffers;
* timing (train vs evaluation), hardware metadata and ``run_summary.json``.

Subclasses implement the algorithm-specific pieces: model / optimizer / train
step / rollout / buffer construction, the per-round buffer + update logic, and
the checkpoint state of their buffers.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..checkpoint import atomic_write_json, load_checkpoint, restore_torch_rng, save_checkpoint
from ..config_io import resolve_paths
from ..evaluation import (
    EVALUATION_EPISODE_COLUMNS,
    GreedyEvaluator,
    build_evaluation_seeds,
    evaluation_episode_rows,
    evaluation_seeds_csv_text,
    metrics_from_result,
    seed_list_sha256,
)
from ..metrics import collect_hardware_info
from ..torch_engine import configure_torch, load_optimizer_state_dict_inplace
from .common import (
    EPISODE_COLUMNS,
    PROGRESS_COLUMNS,
    TimingStats,
    append_csv_rows,
    config_fingerprint,
    ensure_csv_truncated,
    resolved_config_document,
    write_csv_rows,
    write_resolved_config,
)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class DeepRLTrainerBase:
    """Template for the two formal 500k-game trainings."""

    method: str = ""
    algorithm: str = ""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        config_path: str | None = None,
        device: str = "cuda",
        use_graph: bool = True,
        resume: bool = False,
        quiet: bool = False,
    ) -> None:
        self.cfg = cfg
        self.paths = resolve_paths(cfg)
        self.config_path = config_path or cfg.get("_meta", {}).get("config_path", "")
        self.device = torch.device(device)
        self.use_graph = bool(use_graph) and self.device.type == "cuda"
        self.quiet = bool(quiet)
        self.resume_requested = bool(resume)

        exp = cfg["experiment"]
        env = cfg["environment"]
        train = cfg["training"]
        runtime = cfg.get("runtime", {})
        self.total_games = int(exp["training_games"])
        self.eval_games = int(exp["eval_games"])
        self.eval_interval = int(exp["eval_interval_games"])
        self.checkpoint_interval = int(exp["checkpoint_interval_games"])
        self.latest_interval = int(exp.get("latest_checkpoint_interval_games", self.eval_interval))
        self.train_seed = int(exp["train_seed"])
        self.eval_seed_base = int(exp["eval_seed_base"])
        self.gamma = float(env["gamma"])
        self.num_workers = int(train["generator_workers"])
        self.games_per_worker = int(train["games_per_worker"])
        self.games = self.num_workers * self.games_per_worker
        self.batch_size = int(train["batch_size"])
        self.bootstrap_resamples = int(exp.get("bootstrap_resamples", 10000))
        self.bootstrap_seed = int(exp.get("bootstrap_seed", 20261216))
        self.confidence = float(exp.get("confidence_level", 0.95))
        self.final_checkpoint = Path(self.paths["final_checkpoint"])
        self.checkpoint_dir = Path(self.paths["checkpoint_dir"])
        self.cache_dir = Path(self.paths["cache_dir"])
        self.log_dir = Path(self.paths["log_dir"])
        self.progress_csv = self.log_dir / "training_progress.csv"
        self.episode_csv = self.log_dir / "episode_metrics.csv"
        self.evaluation_csv = self.log_dir / "evaluation_episodes.csv"
        self.eval_seeds_csv = self.log_dir / "evaluation_seeds.csv"
        self.summary_json = self.log_dir / "run_summary.json"
        self.resolved_yaml = self.log_dir / "config_resolved.yaml"

        self.eval_seeds = build_evaluation_seeds(self.eval_seed_base, self.eval_games)
        self.eval_seed_hash = seed_list_sha256(self.eval_seeds)

        self.hardware = collect_hardware_info()
        self.torch_settings = configure_torch(
            tf32=bool(runtime.get("tf32", True)),
            cudnn_benchmark=bool(runtime.get("cudnn_benchmark", True)),
            num_threads=int(runtime.get("torch_num_threads", 1)),
        )
        self.config_sha256 = config_fingerprint(cfg)

        # run state
        self.created_at: str = _now_iso()
        self.timing = TimingStats()
        self.completed = 0
        self.env_steps = 0
        self.generated_positions = 0
        self.optimizer_updates = 0
        self.target_sync_count = 0
        self.resume_count = 0
        self.resume_history: list[dict[str, Any]] = []
        self.progress_rows: list[dict[str, Any]] = []
        self.episode_stats: dict[str, Any] = {
            "count": 0,
            "steps_sum": 0,
            "score_sum": 0,
            "max_tile": 0,
            "reached_2048": 0,
        }
        self.loss_stats: dict[str, Any] = {"sum": 0.0, "count": 0}
        self.saturation_count = 0
        self._pending_episodes: list[dict[str, Any]] = []

        # algorithm-specific components (model, optimizer, train step, evaluator, rollout, buffer)
        self._build_components()

    # ------------------------------------------------------------------ #
    # Hooks implemented by subclasses
    # ------------------------------------------------------------------ #
    def _build_components(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _process_round(self, batch: Any, records: list[dict[str, Any]]) -> None:  # pragma: no cover
        raise NotImplementedError

    def _algorithm_checkpoint_state(self) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def _load_algorithm_checkpoint_state(self, ckpt: dict[str, Any]) -> None:  # pragma: no cover
        raise NotImplementedError

    def _current_epsilon(self) -> float:
        return 0.0

    def _buffer_size(self) -> int:
        return 0

    # ------------------------------------------------------------------ #
    # Small helpers
    # ------------------------------------------------------------------ #
    def _log(self, message: str) -> None:
        if not self.quiet:
            print(f"[{self.method}] {message}", flush=True)

    def _sync_counters(self) -> None:
        self.completed = int(self.rollout.completed)
        self.env_steps = int(self.rollout.env_steps)
        self.generated_positions = int(self.rollout.generated_positions)
        if hasattr(self.rollout, "saturation_count"):
            self.saturation_count = int(self.rollout.saturation_count)

    def _log_episodes(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        stats = self.episode_stats
        for rec in records:
            stats["count"] += 1
            stats["steps_sum"] += int(rec["steps"])
            stats["score_sum"] += int(rec["score"])
            stats["max_tile"] = max(stats["max_tile"], int(rec["max_tile"]))
            stats["reached_2048"] += int(bool(rec["reached_2048"]))
        # Buffer episode rows and flush in chunks; `_evaluate_and_checkpoint`
        # flushes before saving a checkpoint so file rows == completed games.
        self._pending_episodes.extend(records)
        if len(self._pending_episodes) >= 4096:
            self._flush_episodes()

    def _flush_episodes(self) -> None:
        if self._pending_episodes:
            append_csv_rows(self.episode_csv, EPISODE_COLUMNS, self._pending_episodes)
            self._pending_episodes = []

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    def train(self) -> dict[str, Any]:
        """Run (or resume) the formal training to 500,000 completed games."""
        if self.final_checkpoint.exists():
            raise RuntimeError(
                f"completed formal run already exists at {self.final_checkpoint}; "
                "refusing to train again (final checkpoints are never overwritten)"
            )
        if self.resume_requested:
            latest = self._find_resume_checkpoint()
            if latest is None:
                self._log("no resume checkpoint found; starting a fresh run")
                self._start_fresh()
            else:
                self._load_run_state(latest)
        else:
            existing = sorted(self.cache_dir.glob("*.pt")) if self.cache_dir.exists() else []
            if existing:
                raise RuntimeError(
                    f"unfinished run checkpoints already exist in {self.cache_dir} "
                    f"(e.g. {existing[0].name}); pass --resume to continue the SAME run "
                    "or use a fresh output directory"
                )
            self._start_fresh()

        self._log(
            f"training starts at completed={self.completed} env_steps={self.env_steps} "
            f"updates={self.optimizer_updates} resume_count={self.resume_count}"
        )
        while self.completed < self.total_games:
            next_target = min(
                ((self.completed // self.eval_interval) + 1) * self.eval_interval,
                self.total_games,
            )
            # Normal lock-step rounds (finished games restart immediately).
            while self.completed + self.games < next_target:
                self._train_round(restart=True)
            # Boundary drain: freeze most slots and finish exactly `need` games
            # so that the evaluation checkpoint lands on an exact game count.
            self.rollout.begin_drain(next_target)
            while self.completed < next_target:
                self._train_round(restart=False)
                if self.rollout.completed > next_target:
                    raise RuntimeError("boundary drain overshot the target game count")
            final_boundary = self.completed >= self.total_games
            if not final_boundary:
                # Restore the normal rollout invariant (frozen slots resume
                # mid-game, drained slots start fresh games) BEFORE the
                # checkpoint is written, so every resume checkpoint is a valid
                # mid-training state.  The final checkpoint keeps the terminal
                # drain state (a completed run is never resumed).
                wall0 = time.perf_counter()
                cpu0 = time.process_time()
                self.rollout.resume_after_drain()
                self.timing.add_train(time.perf_counter() - wall0, time.process_time() - cpu0)
            self._evaluate_and_checkpoint()
            if final_boundary:
                break

        if self.completed != self.total_games:
            raise RuntimeError(
                f"training ended at {self.completed} games, expected {self.total_games}"
            )
        return self._finalize()

    def _train_round(self, *, restart: bool) -> None:
        wall0 = time.perf_counter()
        cpu0 = time.process_time()
        batch, records = self.rollout.run_round(restart=restart)
        self._sync_counters()
        self._log_episodes(records)
        self._process_round(batch, records)
        self.timing.add_train(time.perf_counter() - wall0, time.process_time() - cpu0)

    # ------------------------------------------------------------------ #
    # Fresh start / resume
    # ------------------------------------------------------------------ #
    def _write_static_files(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.eval_seeds_csv.write_text(evaluation_seeds_csv_text(self.eval_seeds), encoding="utf-8")
        write_resolved_config(self.resolved_yaml, self._resolved_document())
        write_csv_rows(self.progress_csv, PROGRESS_COLUMNS, [])
        write_csv_rows(self.episode_csv, EPISODE_COLUMNS, [])
        write_csv_rows(self.evaluation_csv, EVALUATION_EPISODE_COLUMNS, [])

    def _start_fresh(self) -> None:
        self._write_static_files()
        self.created_at = _now_iso()
        self._log(
            f"starting fresh run; evaluating the initial network on {self.eval_games:,} games"
        )
        self.rollout.start_all()
        self._sync_counters()
        self._evaluate_and_checkpoint()

    def _find_resume_checkpoint(self) -> Path | None:
        latest = self.cache_dir / "latest.pt"
        if latest.exists():
            return latest
        candidates = sorted(self.cache_dir.glob("episode_*.pt"))
        return candidates[-1] if candidates else None

    def _load_components(self, ckpt: dict[str, Any]) -> None:
        """Restore model / optimizer / target / rollout states *in place*.

        In-place copies keep the tensor addresses captured by the CUDA graphs
        valid: ``load_state_dict`` / a custom optimizer restore copies values
        into the existing parameter and optimizer-state tensors.
        """
        self.model.load_state_dict(ckpt["model_state"])
        load_optimizer_state_dict_inplace(
            self.optimizer, ckpt["optimizer_state"], device=self.device
        )
        if hasattr(self, "target") and ckpt.get("target_model_state") is not None:
            self.target.load_state_dict(ckpt["target_model_state"])
        self.rollout.load_state_dict(ckpt["rollout_state"])
        restore_torch_rng(ckpt.get("torch_rng_state"))
        self._load_algorithm_checkpoint_state(ckpt)

    def _load_run_state(self, checkpoint_path: Path) -> None:
        ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
        if ckpt.get("method") != self.method:
            raise ValueError(
                f"checkpoint {checkpoint_path} is for method {ckpt.get('method')!r}, expected {self.method!r}"
            )
        if ckpt.get("config_sha256") != self.config_sha256:
            raise ValueError(
                "checkpoint config fingerprint does not match the current resolved config; "
                "refusing to resume a different experiment"
            )
        if ckpt.get("eval_seed_list_sha256") != self.eval_seed_hash:
            raise ValueError("checkpoint evaluation seed list hash does not match")
        self._load_components(ckpt)
        self.created_at = str(ckpt.get("created_at", self.created_at))
        self.completed = int(ckpt.get("completed_games", 0))
        self.env_steps = int(ckpt.get("env_steps", 0))
        self.generated_positions = int(ckpt.get("generated_positions", 0))
        self.optimizer_updates = int(ckpt.get("optimizer_updates", 0))
        self.target_sync_count = int(ckpt.get("target_sync_count", 0))
        self.resume_count = int(ckpt.get("resume_count", 0)) + 1
        self.resume_history = list(ckpt.get("resume_history", []))
        self.progress_rows = list(ckpt.get("progress_rows", []))
        self.episode_stats = dict(ckpt.get("episode_stats", self.episode_stats))
        self.loss_stats = dict(ckpt.get("loss_stats", self.loss_stats))
        self.saturation_count = int(ckpt.get("saturation_count", 0))
        self.timing.load_state_dict(ckpt.get("timing", {}))
        self.resume_history.append(
            {
                "resumed_at": _now_iso(),
                "from_checkpoint": str(checkpoint_path),
                "completed_games": self.completed,
                "env_steps": self.env_steps,
                "optimizer_updates": self.optimizer_updates,
                "resume_count": self.resume_count,
            }
        )

        # -- make append-only logs consistent with the checkpoint ----------
        n_evals = len(self.progress_rows)
        ensure_csv_truncated(self.episode_csv, EPISODE_COLUMNS, self.completed)
        ensure_csv_truncated(
            self.evaluation_csv, EVALUATION_EPISODE_COLUMNS, n_evals * self.eval_games
        )
        write_csv_rows(self.progress_csv, PROGRESS_COLUMNS, self.progress_rows)
        self.eval_seeds_csv.write_text(evaluation_seeds_csv_text(self.eval_seeds), encoding="utf-8")
        write_resolved_config(self.resolved_yaml, self._resolved_document())
        self._log(
            f"resumed from {checkpoint_path} at games={self.completed} env_steps={self.env_steps} "
            f"updates={self.optimizer_updates} (resume #{self.resume_count})"
        )

    # ------------------------------------------------------------------ #
    # Evaluation / logging / checkpoints
    # ------------------------------------------------------------------ #
    def _metrics(self, result: dict[str, np.ndarray]) -> dict[str, Any]:
        return metrics_from_result(
            result,
            bootstrap_resamples=self.bootstrap_resamples,
            bootstrap_seed=self.bootstrap_seed,
            confidence=self.confidence,
        )

    def _make_progress_row(self, metrics: dict[str, Any]) -> dict[str, Any]:
        stats = self.episode_stats
        train_steps_mean = (
            float(stats["steps_sum"]) / float(stats["count"]) if stats["count"] > 0 else float(metrics["mean_episode_steps"])
        )
        loss_mean: Any = ""
        if self.loss_stats["count"] > 0:
            loss_mean = float(self.loss_stats["sum"]) / float(self.loss_stats["count"])
        row: dict[str, Any] = {
            "training_games": int(self.completed),
            "env_steps": int(self.env_steps),
            "generated_positions": int(self.generated_positions),
            "optimizer_updates": int(self.optimizer_updates),
            "eval_games": int(metrics["eval_games"]),
            "winning_rate": float(metrics["winning_rate"]),
            "winning_rate_ci_low": float(metrics["winning_rate_ci_low"]),
            "winning_rate_ci_high": float(metrics["winning_rate_ci_high"]),
            "mean_total_score": float(metrics["mean_total_score"]),
            "mean_total_score_ci_low": float(metrics["mean_total_score_ci_low"]),
            "mean_total_score_ci_high": float(metrics["mean_total_score_ci_high"]),
            "std_total_score": float(metrics["std_total_score"]),
            "median_total_score": float(metrics["median_total_score"]),
            "rate_2048": float(metrics["rate_2048"]),
            "rate_4096": float(metrics["rate_4096"]),
            "rate_8192": float(metrics["rate_8192"]),
            "rate_16384": float(metrics["rate_16384"]),
            "rate_32768": float(metrics["rate_32768"]),
            "train_cpu_time_s": float(self.timing.train_cpu),
            "train_wall_time_s": float(self.timing.train_wall),
            "mean_episode_steps": float(train_steps_mean),
            "epsilon": float(self._current_epsilon()),
            "target_sync_count": int(self.target_sync_count),
            "eval_wall_time_s": float(self.timing.eval_wall),
            "eval_cpu_time_s": float(self.timing.eval_cpu),
            "resume_count": int(self.resume_count),
            "max_tile": int(metrics["max_tile"]),
            "loss_mean": loss_mean,
            "buffer_size": int(self._buffer_size()),
        }
        return row

    def _evaluate_and_checkpoint(self) -> None:
        """Pause training, run the 1,000-game greedy evaluation, log + save."""
        self._flush_episodes()
        wall0 = time.perf_counter()
        cpu0 = time.process_time()
        result = self.evaluator.evaluate()
        metrics = self._metrics(result)
        rows = evaluation_episode_rows(self.completed, result)
        append_csv_rows(self.evaluation_csv, EVALUATION_EPISODE_COLUMNS, rows)
        self.timing.add_eval(time.perf_counter() - wall0, time.process_time() - cpu0)
        row = self._make_progress_row(metrics)
        self.progress_rows.append(row)
        write_csv_rows(self.progress_csv, PROGRESS_COLUMNS, self.progress_rows)
        final = self.completed >= self.total_games
        self._save_checkpoint(final=final)

    def _checkpoint_payload(self, *, final: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format_version": 1,
            "method": self.method,
            "algorithm": self.algorithm,
            "config": {k: v for k, v in self.cfg.items() if not str(k).startswith("_")},
            "config_sha256": self.config_sha256,
            "train_seed": self.train_seed,
            "eval_seed_base": self.eval_seed_base,
            "eval_seed_list_sha256": self.eval_seed_hash,
            "training_runs": 1,
            "training_games": self.total_games,
            "eval_games": self.eval_games,
            "completed_games": self.completed,
            "env_steps": self.env_steps,
            "generated_positions": self.generated_positions,
            "optimizer_updates": self.optimizer_updates,
            "target_sync_count": self.target_sync_count,
            "created_at": self.created_at,
            "resume_count": self.resume_count,
            "resume_history": self.resume_history,
            "progress_rows": self.progress_rows,
            "episode_stats": self.episode_stats,
            "loss_stats": self.loss_stats,
            "saturation_count": self.saturation_count,
            "timing": self.timing.state_dict(),
            "eval_seed_list": self.eval_seeds.tolist(),
            "final_metrics": self._final_metrics_dict(),
            "rollout_state": self.rollout.state_dict(),
            "model_state": {k: v.detach().to("cpu").clone() for k, v in self.model.state_dict().items()},
            "optimizer_state": self.optimizer.state_dict(),
            "torch_rng_state": {
                "cpu": torch.get_rng_state(),
                **(
                    {"cuda": [s.clone() for s in torch.cuda.get_rng_state_all()]}
                    if torch.cuda.is_available() and torch.cuda.is_initialized()
                    else {}
                ),
            },
            "is_final": bool(final),
        }
        payload.update(self._algorithm_checkpoint_state())
        return payload

    def _save_checkpoint(self, *, final: bool) -> None:
        wall0 = time.perf_counter()
        payload = self._checkpoint_payload(final=final)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        save_checkpoint(self.cache_dir / "latest.pt", payload)
        if self.completed % self.checkpoint_interval == 0:
            save_checkpoint(self.cache_dir / f"episode_{self.completed:06d}.pt", payload)
        if final:
            save_checkpoint(self.final_checkpoint, payload)
        self.timing.save_wall += time.perf_counter() - wall0

    def _final_metrics_dict(self) -> dict[str, Any]:
        """Metrics of the latest evaluation + counters (also stored in checkpoints)."""
        if not self.progress_rows:
            return {}
        last = dict(self.progress_rows[-1])
        last.update(
            {
                "training_games": int(self.completed),
                "training_runs": 1,
                "n_train_runs": 1,
                "train_cpu_time_s": float(self.timing.train_cpu),
                "train_wall_time_s": float(self.timing.train_wall),
                "evaluation_wall_time_s": float(self.timing.eval_wall),
                "evaluation_cpu_time_s": float(self.timing.eval_cpu),
            }
        )
        return last

    def _evaluation_history(self) -> list[dict[str, Any]]:
        """Per-checkpoint evaluation summary rows (from training_progress.csv)."""
        return list(self.progress_rows)

    # ------------------------------------------------------------------ #
    # Document builders
    # ------------------------------------------------------------------ #
    def _resolved_document(self) -> dict[str, Any]:
        return resolved_config_document(
            self.cfg,
            method=self.method,
            device=str(self.device),
            hardware=self.hardware,
            torch_settings=self.torch_settings,
            eval_seed_list_sha256=self.eval_seed_hash,
            num_game_slots=self.games,
            extra={
                "algorithm_details": self._algorithm_details(),
                "config_sha256": self.config_sha256,
            },
        )

    def _algorithm_details(self) -> dict[str, Any]:
        return {}

    def _run_summary(self) -> dict[str, Any]:
        timing = self.timing.state_dict()
        last = self.progress_rows[-1] if self.progress_rows else {}
        final_metrics = dict(last)
        final_metrics.update(
            {
                "training_games": int(self.total_games),
                "training_runs": 1,
                "n_train_runs": 1,
                "eval_games": int(self.eval_games),
                "train_cpu_time_s": float(timing["train_cpu_time_s"]),
                "train_wall_time_s": float(timing["train_wall_time_s"]),
                "evaluation_cpu_time_s": float(timing["evaluation_cpu_time_s"]),
                "evaluation_wall_time_s": float(timing["evaluation_wall_time_s"]),
                "total_wall_time_s": float(timing["total_wall_time_s"]),
                "total_cpu_time_s": float(timing["total_cpu_time_s"]),
                "ci_method": {
                    "scope": "evaluation-game-level (1,000 evaluation games, 1 training run)",
                    "winning_rate": "Wilson score 95% interval",
                    "mean_total_score": "percentile bootstrap over 1,000 episode scores, 10,000 resamples, fixed seed 20261216",
                    "confidence_level": 0.95,
                },
            }
        )
        summary: dict[str, Any] = {
            "method": self.method,
            "algorithm": self.algorithm,
            "experiment_name": self.cfg["experiment"]["name"],
            "status": "completed",
            "created_at": self.created_at,
            "completed_at": _now_iso(),
            "seed": self.train_seed,
            "training_runs": 1,
            "n_train_runs": 1,
            "training_games": self.total_games,
            "completed_games": self.completed,
            "eval_games": self.eval_games,
            "eval_interval_games": self.eval_interval,
            "checkpoint_interval_games": self.checkpoint_interval,
            "env_steps": self.env_steps,
            "generated_positions": self.generated_positions,
            "optimizer_updates": self.optimizer_updates,
            "target_sync_count": self.target_sync_count,
            "resume_count": self.resume_count,
            "resume_history": self.resume_history,
            "final_checkpoint": str(self.final_checkpoint),
            "final_checkpoint_exists": bool(self.final_checkpoint.exists()),
            "eval_seed_base": self.eval_seed_base,
            "evaluation_seed_base": self.eval_seed_base,
            "evaluation_seeds": {
                "base": self.eval_seed_base,
                "count": self.eval_games,
                "scheme": "eval_seed_base + i (i = 0 .. 999); identical for both new methods",
                "sha256": self.eval_seed_hash,
            },
            "eval_seed_list_sha256": self.eval_seed_hash,
            "config": {k: v for k, v in self.cfg.items() if not str(k).startswith("_")},
            "resolved": self._resolved_document()["resolved"],
            "hardware": self.hardware,
            "device": str(self.device),
            "device_name": (self.hardware.get("gpu") or {}).get("name", str(self.device)),
            "timing": timing,
            "final_metrics": final_metrics,
            "ci_methodology": {
                "scope": "evaluation-game-level: 1,000 evaluation games, one training run (n_train_runs = 1)",
                "winning_rate": "Wilson score 95% confidence interval (z = 1.959963984540054)",
                "mean_total_score": "percentile bootstrap 95% CI over the 1,000 episode scores; 10,000 resamples; fixed PCG64 seed 20261216",
                "std_total_score": "sample standard deviation across evaluation episodes (ddof=1)",
                "bootstrap_resamples": self.bootstrap_resamples,
                "bootstrap_seed": self.bootstrap_seed,
                "confidence_level": self.confidence,
                "not_cross_run": "n_train_runs = 1: no cross-training-run SD/CI is reported for the new methods; these intervals are not comparable to the 2014 paper's 30-run intervals",
            },
            "protocol": dict(self.cfg["environment"]),
            "model_architecture": self.model.architecture_summary(),
            "parameter_count": int(sum(p.numel() for p in self.model.parameters())),
            "saturation_count": int(self.saturation_count),
            "saturation_occurred": bool(self.saturation_count > 0),
            "max_tile_observed_train": int(self.episode_stats.get("max_tile", 0)),
            "train_episode_count": int(self.episode_stats.get("count", 0)),
            "train_episode_mean_steps": (
                float(self.episode_stats["steps_sum"]) / float(self.episode_stats["count"])
                if self.episode_stats.get("count", 0)
                else None
            ),
            "train_episode_mean_score": (
                float(self.episode_stats["score_sum"]) / float(self.episode_stats["count"])
                if self.episode_stats.get("count", 0)
                else None
            ),
            "output_paths": {
                "checkpoint_dir": str(self.checkpoint_dir),
                "cache_dir": str(self.cache_dir),
                "final_checkpoint": str(self.final_checkpoint),
                "log_dir": str(self.log_dir),
                "training_progress_csv": str(self.progress_csv),
                "episode_metrics_csv": str(self.episode_csv),
                "evaluation_episodes_csv": str(self.evaluation_csv),
                "config_resolved_yaml": str(self.resolved_yaml),
                "run_summary_json": str(self.summary_json),
            },
            "notes": [
                "One formal training run per method; 500,000 training games; 1,000-game greedy evaluation every 10,000 games.",
                "Training-games counts are exact: a boundary drain freezes most slots and finishes exactly the remaining games at each 10k boundary.",
                "CPU time is time.process_time() accumulated over training phases (excluding evaluation and checkpoint I/O); it does not include GPU kernel time. Wall-clock time is also reported.",
                "The 2014 baseline was not re-trained; its three curves/table rows are read from outputs/logs/reproduce/training and outputs/reports/reproduce.",
                "5 deterministic generator workers (SplitMix64 streams) each run games_per_worker concurrent game slots in lock-step for batched GPU inference.",
            ],
        }
        summary.update(self._algorithm_summary())
        return summary

    def _algorithm_summary(self) -> dict[str, Any]:
        return {}

    def _finalize(self) -> dict[str, Any]:
        if not self.final_checkpoint.exists():
            self._save_checkpoint(final=True)
        summary = self._run_summary()
        atomic_write_json(self.summary_json, summary)
        write_resolved_config(self.resolved_yaml, self._resolved_document())
        self._log(
            "COMPLETED: games=%d win=%.4f [%.4f, %.4f] score=%.1f [%.1f, %.1f] "
            "train_wall=%.1fs train_cpu=%.1fs total_wall=%.1fs updates=%d"
            % (
                self.completed,
                summary["final_metrics"].get("winning_rate", float("nan")),
                summary["final_metrics"].get("winning_rate_ci_low", float("nan")),
                summary["final_metrics"].get("winning_rate_ci_high", float("nan")),
                summary["final_metrics"].get("mean_total_score", float("nan")),
                summary["final_metrics"].get("mean_total_score_ci_low", float("nan")),
                summary["final_metrics"].get("mean_total_score_ci_high", float("nan")),
                summary["timing"]["train_wall_time_s"],
                summary["timing"]["train_cpu_time_s"],
                summary["timing"]["total_wall_time_s"],
                self.optimizer_updates,
            )
        )
        return summary
