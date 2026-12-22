"""Trainer / evaluation loop for the three stochastic_reward experiments.

Protocol (configs/stochastic_reward/*.yaml):

* greedy (epsilon = 0) online learning, 500,000 games per method, one run;
* a fixed-seed 200-game greedy curve evaluation every 25,000 games (same 200
  games at every point and for all methods, curve_eval_seed = 10240618);
* a resumable interval checkpoint every 50,000 games (weights + SplitMix64 RNG
  state + progress + history) under the stochastic_reward checkpoint directory,
  plus latest.npz at every evaluation point;
* a final fixed-seed 1,000-game greedy evaluation (eval_seed = 10240617), the
  latest usable model checkpoint in the top-level outputs/checkpoints directory,
  and JSON/CSV training logs.

Resuming from a checkpoint is exact: it stores the full SplitMix64 RNG state,
the weights and the progress; continuing from it produces the same weights and
evaluation history as an uninterrupted run.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from . import kernels, tables
from .checkpoint import CHECKPOINT_SCHEMA, load_checkpoint, save_checkpoint
from .config import StochasticRewardConfig


# ---------------------------------------------------------------------------
# Small atomic IO helpers
# ---------------------------------------------------------------------------
def iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json_atomic(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return path


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv_atomic(path: str | Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return path


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------
def metrics_from_arrays(
    scores: np.ndarray,
    max_exponents: np.ndarray,
    moves: np.ndarray,
    *,
    eval_seed: int,
    elapsed: float,
    win_exponent: int,
) -> dict[str, Any]:
    """Aggregate one greedy evaluation batch into the metric dictionary."""
    scores = np.asarray(scores, dtype=np.float64)
    max_exponents = np.asarray(max_exponents, dtype=np.int64)
    moves = np.asarray(moves, dtype=np.float64)
    num_games = int(scores.size)
    wins = int(np.count_nonzero(max_exponents >= win_exponent))
    distribution: list[dict[str, Any]] = []
    values, counts = np.unique(max_exponents, return_counts=True)
    for value, count in zip(values.tolist(), counts.tolist()):
        distribution.append(
            {
                "max_tile": int(1 << int(value)),
                "max_exponent": int(value),
                "count": int(count),
                "fraction": float(count) / float(num_games),
            }
        )
    return {
        "num_games": num_games,
        "eval_seed": int(eval_seed),
        "win_rate": float(wins) / float(num_games),
        "wins": wins,
        "mean_score": float(scores.mean()),
        "std_score": float(scores.std(ddof=1)) if num_games > 1 else 0.0,
        "median_score": float(np.median(scores)),
        "min_score": float(scores.min()),
        "max_score": float(scores.max()),
        "max_tile": int(1 << int(max_exponents.max())),
        "mean_moves": float(moves.mean()),
        "max_tile_distribution": distribution,
        "elapsed_seconds": float(elapsed),
    }


def evaluate_weights(
    method: str,
    u_weights: np.ndarray,
    num_games: int,
    seed: int,
    cfg: StochasticRewardConfig | None = None,
) -> dict[str, Any]:
    """Greedy evaluation of one stochastic_reward model on fixed-seed games.

    The evaluation decision rule is ``r_merge + beta*Phi(f(s,a)) + U(f(s,a))``
    for the two PBRS methods (beta = 0 for asym_coupled_dual, which then reduces
    to the standard ``r_merge + U`` rule).
    """
    if cfg is None:
        cfg = config.get_config(method)
    if method not in config.METHODS:
        raise ValueError(f"unknown stochastic_reward method {method!r}")
    if num_games <= 0:
        raise ValueError("num_games must be positive")

    scores = np.empty(num_games, dtype=np.int64)
    max_exponents = np.empty(num_games, dtype=np.int64)
    moves = np.empty(num_games, dtype=np.int64)
    rng = np.array([int(seed) & ((1 << 64) - 1)], dtype=np.uint64)
    kwargs = tables.table_kwargs(cfg)

    started = time.perf_counter()
    kernels.eval_stochastic_batch(
        u_weights,
        float(cfg.eval_beta),
        rng,
        num_games,
        scores,
        max_exponents,
        moves,
        **kwargs,
    )
    elapsed = time.perf_counter() - started
    return metrics_from_arrays(
        scores,
        max_exponents,
        moves,
        eval_seed=int(seed),
        elapsed=elapsed,
        win_exponent=cfg.win_exponent,
    )


def evaluate_checkpoint(
    path: str | Path,
    num_games: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate a saved stochastic_reward checkpoint (metadata supplies defaults)."""
    data = load_checkpoint(path)
    meta = data["metadata"]
    method = data["method"]
    cfg = config.get_config(method)
    if num_games is None:
        num_games = int(meta.get("eval_games") or cfg.eval_games)
    if seed is None:
        seed = int(meta.get("eval_seed") or cfg.eval_seed)
    if data["weights"] is not None:
        u_weights = data["weights"].ravel()
    else:
        u_weights = data["u_weights"].ravel()
    metrics = evaluate_weights(method, u_weights, int(num_games), int(seed), cfg)
    metrics.update(
        {
            "method": method,
            "label": cfg.label,
            "checkpoint": str(path),
            "trained_games": int(meta.get("trained_games", 0)),
        }
    )
    return metrics


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
TRAIN_LOG_FIELDS: list[str] = [
    "trained_games",
    "win_rate",
    "mean_score",
    "std_score",
    "median_score",
    "max_tile",
    "eval_games",
    "mean_moves",
    "eval_seed",
    "eval_elapsed_seconds",
    "cpu_time_seconds",
    "wall_time_seconds",
]


class StochasticRewardTrainer:
    """Trains (or resumes) one stochastic_reward experiment and writes its artifacts."""

    def __init__(
        self,
        cfg: StochasticRewardConfig,
        *,
        resume: bool = False,
        checkpoint_dir: str | Path | None = None,
        latest_dir: str | Path | None = None,
        train_log_dir: str | Path | None = None,
        eval_log_dir: str | Path | None = None,
        verbose: bool = True,
    ) -> None:
        self.cfg = cfg
        self.resume = bool(resume)
        self.verbose = bool(verbose)

        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir is not None else config.CHECKPOINT_DIR / cfg.method
        )
        self.latest_dir = (
            Path(latest_dir) if latest_dir is not None else config.CHECKPOINT_LATEST_DIR
        )
        self.train_log_dir = (
            Path(train_log_dir) if train_log_dir is not None else config.TRAIN_LOG_DIR
        )
        self.eval_log_dir = (
            Path(eval_log_dir) if eval_log_dir is not None else config.EVAL_LOG_DIR
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.latest_dir.mkdir(parents=True, exist_ok=True)
        self.train_log_dir.mkdir(parents=True, exist_ok=True)
        self.eval_log_dir.mkdir(parents=True, exist_ok=True)

        self.resume_path = self.checkpoint_dir / config.RESUME_CHECKPOINT_NAME
        self.latest_model_path = self.latest_dir / config.LATEST_CHECKPOINT_NAMES[cfg.method]
        self.train_log_json = self.train_log_dir / f"{cfg.method}_train_log.json"
        self.train_log_csv = self.train_log_dir / f"{cfg.method}_train_log.csv"
        self.final_eval_path = self.eval_log_dir / f"{cfg.method}_final_eval.json"

        # -- mutable training state ---------------------------------------
        self.rng: np.ndarray = np.array([cfg.train_seed], dtype=np.uint64)
        self.trained_games: int = 0
        self.cpu_time_seconds: float = 0.0
        self.wall_time_seconds: float = 0.0
        self.eval_time_seconds: float = 0.0
        self.history: list[dict[str, Any]] = []
        self.final_eval: dict[str, Any] | None = None
        self.resumed: bool = False
        self.already_complete: bool = False
        if cfg.is_coupled_dual:
            self.v_weights, self.u_weights = tables.zero_dual_weights(cfg)
        else:
            self.v_weights = None
            self.u_weights = tables.zero_weights(cfg)

    # -- logging -----------------------------------------------------------
    def _print(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def _print_progress(self, row: dict[str, Any]) -> None:
        self._print(
            f"[{self.cfg.method}] games {int(row['trained_games']):>6}/{self.cfg.games} | "
            f"win {100.0 * float(row['win_rate']):6.2f}% | "
            f"score {float(row['mean_score']):9.1f} | "
            f"max {int(row['max_tile']):>5} | "
            f"eval {int(row['eval_games']):>4} | "
            f"cpu {float(row['cpu_time_seconds']):8.1f}s | "
            f"wall {float(row['wall_time_seconds']):8.1f}s"
        )

    # -- metadata ----------------------------------------------------------
    def _base_metadata(self) -> dict[str, Any]:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "method": self.cfg.method,
            "label": self.cfg.label,
            "algorithm": config.METHOD_ALGORITHM[self.cfg.method],
            "train_seed": int(self.cfg.train_seed),
            "eval_seed": int(self.cfg.eval_seed),
            "curve_eval_seed": int(self.cfg.curve_eval_seed),
            "alpha": float(self.cfg.alpha),
            "alpha_v": float(self.cfg.effective_alpha_v),
            "alpha_u": float(self.cfg.effective_alpha_u),
            "epsilon": float(self.cfg.epsilon),
            "gamma": float(self.cfg.gamma),
            "beta": float(self.cfg.beta),
            "w_eq": float(self.cfg.w_eq),
            "w_near": float(self.cfg.w_near),
            "w_diff": float(self.cfg.w_diff),
            "lambda_pos": float(self.cfg.lambda_pos),
            "lambda_neg": float(self.cfg.lambda_neg),
            "games": int(self.cfg.games),
            "eval_games": int(self.cfg.eval_games),
            "curve_eval_interval": int(self.cfg.curve_eval_interval),
            "curve_eval_games": int(self.cfg.curve_eval_games),
            "chunk_games": int(self.cfg.chunk_games),
            "save_every": int(self.cfg.save_every),
            "config": self.cfg.to_dict(),
        }

    def _checkpoint_metadata(self, status: str) -> dict[str, Any]:
        meta = self._base_metadata()
        meta.update(
            {
                "status": status,
                "trained_games": int(self.trained_games),
                "rng_state": str(int(self.rng[0])),
                "cpu_time_seconds": float(self.cpu_time_seconds),
                "wall_time_seconds": float(self.wall_time_seconds),
                "eval_time_seconds": float(self.eval_time_seconds),
                "history": [dict(row) for row in self.history],
                "saved_at": iso_now(),
            }
        )
        if self.final_eval is not None:
            meta["final_eval"] = dict(self.final_eval)
            for key in ("win_rate", "mean_score", "std_score", "max_tile", "mean_moves"):
                if key in self.final_eval:
                    meta[key] = self.final_eval[key]
            meta["eval_games"] = int(self.final_eval.get("num_games", self.cfg.eval_games))
        return meta

    # -- checkpoint save / load -------------------------------------------
    def _save_checkpoint(self, path: Path, status: str) -> Path:
        metadata = self._checkpoint_metadata(status=status)
        tuple_cells = np.asarray(self.cfg.tuple_cells, dtype=np.int64)
        if self.cfg.is_coupled_dual:
            return save_checkpoint(
                path,
                self.cfg.method,
                v_weights=self.v_weights,
                u_weights=self.u_weights,
                metadata=metadata,
                tuple_cells=tuple_cells,
            )
        return save_checkpoint(
            path,
            self.cfg.method,
            weights=self.u_weights,
            metadata=metadata,
            tuple_cells=tuple_cells,
        )

    def _validate_resume_metadata(self, meta: dict[str, Any], source: Path) -> None:
        float_fields = {
            "alpha": float(self.cfg.alpha),
            "alpha_v": float(self.cfg.effective_alpha_v),
            "alpha_u": float(self.cfg.effective_alpha_u),
            "epsilon": float(self.cfg.epsilon),
            "gamma": float(self.cfg.gamma),
            "beta": float(self.cfg.beta),
            "w_eq": float(self.cfg.w_eq),
            "w_near": float(self.cfg.w_near),
            "w_diff": float(self.cfg.w_diff),
            "lambda_pos": float(self.cfg.lambda_pos),
            "lambda_neg": float(self.cfg.lambda_neg),
        }
        exact_fields = {
            "method": self.cfg.method,
            "train_seed": int(self.cfg.train_seed),
            "eval_seed": int(self.cfg.eval_seed),
            "curve_eval_seed": int(self.cfg.curve_eval_seed),
            "curve_eval_interval": int(self.cfg.curve_eval_interval),
            "curve_eval_games": int(self.cfg.curve_eval_games),
            "eval_games": int(self.cfg.eval_games),
            "chunk_games": int(self.cfg.chunk_games),
            "save_every": int(self.cfg.save_every),
        }
        stored_config = meta.get("config") if isinstance(meta.get("config"), dict) else {}
        problems: list[str] = []

        def _actual(key: str) -> Any:
            value = meta.get(key)
            if value is None:
                value = stored_config.get(key)
            return value

        for key, wanted in float_fields.items():
            actual = _actual(key)
            if actual is None or abs(float(actual) - float(wanted)) > 1e-15:
                problems.append(f"{key}: checkpoint={actual!r} config={wanted!r}")
        for key, wanted in exact_fields.items():
            actual = _actual(key)
            if actual is None:
                continue
            if str(actual) != str(wanted):
                problems.append(f"{key}: checkpoint={actual!r} config={wanted!r}")

        old_games = _actual("games")
        if old_games is not None and int(old_games) != int(self.cfg.games):
            if int(self.cfg.games) < int(old_games):
                problems.append(
                    f"games: checkpoint={old_games!r} is larger than target config={self.cfg.games!r}"
                )

        trained = int(meta.get("trained_games", 0))
        if trained > int(self.cfg.games):
            problems.append(f"trained_games={trained} exceeds target games={self.cfg.games}")
        if problems:
            raise ValueError(
                f"cannot resume {self.cfg.method} from {source}: " + "; ".join(problems)
            )

    def _load_resume_state(self) -> bool:
        if not self.resume:
            return False
        source = self.resume_path
        if not source.exists():
            return False
        data = load_checkpoint(source)
        meta = data["metadata"]
        self._validate_resume_metadata(meta, source)
        self.trained_games = int(meta.get("trained_games", 0))
        self.cpu_time_seconds = float(meta.get("cpu_time_seconds", 0.0))
        self.wall_time_seconds = float(meta.get("wall_time_seconds", 0.0))
        self.eval_time_seconds = float(meta.get("eval_time_seconds", 0.0))
        self.history = [dict(row) for row in (meta.get("history") or [])]
        self.final_eval = dict(meta["final_eval"]) if meta.get("final_eval") else None
        rng_state = meta.get("rng_state")
        if rng_state is not None:
            self.rng = np.array([int(rng_state)], dtype=np.uint64)
        if self.cfg.is_coupled_dual:
            self.v_weights = data["v_weights"].ravel().astype(np.float64, copy=True)
            self.u_weights = data["u_weights"].ravel().astype(np.float64, copy=True)
        else:
            self.u_weights = data["weights"].ravel().astype(np.float64, copy=True)
        self.resumed = True
        return True

    # -- training ----------------------------------------------------------
    def _train_batch(self, n_games: int) -> tuple[float, float]:
        """Train n_games games; return (cpu_seconds, wall_seconds)."""
        scores = np.empty(n_games, dtype=np.int64)
        max_exponents = np.empty(n_games, dtype=np.int64)
        moves = np.empty(n_games, dtype=np.int64)
        kwargs = tables.table_kwargs(self.cfg)
        cpu_start = time.process_time()
        wall_start = time.perf_counter()
        if self.cfg.method == "pbrs_td_afterstate":
            kernels.train_pbrs_td_afterstate_batch(
                self.u_weights,
                float(self.cfg.alpha),
                float(self.cfg.beta),
                float(self.cfg.gamma),
                self.rng,
                n_games,
                scores,
                max_exponents,
                moves,
                **kwargs,
            )
        elif self.cfg.method == "pbrs_coupled_dual":
            kernels.train_pbrs_coupled_dual_batch(
                self.v_weights,
                self.u_weights,
                float(self.cfg.effective_alpha_v),
                float(self.cfg.effective_alpha_u),
                float(self.cfg.beta),
                float(self.cfg.gamma),
                self.rng,
                n_games,
                scores,
                max_exponents,
                moves,
                **kwargs,
            )
        else:
            kernels.train_asym_coupled_dual_batch(
                self.v_weights,
                self.u_weights,
                float(self.cfg.effective_alpha_v),
                float(self.cfg.effective_alpha_u),
                float(self.cfg.gamma),
                float(self.cfg.lambda_pos),
                float(self.cfg.lambda_neg),
                self.rng,
                n_games,
                scores,
                max_exponents,
                moves,
                **kwargs,
            )
        cpu_seconds = time.process_time() - cpu_start
        wall_seconds = time.perf_counter() - wall_start
        return float(cpu_seconds), float(wall_seconds)

    # -- logs --------------------------------------------------------------
    def write_train_logs(self, *, completed: bool) -> None:
        payload = {
            "method": self.cfg.method,
            "label": self.cfg.label,
            "config": self.cfg.to_dict(),
            "completed": bool(completed),
            "trained_games": int(self.trained_games),
            "history": [dict(row) for row in self.history],
            "final_eval": self.final_eval,
            "timing": {
                "cpu_time_seconds": float(self.cpu_time_seconds),
                "wall_time_seconds": float(self.wall_time_seconds),
                "eval_time_seconds": float(self.eval_time_seconds),
            },
            "checkpoints": {
                "interval_dir": str(self.checkpoint_dir),
                "latest_model": str(self.latest_model_path),
            },
            "saved_at": iso_now(),
        }
        write_json_atomic(self.train_log_json, payload)
        write_csv_atomic(
            self.train_log_csv,
            TRAIN_LOG_FIELDS,
            [dict(row) for row in self.history],
        )

    def write_final_eval(self) -> None:
        if self.final_eval is None:
            return
        payload = dict(self.final_eval)
        payload.update(
            {
                "method": self.cfg.method,
                "label": self.cfg.label,
                "trained_games": int(self.trained_games),
                "eval_games": int(payload.get("num_games", self.cfg.eval_games)),
                "eval_seed": int(self.cfg.eval_seed),
                "cpu_time_seconds": float(self.cpu_time_seconds),
                "wall_time_seconds": float(self.wall_time_seconds),
                "eval_time_seconds": float(self.eval_time_seconds),
                "checkpoint_latest": str(self.latest_model_path),
                "checkpoint_interval": str(
                    self.checkpoint_dir / f"step_{self.trained_games:06d}.npz"
                ),
                "saved_at": iso_now(),
            }
        )
        write_json_atomic(self.final_eval_path, payload)

    # -- main loop ---------------------------------------------------------
    def run(self, stop_after_games: int | None = None) -> dict[str, Any]:
        """Train (or resume) to cfg.games and write checkpoints + logs.

        stop_after_games is a test/diagnostics hook: after completing the
        evaluation point at or beyond it, return early without a final
        evaluation.  A subsequent resume=True run continues exactly.
        """
        loaded = self._load_resume_state()
        if loaded:
            self._print(
                f"[{self.cfg.method}] resuming from {self.trained_games} games "
                f"(cpu {self.cpu_time_seconds:.1f}s)"
            )

        if loaded and self.trained_games >= self.cfg.games and self.final_eval is not None:
            self.already_complete = True
            self._save_checkpoint(self.latest_model_path, status="completed")
            self.write_train_logs(completed=True)
            self.write_final_eval()
            self._print(
                f"[{self.cfg.method}] already complete at {self.trained_games} games "
                f"(win {100.0 * self.final_eval['win_rate']:.2f}%, "
                f"score {self.final_eval['mean_score']:.1f})"
            )
            return self.summary()

        self._print(
            f"[{self.cfg.method}] start: games={self.cfg.games} alpha={self.cfg.alpha} "
            f"alpha_v={self.cfg.effective_alpha_v} alpha_u={self.cfg.effective_alpha_u} "
            f"beta={self.cfg.beta} lambda_pos={self.cfg.lambda_pos} "
            f"lambda_neg={self.cfg.lambda_neg} seed={self.cfg.train_seed} "
            f"eval every {self.cfg.curve_eval_interval} "
            f"({self.cfg.curve_eval_games} games; final {self.cfg.eval_games})"
        )

        eval_points = set(self.cfg.eval_points)
        save_points = set(self.cfg.save_points)
        points = sorted(eval_points | save_points | {int(self.cfg.games)})
        for point in points:
            if point <= self.trained_games:
                continue
            while self.trained_games < point:
                batch = min(self.cfg.chunk_games, point - self.trained_games)
                cpu_seconds, wall_seconds = self._train_batch(batch)
                self.cpu_time_seconds += cpu_seconds
                self.wall_time_seconds += wall_seconds
                self.trained_games += batch

            is_final = point >= self.cfg.games
            row: dict[str, Any] | None = None
            if point in eval_points:
                if is_final:
                    metrics = evaluate_weights(
                        self.cfg.method,
                        self.u_weights,
                        self.cfg.eval_games,
                        self.cfg.eval_seed,
                        self.cfg,
                    )
                    metrics["eval_kind"] = "final"
                    self.final_eval = dict(metrics)
                else:
                    metrics = evaluate_weights(
                        self.cfg.method,
                        self.u_weights,
                        self.cfg.curve_eval_games,
                        self.cfg.curve_eval_seed,
                        self.cfg,
                    )
                    metrics["eval_kind"] = "curve"
                self.eval_time_seconds += float(metrics.get("elapsed_seconds", 0.0))
                self.wall_time_seconds += float(metrics.get("elapsed_seconds", 0.0))

                row = {
                    "trained_games": int(self.trained_games),
                    "win_rate": float(metrics["win_rate"]),
                    "mean_score": float(metrics["mean_score"]),
                    "std_score": float(metrics["std_score"]),
                    "median_score": float(metrics["median_score"]),
                    "max_tile": int(metrics["max_tile"]),
                    "eval_games": int(metrics["num_games"]),
                    "mean_moves": float(metrics["mean_moves"]),
                    "eval_seed": int(metrics["eval_seed"]),
                    "eval_elapsed_seconds": float(metrics.get("elapsed_seconds", 0.0)),
                    "cpu_time_seconds": float(self.cpu_time_seconds),
                    "wall_time_seconds": float(self.wall_time_seconds),
                }
                self.history.append(row)

            status = "completed" if is_final else "running"
            if is_final or point in save_points:
                step_path = self.checkpoint_dir / f"step_{self.trained_games:06d}.npz"
                self._save_checkpoint(step_path, status=status)
            self._save_checkpoint(self.resume_path, status=status)
            if is_final:
                self._save_checkpoint(self.latest_model_path, status="completed")
                self.write_final_eval()
            self.write_train_logs(completed=is_final)
            if row is not None:
                self._print_progress(row)
            if (
                stop_after_games is not None
                and self.trained_games >= int(stop_after_games)
                and not is_final
            ):
                self._print(
                    f"[{self.cfg.method}] paused after {self.trained_games} games "
                    f"(stop_after_games={stop_after_games}); resume to continue"
                )
                return self.summary()

        if self.final_eval is None:
            metrics = evaluate_weights(
                self.cfg.method, self.u_weights, self.cfg.eval_games, self.cfg.eval_seed, self.cfg
            )
            metrics["eval_kind"] = "final"
            self.final_eval = dict(metrics)
            self._save_checkpoint(self.latest_model_path, status="completed")
            self.write_final_eval()

        self.write_train_logs(completed=True)
        return self.summary()

    # -- summary -----------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        final = dict(self.final_eval) if self.final_eval else None
        return {
            "method": self.cfg.method,
            "label": self.cfg.label,
            "trained_games": int(self.trained_games),
            "completed": self.final_eval is not None,
            "resumed": bool(self.resumed),
            "already_complete": bool(self.already_complete),
            "cpu_time_seconds": float(self.cpu_time_seconds),
            "wall_time_seconds": float(self.wall_time_seconds),
            "eval_time_seconds": float(self.eval_time_seconds),
            "history": [dict(row) for row in self.history],
            "final_eval": final,
            "checkpoint_latest": str(self.latest_model_path),
            "checkpoint_interval": str(
                self.checkpoint_dir / f"step_{self.trained_games:06d}.npz"
            ),
            "train_log_json": str(self.train_log_json),
            "train_log_csv": str(self.train_log_csv),
            "final_eval_json": str(self.final_eval_path),
        }


def train_method(
    method: str,
    *,
    resume: bool = False,
    games: int | None = None,
    verbose: bool = True,
    checkpoint_dir: str | Path | None = None,
    latest_dir: str | Path | None = None,
    train_log_dir: str | Path | None = None,
    eval_log_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Convenience wrapper: build trainer for method (optionally override games)."""
    cfg = config.get_config(method)
    if games is not None and int(games) != cfg.games:
        from dataclasses import replace as _dc_replace

        cfg = _dc_replace(cfg, games=int(games))
    trainer = StochasticRewardTrainer(
        cfg,
        resume=resume,
        checkpoint_dir=checkpoint_dir,
        latest_dir=latest_dir,
        train_log_dir=train_log_dir,
        eval_log_dir=eval_log_dir,
        verbose=verbose,
    )
    return trainer.run()


__all__ = [
    "StochasticRewardTrainer",
    "TRAIN_LOG_FIELDS",
    "evaluate_checkpoint",
    "evaluate_weights",
    "iso_now",
    "metrics_from_arrays",
    "read_json",
    "train_method",
    "write_csv_atomic",
    "write_json_atomic",
]
