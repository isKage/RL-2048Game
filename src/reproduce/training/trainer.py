"""Fast Numba-backed training/evaluation session for one (algorithm, run).

The trainer implements the complete experimental protocol of Szubert &
Jaskowski (CIG 2014) for ``alpha = 0.0025``:

* greedy (epsilon = 0) online TD learning on the 17-tuple standard network,
* ``games`` training games (500,000) per run,
* periodic greedy evaluation for the learning curves (every 25,000 games),
* a final greedy evaluation on 1,000 fresh games,
* a resumable cache checkpoint in ``outputs/checkpoints/reproduce/cache/`` at every
  evaluation point (atomic ``.npz`` write, includes the RNG states and the
  evaluation history so an interrupted run can continue exactly),
* CSV + JSON logs in ``outputs/logs/reproduce/training/`` via
  :class:`src.reproduce.utils.logging.TrainLogger`.

One :class:`FastTrainer` instance trains one run (algorithm, seed) in the
calling process; :mod:`src.reproduce.training.campaign` runs many of them in parallel.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.reproduce import config
from src.reproduce.models.serialization import load_checkpoint, save_checkpoint
from src.reproduce.utils.logging import TrainLogger, timestamp

from . import kernels
from .tables import get_tables, zero_lut, zero_q_lut

#: Exponent of the winning tile: 2^11 = 2048.
WIN_EXPONENT: int = 11
#: 64-bit mask for RNG seeds/states.
_U64_MASK: int = (1 << 64) - 1
#: Metadata format tag (see DEV_SPEC).
CHECKPOINT_FORMAT: str = "ntuple-v1"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _u64(value: int) -> np.ndarray:
    """Wrap a Python integer into a one-element ``uint64`` RNG state array."""
    return np.array([int(value) & _U64_MASK], dtype=np.uint64)


def table_kwargs() -> dict[str, np.ndarray]:
    """Lookup tables passed to every Numba kernel (built once per process)."""
    tables = get_tables()
    return {
        "row_left": tables["row_left"],
        "row_right": tables["row_right"],
        "empty_count": tables["empty_count"],
        "row_index": tables["row_index"],
        "square_index": tables["square_index"],
        "row_adjacent_equal": tables["row_adjacent_equal"],
        "tuple_cells": tables["tuple_cells"],
        "tuple_powers": tables["tuple_powers"],
    }


def weights_from_flat(algorithm: str, flat: np.ndarray) -> np.ndarray:
    """Reshape a flat kernel weight vector to the checkpoint shape."""
    array = np.ascontiguousarray(flat, dtype=np.float64)
    if algorithm == "q-learning":
        return array.reshape(4, config.NUM_TUPLES, config.TUPLE_WEIGHTS)
    if algorithm in ("td-state", "td-afterstate"):
        return array.reshape(config.NUM_TUPLES, config.TUPLE_WEIGHTS)
    raise ValueError(f"unknown algorithm: {algorithm!r}")


def flat_from_weights(weights: np.ndarray) -> np.ndarray:
    """Flatten checkpoint weights for the Numba kernels."""
    return np.ascontiguousarray(weights, dtype=np.float64).ravel()


def zero_weights(algorithm: str) -> np.ndarray:
    """Zero-initialised flat weight vector for ``algorithm``."""
    if algorithm == "q-learning":
        return zero_q_lut()
    if algorithm in ("td-state", "td-afterstate"):
        return zero_lut()
    raise ValueError(f"unknown algorithm: {algorithm!r}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@dataclass
class EvalMetrics:
    """Metrics of one greedy evaluation over fresh games."""

    win_rate: float
    mean_score: float
    std_score: float
    max_tile: int
    num_games: int
    mean_moves: float
    elapsed: float
    seed: int

    def as_row(self) -> dict[str, int | float]:
        """Evaluation portion of a training-log row (DEV_SPEC columns)."""
        return {
            "win_rate": float(self.win_rate),
            "mean_score": float(self.mean_score),
            "std_score": float(self.std_score),
            "max_tile": int(self.max_tile),
            "eval_games": int(self.num_games),
            "mean_moves": float(self.mean_moves),
        }


def evaluate_weights_with_rng(
    algorithm: str, flat_weights: np.ndarray, rng: np.ndarray, num_games: int
) -> EvalMetrics:
    """Play ``num_games`` greedy games with the frozen weights and RNG state.

    ``rng`` is a one-element ``uint64`` array mutated in place so consecutive
    learning-curve evaluations use independent games without resetting the
    stream.
    """
    if num_games <= 0:
        raise ValueError("num_games must be positive")
    if algorithm not in config.ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm!r}")
    scores = np.empty(num_games, dtype=np.int64)
    max_exponents = np.empty(num_games, dtype=np.int64)
    moves = np.empty(num_games, dtype=np.int64)
    kwargs = table_kwargs()
    started = time.perf_counter()
    if algorithm == "q-learning":
        kernels.eval_q_batch(flat_weights, rng, num_games, scores, max_exponents, moves, **kwargs)
    elif algorithm == "td-state":
        kernels.eval_tdstate_batch(flat_weights, rng, num_games, scores, max_exponents, moves, **kwargs)
    else:
        kernels.eval_afterstate_batch(flat_weights, rng, num_games, scores, max_exponents, moves, **kwargs)
    elapsed = time.perf_counter() - started
    wins = int(np.count_nonzero(max_exponents >= WIN_EXPONENT))
    return EvalMetrics(
        win_rate=wins / float(num_games),
        mean_score=float(scores.mean()),
        std_score=float(scores.std(ddof=1)) if num_games > 1 else 0.0,
        max_tile=int(1 << int(max_exponents.max())),
        num_games=int(num_games),
        mean_moves=float(moves.mean()),
        elapsed=float(elapsed),
        seed=int(rng[0]),
    )


def evaluate_weights(
    algorithm: str, flat_weights: np.ndarray, num_games: int, seed: int
) -> EvalMetrics:
    """Play ``num_games`` greedy games from a fresh RNG seed."""
    return evaluate_weights_with_rng(algorithm, flat_weights, _u64(seed), num_games)


def evaluate_checkpoint(
    path: str | Path, num_games: int, seed: int | None = None
) -> tuple[EvalMetrics, dict[str, Any]]:
    """Evaluate an ``.npz`` checkpoint with the fast Numba backend."""
    value_fn, metadata = load_checkpoint(path)
    algorithm = str(metadata.get("algorithm") or "").strip().lower()
    if algorithm not in config.ALGORITHMS:
        # Fall back to a filename prefix when metadata is missing.
        stem = Path(path).stem.lower()
        algorithm = next((name for name in config.ALGORITHMS if stem.startswith(name)), "")
    if algorithm not in config.ALGORITHMS:
        raise ValueError(f"cannot determine the algorithm of checkpoint {path}")
    flat = flat_from_weights(value_fn.weights)
    eval_seed = int(seed) if seed is not None else int(metadata.get("seed", config.SEED_BASE)) + config.EVAL_SEED_OFFSET
    metrics = evaluate_weights(algorithm, flat, int(num_games), eval_seed)
    metrics.seed = int(eval_seed)
    return metrics, metadata


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Configuration of one training run."""

    algorithm: str
    run: int = 0
    games: int = config.TRAIN_GAMES
    alpha: float = config.ALPHA
    epsilon: float = config.EPSILON
    eval_interval: int = config.CURVE_EVAL_INTERVAL
    curve_eval_games: int = config.CURVE_EVAL_GAMES
    final_eval_games: int = config.EVAL_GAMES
    save_every: int = config.SAVE_EVERY
    chunk_games: int = config.TRAIN_CHUNK_GAMES
    seed: int | None = None
    checkpoint_dir: Path = field(default_factory=lambda: Path(config.CHECKPOINT_DIR))
    log_dir: Path = field(default_factory=lambda: Path(config.TRAIN_LOG_DIR))
    resume: bool = False
    promote: bool = False
    quiet: bool = False

    def __post_init__(self) -> None:
        self.algorithm = str(self.algorithm).strip().lower()
        self.run = int(self.run)
        self.games = int(self.games)
        self.alpha = float(self.alpha)
        self.epsilon = float(self.epsilon)
        self.eval_interval = int(self.eval_interval)
        self.curve_eval_games = int(self.curve_eval_games)
        self.final_eval_games = int(self.final_eval_games)
        self.save_every = int(self.save_every)
        self.chunk_games = int(self.chunk_games)
        self.seed = None if self.seed is None else int(self.seed)
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.log_dir = Path(self.log_dir)

    def validate(self) -> None:
        if self.algorithm not in config.ALGORITHMS:
            raise ValueError(
                f"unknown algorithm {self.algorithm!r}; expected one of {config.ALGORITHMS}"
            )
        if self.run < 0:
            raise ValueError("run must be >= 0")
        if self.games <= 0:
            raise ValueError("games must be positive")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.epsilon != 0.0:
            raise NotImplementedError(
                "the fast Numba backend implements the paper protocol without explicit "
                "exploration (epsilon = 0); use epsilon = 0 or the reference Python learners"
            )
        if self.eval_interval <= 0:
            raise ValueError("eval_interval must be positive")
        if self.curve_eval_games <= 0 or self.final_eval_games <= 0:
            raise ValueError("evaluation game counts must be positive")
        if self.chunk_games <= 0:
            raise ValueError("chunk_games must be positive")

    @property
    def train_seed(self) -> int:
        """RNG seed used for training (default: ``config.run_seed(run)``)."""
        if self.seed is not None:
            return int(self.seed) & _U64_MASK
        return int(config.run_seed(self.run)) & _U64_MASK

    @property
    def final_eval_seed(self) -> int:
        return (self.train_seed + int(config.EVAL_SEED_OFFSET)) & _U64_MASK

    @property
    def curve_eval_seed(self) -> int:
        return (self.train_seed + int(config.EVAL_SEED_OFFSET) + 1) & _U64_MASK

    @property
    def eval_points(self) -> list[int]:
        """Sorted training-game counts at which the greedy policy is evaluated."""
        points = list(range(self.eval_interval, self.games, self.eval_interval))
        points.append(self.games)
        return points

    def to_metadata(self) -> dict[str, Any]:
        """JSON-serialisable configuration recorded in logs/checkpoints."""
        return {
            "algorithm": self.algorithm,
            "run": self.run,
            "games": self.games,
            "alpha": self.alpha,
            "epsilon": self.epsilon,
            "eval_interval": self.eval_interval,
            "curve_eval_games": self.curve_eval_games,
            "final_eval_games": self.final_eval_games,
            "save_every": self.save_every,
            "chunk_games": self.chunk_games,
            "seed": self.train_seed,
            "backend": "numba",
        }


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class FastTrainer:
    """Trains one run of one algorithm and writes checkpoints + logs."""

    def __init__(self, cfg: TrainConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        config.ensure_output_dirs()
        self.checkpoint_dir = Path(cfg.checkpoint_dir)
        self.cache_dir = self.checkpoint_dir / "cache"
        self.log_dir = Path(cfg.log_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{cfg.algorithm}_run{cfg.run:02d}"
        self.latest_path = self.cache_dir / f"{prefix}_latest.npz"
        self.final_cache_path = self.cache_dir / f"{prefix}_final.npz"
        self.promoted_path = self.checkpoint_dir / f"{cfg.algorithm}.npz"

        self.weights: np.ndarray = zero_weights(cfg.algorithm)
        self.rng: np.ndarray = _u64(cfg.train_seed)
        self.curve_rng: np.ndarray = _u64(cfg.curve_eval_seed)
        self.trained_games: int = 0
        self.cpu_time_seconds: float = 0.0
        self.history: list[dict[str, Any]] = []
        self.resumed: bool = False
        self.already_complete: bool = False
        self.logger: TrainLogger | None = None
        self._tables: dict[str, np.ndarray] | None = None
        self._wall_started: float = time.perf_counter()
        self._started_at: str = timestamp()

    # -- table / kernel helpers -------------------------------------------
    @property
    def tables(self) -> dict[str, np.ndarray]:
        if self._tables is None:
            self._tables = table_kwargs()
        return self._tables

    def _run_training_batch(self, n_games: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Train ``n_games`` games, returning ``(cpu_seconds, scores, max_exps, moves)``."""
        scores = np.empty(n_games, dtype=np.int64)
        max_exponents = np.empty(n_games, dtype=np.int64)
        moves = np.empty(n_games, dtype=np.int64)
        started = time.process_time()
        wall_started = time.perf_counter()
        if self.cfg.algorithm == "q-learning":
            kernels.train_q_batch(
                self.weights, self.cfg.alpha, self.rng, n_games, scores, max_exponents, moves,
                **self.tables,
            )
        elif self.cfg.algorithm == "td-state":
            kernels.train_tdstate_batch(
                self.weights, self.cfg.alpha, self.rng, n_games, scores, max_exponents, moves,
                **self.tables,
            )
        else:
            kernels.train_afterstate_batch(
                self.weights, self.cfg.alpha, self.rng, n_games, scores, max_exponents, moves,
                **self.tables,
            )
        cpu_seconds = time.process_time() - started
        if cpu_seconds <= 0.0:
            # ``time.process_time`` has ~15.6 ms granularity on Windows, so a
            # very short batch (tiny smoke runs) can read exactly 0.0; fall back
            # to the batch wall time (single-threaded CPU-bound work) so logged
            # CPU times stay meaningful for small runs.  For real 5,000-game
            # batches ``cpu_seconds`` is on the order of seconds and unaffected.
            cpu_seconds = time.perf_counter() - wall_started
        return cpu_seconds, scores, max_exponents, moves

    def _warmup_kernels(self) -> None:
        """Compile the Numba kernels before timing so JIT time is excluded."""
        dummy_weights = zero_weights(self.cfg.algorithm)
        dummy_rng = _u64(0)
        scores = np.empty(1, dtype=np.int64)
        max_exponents = np.empty(1, dtype=np.int64)
        moves = np.empty(1, dtype=np.int64)
        if self.cfg.algorithm == "q-learning":
            kernels.train_q_batch(dummy_weights, self.cfg.alpha, dummy_rng, 1, scores, max_exponents, moves, **self.tables)
            kernels.eval_q_batch(dummy_weights, dummy_rng, 1, scores, max_exponents, moves, **self.tables)
        elif self.cfg.algorithm == "td-state":
            kernels.train_tdstate_batch(dummy_weights, self.cfg.alpha, dummy_rng, 1, scores, max_exponents, moves, **self.tables)
            kernels.eval_tdstate_batch(dummy_weights, dummy_rng, 1, scores, max_exponents, moves, **self.tables)
        else:
            kernels.train_afterstate_batch(dummy_weights, self.cfg.alpha, dummy_rng, 1, scores, max_exponents, moves, **self.tables)
            kernels.eval_afterstate_batch(dummy_weights, dummy_rng, 1, scores, max_exponents, moves, **self.tables)

    # -- metadata / persistence -------------------------------------------
    def _base_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "algorithm": self.cfg.algorithm,
            "network": config.NETWORK,
            "alpha": float(self.cfg.alpha),
            "epsilon": float(self.cfg.epsilon),
            "seed": int(self.cfg.train_seed),
            "run": int(self.cfg.run),
            "games": int(self.cfg.games),
            "eval_interval": int(self.cfg.eval_interval),
            "curve_eval_games": int(self.cfg.curve_eval_games),
            "final_eval_games": int(self.cfg.final_eval_games),
            "save_every": int(self.cfg.save_every),
            "backend": "numba",
            "version": "1.0.0",
        }
        return meta

    def _latest_metadata(self, status: str = "running") -> dict[str, Any]:
        meta = self._base_metadata()
        meta.update(
            {
                "trained_games": int(self.trained_games),
                "cpu_time_seconds": float(self.cpu_time_seconds),
                "rng_state": str(int(self.rng[0])),
                "curve_rng_state": str(int(self.curve_rng[0])),
                "history": [dict(row) for row in self.history],
                "status": status,
                "saved_at": timestamp(),
            }
        )
        if self.history:
            last = self.history[-1]
            meta.update(
                {
                    "win_rate": float(last["win_rate"]),
                    "mean_score": float(last["mean_score"]),
                    "std_score": float(last["std_score"]),
                    "max_tile": int(last["max_tile"]),
                    "eval_games": int(last["eval_games"]),
                }
            )
        return meta

    def _final_metadata(self, final_metrics: EvalMetrics) -> dict[str, Any]:
        meta = self._base_metadata()
        meta.update(
            {
                "trained_games": int(self.trained_games),
                "eval_games": int(final_metrics.num_games),
                "win_rate": float(final_metrics.win_rate),
                "mean_score": float(final_metrics.mean_score),
                "std_score": float(final_metrics.std_score),
                "max_tile": int(final_metrics.max_tile),
                "mean_moves": float(final_metrics.mean_moves),
                "eval_seed": int(final_metrics.seed),
                "cpu_time_seconds": float(self.cpu_time_seconds),
                "status": "completed",
                "finished_at": timestamp(),
            }
        )
        return meta

    def _save_latest_cache(self, status: str = "running") -> Path:
        path = save_checkpoint(
            weights_from_flat(self.cfg.algorithm, self.weights),
            self.latest_path,
            metadata=self._latest_metadata(status=status),
        )
        return path

    def _save_final_cache(self, final_metrics: EvalMetrics) -> Path:
        return save_checkpoint(
            weights_from_flat(self.cfg.algorithm, self.weights),
            self.final_cache_path,
            metadata=self._final_metadata(final_metrics),
        )

    def _load_resume_state(self) -> bool:
        """Load a previous cache if ``resume`` is enabled; return True when loaded."""
        if not self.cfg.resume:
            return False
        source: Path | None = None
        if self.latest_path.exists():
            source = self.latest_path
        elif self.final_cache_path.exists():
            source = self.final_cache_path
        if source is None:
            return False
        value_fn, meta = load_checkpoint(source)
        self._validate_resume_metadata(meta, source)
        self.weights = flat_from_weights(value_fn.weights)
        self.trained_games = int(meta.get("trained_games", 0))
        if self.trained_games > self.cfg.games:
            raise ValueError(
                f"checkpoint {source} already contains {self.trained_games} training games, "
                f"which exceeds --games {self.cfg.games}"
            )
        self.cpu_time_seconds = float(meta.get("cpu_time_seconds", 0.0))
        if "rng_state" in meta:
            self.rng = _u64(int(meta["rng_state"]))
        if "curve_rng_state" in meta:
            self.curve_rng = _u64(int(meta["curve_rng_state"]))
        history = meta.get("history")
        if isinstance(history, list):
            self.history = [dict(row) for row in history]
        self.resumed = True
        return True

    def _validate_resume_metadata(self, meta: Mapping[str, Any], source: Path) -> None:
        """Refuse to resume when the checkpoint belongs to a different protocol."""
        expected = {
            "algorithm": self.cfg.algorithm,
            "run": int(self.cfg.run),
            "alpha": float(self.cfg.alpha),
            "eval_interval": int(self.cfg.eval_interval),
            "curve_eval_games": int(self.cfg.curve_eval_games),
            "final_eval_games": int(self.cfg.final_eval_games),
        }
        problems: list[str] = []
        for key, wanted in expected.items():
            if key not in meta:
                continue
            actual = meta[key]
            if key == "alpha":
                if abs(float(actual) - float(wanted)) > 1e-15:
                    problems.append(f"{key}: checkpoint={actual} config={wanted}")
            elif str(actual) != str(wanted) and not (key == "run" and int(actual) == int(wanted)):
                problems.append(f"{key}: checkpoint={actual} config={wanted}")
        if "seed" in meta and int(meta["seed"]) != int(self.cfg.train_seed):
            problems.append(f"seed: checkpoint={meta['seed']} config={self.cfg.train_seed}")
        if problems:
            raise ValueError(
                f"cannot resume {self.cfg.algorithm} run {self.cfg.run} from {source}: "
                + "; ".join(problems)
            )

    # -- logging -----------------------------------------------------------
    def _init_logger(self) -> TrainLogger:
        logger = TrainLogger(
            self.cfg.algorithm,
            self.cfg.run,
            self.log_dir,
            metadata=self.cfg.to_metadata(),
            resume=False,
        )
        for row in self.history:
            logger.log_eval(int(row["trained_games"]), row, float(row["cpu_time_seconds"]))
        return logger

    # -- reporting ---------------------------------------------------------
    def _print(self, message: str) -> None:
        if not self.cfg.quiet:
            print(message, flush=True)

    def _format_progress(self, row: Mapping[str, Any], wall: float) -> str:
        return (
            f"[{self.cfg.algorithm} run{self.cfg.run:02d}] "
            f"games {int(row['trained_games']):>7}/{self.cfg.games} | "
            f"win {float(row['win_rate']) * 100:6.2f}% | "
            f"score {float(row['mean_score']):9.1f} | "
            f"max {int(row['max_tile']):>5} | "
            f"eval {int(row['eval_games']):>4} | "
            f"cpu {float(row['cpu_time_seconds']):8.1f}s | "
            f"wall {wall:8.1f}s"
        )

    def summary(self, *, promoted: Path | None = None) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the current/last run state."""
        final = self.history[-1] if self.history else None
        return {
            "algorithm": self.cfg.algorithm,
            "run": self.cfg.run,
            "trained_games": self.trained_games,
            "cpu_time_seconds": self.cpu_time_seconds,
            "final": dict(final) if final is not None else None,
            "history": [dict(row) for row in self.history],
            "checkpoint_final": str(self.final_cache_path),
            "checkpoint_latest": str(self.latest_path),
            "promoted": str(promoted) if promoted is not None else None,
        }

    # -- main loop ---------------------------------------------------------
    def run(self) -> dict[str, Any]:
        """Train (or resume) the run and return its summary dictionary."""
        self._wall_started = time.perf_counter()
        self._started_at = timestamp()
        loaded = self._load_resume_state()
        if loaded and self.trained_games >= self.cfg.games:
            # Completed run: make sure logs and final cache exist, then return.
            final_row = self.history[-1] if self.history else None
            if final_row is not None and not self.final_cache_path.exists():
                metrics = EvalMetrics(
                    win_rate=float(final_row["win_rate"]),
                    mean_score=float(final_row["mean_score"]),
                    std_score=float(final_row["std_score"]),
                    max_tile=int(final_row["max_tile"]),
                    num_games=int(final_row["eval_games"]),
                    mean_moves=float(final_row.get("mean_moves", 0.0)),
                    elapsed=0.0,
                    seed=int(final_row.get("eval_seed", self.cfg.final_eval_seed)),
                )
                self._save_final_cache(metrics)
            self.logger = self._init_logger()
            self.logger.finalize(
                trained_games=self.trained_games,
                cpu_time_seconds=self.cpu_time_seconds,
                **self._log_extra(promoted=None, status="completed"),
            )
            self.already_complete = True
            promoted = self._promote_if_requested()
            return self.summary(promoted=promoted)

        self._warmup_kernels()
        self.logger = self._init_logger()
        if self.resumed:
            self._print(
                f"[{self.cfg.algorithm} run{self.cfg.run:02d}] resuming from "
                f"{self.trained_games} games (cpu {self.cpu_time_seconds:.1f}s)"
            )
        else:
            self._print(
                f"[{self.cfg.algorithm} run{self.cfg.run:02d}] start: games={self.cfg.games} "
                f"alpha={self.cfg.alpha} seed={self.cfg.train_seed} "
                f"eval every {self.cfg.eval_interval} ({self.cfg.curve_eval_games} games; final {self.cfg.final_eval_games})"
            )

        last_metrics: EvalMetrics | None = None
        for point in self.cfg.eval_points:
            if point <= self.trained_games:
                # Already evaluated before a resume; keep history as loaded.
                continue
            while self.trained_games < point:
                remaining = point - self.trained_games
                batch = min(self.cfg.chunk_games, remaining)
                cpu_seconds, _scores, _max_exp, _moves = self._run_training_batch(batch)
                self.cpu_time_seconds += float(cpu_seconds)
                self.trained_games += batch
            is_final = point >= self.cfg.games
            if is_final:
                final_rng = _u64(self.cfg.final_eval_seed)
                metrics = evaluate_weights_with_rng(
                    self.cfg.algorithm, self.weights, final_rng, self.cfg.final_eval_games
                )
                metrics.seed = self.cfg.final_eval_seed
            else:
                metrics = evaluate_weights_with_rng(
                    self.cfg.algorithm, self.weights, self.curve_rng, self.cfg.curve_eval_games
                )
            last_metrics = metrics
            row: dict[str, Any] = {
                "trained_games": int(self.trained_games),
                "win_rate": float(metrics.win_rate),
                "mean_score": float(metrics.mean_score),
                "std_score": float(metrics.std_score),
                "max_tile": int(metrics.max_tile),
                "eval_games": int(metrics.num_games),
                "mean_moves": float(metrics.mean_moves),
                "cpu_time_seconds": round(float(self.cpu_time_seconds), 6),
                "eval_seed": int(metrics.seed),
            }
            self.history.append(row)
            status = "completed" if is_final else "running"
            # Cache checkpoints are written at evaluation points that fall on a
            # --save-every boundary (the default aligns both at 25,000 games) and
            # always at the end of training; this keeps cache history and logs in
            # sync for exact resumption.
            should_save = bool(is_final or (self.cfg.save_every > 0 and self.trained_games % self.cfg.save_every == 0))
            if should_save:
                self._save_latest_cache(status=status)
            assert self.logger is not None
            self.logger.log_eval(int(self.trained_games), row, float(self.cpu_time_seconds))
            wall = time.perf_counter() - self._wall_started
            self._print(self._format_progress(row, wall))

        assert last_metrics is not None
        final_metrics = last_metrics
        self._save_final_cache(final_metrics)
        self._save_latest_cache(status="completed")
        assert self.logger is not None
        runtime = time.perf_counter() - self._wall_started
        self.logger.finalize(
            trained_games=self.trained_games,
            cpu_time_seconds=self.cpu_time_seconds,
            **self._log_extra(promoted=None, status="completed", runtime_seconds=runtime),
        )
        promoted = self._promote_if_requested()
        summary = self.summary(promoted=promoted)
        self._print(
            f"[{self.cfg.algorithm} run{self.cfg.run:02d}] done: "
            f"win {final_metrics.win_rate * 100:.2f}% score {final_metrics.mean_score:.1f} "
            f"cpu {self.cpu_time_seconds:.1f}s wall {runtime:.1f}s "
            f"checkpoint {self.final_cache_path}"
        )
        return summary

    def _log_extra(self, *, promoted: Path | None, status: str, runtime_seconds: float | None = None) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "status": status,
            "checkpoint_final": str(self.final_cache_path),
            "checkpoint_latest": str(self.latest_path),
            "promoted": str(promoted) if promoted is not None else None,
            "seed": int(self.cfg.train_seed),
            "eval_seed": int(self.cfg.final_eval_seed),
            "backend": "numba",
            "started_at": self._started_at,
        }
        if runtime_seconds is not None:
            extra["runtime_seconds"] = float(runtime_seconds)
        if self.history:
            last = self.history[-1]
            for key in ("win_rate", "mean_score", "std_score", "max_tile", "eval_games", "mean_moves"):
                extra[key] = last[key]
        return extra

    def _promote_if_requested(self) -> Path | None:
        """Copy the final checkpoint to ``outputs/checkpoints/reproduce/<algorithm>.npz``."""
        if not self.cfg.promote:
            return None
        value_fn, meta = load_checkpoint(self.final_cache_path)
        promoted_meta = dict(meta)
        promoted_meta.update(
            {
                "selected_run": int(self.cfg.run),
                "selection": "single-run",
                "promoted_at": timestamp(),
            }
        )
        return save_checkpoint(value_fn.weights, self.promoted_path, metadata=promoted_meta)


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Convenience wrapper: train one run and return its summary."""
    return FastTrainer(cfg).run()