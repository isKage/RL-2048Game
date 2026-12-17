"""Pure-Python reference training backend (tiny runs, parity/demos).

The Numba backend in :mod:`src.reproduce.training.trainer` is the one used for the
500,000-game paper protocol.  This module wires the *reference* OOP classes
(:mod:`src.common.envs`, :mod:`src.reproduce.models`, :mod:`src.reproduce.agents.td`) together into the
same training/logging/checkpoint pipeline so that:

* ``main/train.py --backend python`` can be used for small demonstrations and
  end-to-end verification of the reference implementation;
* the reference learners are exercised by the real game/logging code, not only
  by unit tests.

It is deliberately slow (pure Python, a few hundred games per second at best);
use the default ``numba`` backend for 500,000-game runs.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.reproduce import config
from src.reproduce.agents.td import QLearner, TDAfterstateLearner, TDStateLearner
from src.common.envs import Game2048Env
from src.reproduce.models import create_value_function, save_checkpoint
from src.reproduce.utils.evaluation import derive_game_seed, evaluate_agent
from src.reproduce.utils.logging import TrainLogger, timestamp

LEARNER_CLASSES = {
    "q-learning": QLearner,
    "td-state": TDStateLearner,
    "td-afterstate": TDAfterstateLearner,
}


def run_reference_training(args: Any) -> int:
    """Execute one run with the pure-Python reference learners (see main/train.py)."""
    algorithm = str(args.algorithm)
    if algorithm not in LEARNER_CLASSES:
        raise ValueError(f"unknown algorithm: {algorithm}")
    if args.resume:
        print("warning: --resume is not supported by --backend python; starting with a clean log.", flush=True)
    config.ensure_output_dirs()
    checkpoint_dir = Path(args.checkpoint_dir)
    cache_dir = checkpoint_dir / "cache"
    log_dir = Path(args.log_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    run = int(args.run)
    games = int(args.games)
    alpha = float(args.alpha)
    epsilon = float(args.epsilon)
    seed = int(args.seed) if args.seed is not None else int(config.run_seed(run))
    eval_seed = int(config.eval_seed(run))
    curve_seed = eval_seed + 1
    prefix = f"{algorithm}_run{run:02d}"
    latest_path = cache_dir / f"{prefix}_latest.npz"
    final_path = cache_dir / f"{prefix}_final.npz"
    promoted_path = checkpoint_dir / f"{algorithm}.npz"
    run_config = {
        "algorithm": algorithm,
        "run": run,
        "games": games,
        "alpha": alpha,
        "epsilon": epsilon,
        "eval_interval": int(args.eval_interval),
        "curve_eval_games": int(args.curve_eval_games),
        "final_eval_games": int(args.final_eval_games),
        "seed": seed,
        "backend": "python",
    }
    logger = TrainLogger(algorithm, run, log_dir, metadata=run_config, resume=False)
    value_fn = create_value_function("q-learning" if algorithm == "q-learning" else "ntuple-standard", seed=seed)
    learner = LEARNER_CLASSES[algorithm](value_fn, alpha=alpha, epsilon=epsilon, seed=seed)
    env = Game2048Env(seed=seed)
    eval_env = Game2048Env(seed=eval_seed)
    eval_points = list(range(int(args.eval_interval), games, int(args.eval_interval)))
    eval_points.append(games)
    print(
        f"[{algorithm} run{run:02d}] python backend: games={games} alpha={alpha} seed={seed} "
        f"(slow reference implementation; use --backend numba for long runs)",
        flush=True,
    )
    cpu_time = 0.0
    trained = 0
    history: list[dict[str, Any]] = []
    for point in eval_points:
        while trained < point:
            started = time.process_time()
            learner.play_episode(env, learn=True, seed=derive_game_seed(seed, trained))
            cpu_time += time.process_time() - started
            trained += 1
        is_final = point >= games
        if is_final:
            result = evaluate_agent(learner, eval_env, int(args.final_eval_games), seed=eval_seed, progress=False)
        else:
            result = evaluate_agent(
                learner, eval_env, int(args.curve_eval_games), seed=curve_seed + point, progress=False
            )
        row = {
            "trained_games": int(trained),
            "win_rate": float(result.win_rate),
            "mean_score": float(result.mean_score),
            "std_score": float(result.std_score),
            "max_tile": int(result.max_tile),
            "eval_games": int(result.num_games),
            "mean_moves": float(result.mean_moves),
            "cpu_time_seconds": round(float(cpu_time), 6),
            "eval_seed": int(result.seed or 0),
        }
        history.append(row)
        save_checkpoint(
            value_fn,
            latest_path,
            metadata={
                "format": "ntuple-v1",
                "algorithm": algorithm,
                "network": config.NETWORK,
                "alpha": alpha,
                "epsilon": epsilon,
                "seed": seed,
                "run": run,
                "games": games,
                "trained_games": trained,
                "cpu_time_seconds": cpu_time,
                "history": history,
                "backend": "python",
                "status": "completed" if is_final else "running",
            },
        )
        logger.log_eval(trained, row, cpu_time)
        print(
            f"[{algorithm} run{run:02d}] games {trained:>7}/{games} | win {result.win_rate * 100:6.2f}% | "
            f"score {result.mean_score:9.1f} | max {result.max_tile:>5} | eval {result.num_games:>4} | cpu {cpu_time:8.1f}s",
            flush=True,
        )
    final_meta = {
        "format": "ntuple-v1",
        "algorithm": algorithm,
        "network": config.NETWORK,
        "alpha": alpha,
        "epsilon": epsilon,
        "seed": seed,
        "run": run,
        "trained_games": trained,
        "eval_games": history[-1]["eval_games"],
        "win_rate": history[-1]["win_rate"],
        "mean_score": history[-1]["mean_score"],
        "std_score": history[-1]["std_score"],
        "max_tile": history[-1]["max_tile"],
        "cpu_time_seconds": cpu_time,
        "backend": "python",
        "status": "completed",
        "finished_at": timestamp(),
    }
    save_checkpoint(value_fn, final_path, metadata=final_meta)
    promoted: Path | None = None
    if args.promote:
        promoted = save_checkpoint(
            value_fn,
            promoted_path,
            metadata={**final_meta, "selected_run": run, "selection": "single-run", "promoted_at": timestamp()},
        )
    logger.finalize(
        trained_games=trained,
        cpu_time_seconds=cpu_time,
        checkpoint_final=str(final_path),
        checkpoint_latest=str(latest_path),
        promoted=str(promoted) if promoted else None,
        backend="python",
    )
    if not args.quiet:
        print(
            f"[{algorithm} run{run:02d}] done (python backend): win {history[-1]['win_rate'] * 100:.2f}% "
            f"score {history[-1]['mean_score']:.1f} cpu {cpu_time:.1f}s checkpoint {final_path}",
            flush=True,
        )
    return 0