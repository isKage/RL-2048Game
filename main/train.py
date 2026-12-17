#!/usr/bin/env python3
"""Train one 2048 n-tuple TD agent (one independent run).

The default experimental protocol is:

* algorithm: ``q-learning``, ``td-state`` or ``td-afterstate``;
* 17-tuple standard network (4 rows + 4 columns + 9 squares, 15^4 weights each);
* learning rate ``alpha = 0.0025``, no explicit exploration (greedy);
* 500,000 training games, greedy evaluation every 25,000 games (200 games) and
  a final evaluation on 1,000 fresh games;
* resumable cache checkpoints in ``outputs/checkpoints/reproduce/cache/`` and CSV/JSON
  logs in ``outputs/logs/reproduce/training/``.

The heavy lifting is done by :class:`src.reproduce.training.trainer.FastTrainer` (Numba
kernels validated against the pure-Python reference in :mod:`src.reproduce.agents.td`).

Examples
--------
Activate your environment first, then run from the project root::

    conda activate rl

Smoke run (a few seconds)::

    python main/train.py --algorithm td-afterstate --games 2000 \
        --eval-interval 1000 --curve-eval-games 50 --final-eval-games 100 \
        --checkpoint-dir /tmp/ckpt --log-dir /tmp/logs

Full single run (default protocol, promotes the result to
``outputs/checkpoints/reproduce/<algorithm>.npz``)::

    python main/train.py --algorithm td-afterstate --run 0 --promote

Equivalent wrappers: ``bash scripts/train.sh`` (macOS / Linux / Git Bash / WSL)
or ``.\\scripts\\train.ps1`` (Windows PowerShell).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reproduce import config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser (defaults follow the protocol in config.py)."""
    defaults = config.TRAIN_DEFAULTS
    parser = argparse.ArgumentParser(
        description="Train one 2048 n-tuple TD agent run (default protocol).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--algorithm", choices=list(config.ALGORITHMS), default=defaults["algorithm"], help="TD learning method")
    parser.add_argument("--run", type=int, default=defaults["run"], help="independent repetition index (seed = SEED_BASE + run)")
    parser.add_argument("--games", type=int, default=defaults["games"], help="number of training games")
    parser.add_argument("--alpha", type=float, default=defaults["alpha"], help="TD learning rate")
    parser.add_argument("--epsilon", type=float, default=defaults["epsilon"], help="exploration rate (default: 0 = greedy)")
    parser.add_argument("--eval-interval", type=int, default=defaults["eval_interval"], help="greedy evaluation every N training games (learning curves)")
    parser.add_argument("--curve-eval-games", type=int, default=defaults["curve_eval_games"], help="games per learning-curve evaluation")
    parser.add_argument("--final-eval-games", "--eval-games", dest="final_eval_games", type=int, default=defaults["eval_games"], help="games for the final evaluation (default: 1000)")
    parser.add_argument("--save-every", type=int, default=defaults["save_every"], help="write the resumable cache checkpoint at evaluation points that are multiples of N games (default aligns with --eval-interval)")
    parser.add_argument("--chunk-games", type=int, default=defaults["chunk_games"], help="training games per Numba batch call")
    parser.add_argument("--seed", type=int, default=None, help="override the training RNG seed (default: SEED_BASE + run)")
    parser.add_argument("--checkpoint-dir", type=Path, default=config.CHECKPOINT_DIR, help="checkpoint output directory")
    parser.add_argument("--log-dir", type=Path, default=config.TRAIN_LOG_DIR, help="training log directory")
    parser.add_argument("--resume", action="store_true", help="resume from the latest cache checkpoint if present")
    parser.add_argument("--promote", action="store_true", help="copy the final checkpoint to <checkpoint-dir>/<algorithm>.npz")
    parser.add_argument("--backend", choices=("numba", "python"), default=defaults["backend"], help="training backend (numba = fast default; python = tiny-run reference)")
    parser.add_argument("--quiet", action="store_true", help="do not print per-evaluation progress")
    return parser


def _run_numba(args: argparse.Namespace) -> int:
    from src.reproduce.training.trainer import FastTrainer, TrainConfig

    cfg = TrainConfig(
        algorithm=args.algorithm,
        run=args.run,
        games=args.games,
        alpha=args.alpha,
        epsilon=args.epsilon,
        eval_interval=args.eval_interval,
        curve_eval_games=args.curve_eval_games,
        final_eval_games=args.final_eval_games,
        save_every=args.save_every,
        chunk_games=args.chunk_games,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        resume=bool(args.resume),
        promote=bool(args.promote),
        quiet=bool(args.quiet),
    )
    summary = FastTrainer(cfg).run()
    final = summary["final"] or {}
    if not args.quiet:
        print()
        print("=" * 72)
        print(f"Training complete: {args.algorithm} run {args.run}")
        print(f"trained games : {summary['trained_games']}")
        print(f"CPU time      : {summary['cpu_time_seconds']:.2f} s")
        print(f"winning rate  : {float(final.get('win_rate', 0.0)) * 100:.2f}%  ({final.get('eval_games', 0)} eval games)")
        print(f"total score   : {float(final.get('mean_score', 0.0)):.1f} +/- {float(final.get('std_score', 0.0)):.1f}")
        print(f"checkpoint    : {summary['checkpoint_final']}")
        print(f"cache         : {summary['checkpoint_latest']}")
        if summary["promoted"]:
            print(f"promoted      : {summary['promoted']}")
        print("=" * 72)
    return 0


def _run_python(args: argparse.Namespace) -> int:
    try:
        from src.reproduce.training.reference_trainer import run_reference_training
    except ImportError as error:  # pragma: no cover - optional tiny-run backend
        print(f"error: the pure-Python reference training backend is unavailable: {error}", file=sys.stderr)
        return 1
    return run_reference_training(args)


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.games <= 0:
        parser.error("--games must be positive")
    if args.alpha <= 0:
        parser.error("--alpha must be positive")
    if not 0.0 <= args.epsilon <= 1.0:
        parser.error("--epsilon must be in [0, 1]")
    if args.eval_interval <= 0:
        parser.error("--eval-interval must be positive")
    if args.curve_eval_games <= 0 or args.final_eval_games <= 0:
        parser.error("evaluation game counts must be positive")
    if args.chunk_games <= 0:
        parser.error("--chunk-games must be positive")
    try:
        if args.backend == "python":
            return _run_python(args)
        return _run_numba(args)
    except KeyboardInterrupt:
        print("\ninterrupted by user; the latest cache checkpoint can be resumed with --resume.", file=sys.stderr)
        return 130
    except (ValueError, NotImplementedError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())