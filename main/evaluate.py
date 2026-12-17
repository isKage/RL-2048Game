#!/usr/bin/env python3
"""Evaluate trained 2048 n-tuple agents on fresh games.

Two backends are available:

* ``numba`` (default): the fast Numba evaluation kernels used for the default
  protocol, which play 1,000 games in a few seconds;
* ``python``: the pure-Python reference environment (GAME/) + NtupleAgent +
  evaluate_agent path, useful for cross-checking the fast backend (slow).

The script can evaluate one checkpoint, a promoted method checkpoint
(``outputs/checkpoints/reproduce/<algorithm>.npz``) or all three promoted checkpoints
(``--all``) on a common seed to build the summary table.

Examples
--------
Activate your environment first (``conda activate rl``), then from the project root::

    python main/evaluate.py --all --games 1000
    python main/evaluate.py --algorithm td-afterstate --games 1000 --json outputs/logs/reproduce/evaluation/td_afterstate.json
    python main/evaluate.py --checkpoint outputs/checkpoints/reproduce/td-afterstate.npz --games 20 --backend python
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reproduce import config  # noqa: E402

ALGORITHM_TO_MODE = {
    "q-learning": "q",
    "td-state": "state",
    "td-afterstate": "afterstate",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate trained 2048 n-tuple agents (winning rate + total score).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=None, metavar="PATH", help=".npz checkpoint to evaluate")
    parser.add_argument("--algorithm", choices=list(config.ALGORITHMS), default=None, help="evaluate outputs/checkpoints/reproduce/<algorithm>.npz")
    parser.add_argument("--all", action="store_true", help="evaluate all three promoted checkpoints on a common seed")
    parser.add_argument("--games", type=int, default=config.EVAL_GAMES, help="number of evaluation games")
    parser.add_argument("--seed", type=int, default=None, help="base RNG seed (default: checkpoint eval seed / common seed for --all)")
    parser.add_argument("--backend", choices=("numba", "python"), default="numba", help="evaluation backend")
    parser.add_argument("--json", type=Path, default=None, metavar="PATH", help="save the result(s) as JSON")
    parser.add_argument("--list", action="store_true", help="list promoted checkpoints and exit")
    parser.add_argument("--quiet", action="store_true", help="suppress the pretty summary")
    return parser


def _promoted_path(algorithm: str, checkpoint_dir: Path | None = None) -> Path:
    directory = Path(checkpoint_dir) if checkpoint_dir is not None else Path(config.CHECKPOINT_DIR)
    return directory / f"{algorithm}.npz"


def _list_models() -> int:
    from src.reproduce.models.serialization import read_checkpoint_metadata

    found = False
    for algorithm in config.ALGORITHMS:
        path = _promoted_path(algorithm)
        if not path.exists():
            print(f"{config.ALGORITHM_LABELS[algorithm]:<14s} (missing: {path})")
            continue
        found = True
        try:
            meta = read_checkpoint_metadata(path)
        except Exception as error:  # pragma: no cover - defensive display
            print(f"{config.ALGORITHM_LABELS[algorithm]:<14s} {path} (unreadable: {error})")
            continue
        print(
            f"{config.ALGORITHM_LABELS[algorithm]:<14s} {path} | run={meta.get('selected_run', meta.get('run'))} "
            f"| games={meta.get('trained_games')} | win={float(meta.get('win_rate', 0.0)) * 100:.2f}% "
            f"| score={float(meta.get('mean_score', 0.0)):.1f}"
        )
    if not found:
        print("no promoted checkpoints found; run `python main/reproduce.py` (or `bash scripts/reproduce.sh`) first.")
    return 0


def _evaluate_numba(path: Path, games: int, seed: int | None) -> dict[str, Any]:
    from src.reproduce.training.trainer import evaluate_checkpoint

    metrics, metadata = evaluate_checkpoint(path, games, seed=seed)
    algorithm = str(metadata.get("algorithm", ""))
    return {
        "algorithm": algorithm,
        "label": config.ALGORITHM_LABELS.get(algorithm, algorithm),
        "checkpoint": str(path),
        "backend": "numba",
        "games": int(metrics.num_games),
        "seed": int(metrics.seed),
        "win_rate": float(metrics.win_rate),
        "mean_score": float(metrics.mean_score),
        "std_score": float(metrics.std_score),
        "max_tile": int(metrics.max_tile),
        "mean_moves": float(metrics.mean_moves),
        "elapsed_seconds": float(metrics.elapsed),
    }


def _evaluate_python(path: Path, games: int, seed: int | None) -> dict[str, Any]:
    from src.reproduce.agents.ntuple_agent import NtupleAgent
    from src.common.envs import Game2048Env
    from src.reproduce.models.serialization import load_checkpoint
    from src.reproduce.utils.evaluation import evaluate_agent

    value_fn, metadata = load_checkpoint(path)
    algorithm = str(metadata.get("algorithm", ""))
    if algorithm not in ALGORITHM_TO_MODE:
        stem = path.stem.lower()
        algorithm = next((name for name in config.ALGORITHMS if stem.startswith(name)), "")
    if algorithm not in ALGORITHM_TO_MODE:
        raise ValueError(f"cannot determine the algorithm of checkpoint {path}")
    agent = NtupleAgent(value_fn, mode=ALGORITHM_TO_MODE[algorithm], name=algorithm)
    env = Game2048Env()
    eval_seed = int(seed) if seed is not None else int(metadata.get("seed", config.SEED_BASE)) + config.EVAL_SEED_OFFSET
    started = time.perf_counter()
    result = evaluate_agent(agent, env, int(games), seed=eval_seed, progress=False)
    elapsed = time.perf_counter() - started
    return {
        "algorithm": algorithm,
        "label": config.ALGORITHM_LABELS.get(algorithm, algorithm),
        "checkpoint": str(path),
        "backend": "python",
        "games": int(result.num_games),
        "seed": int(eval_seed),
        "win_rate": float(result.win_rate),
        "mean_score": float(result.mean_score),
        "std_score": float(result.std_score),
        "max_tile": int(result.max_tile),
        "mean_moves": float(result.mean_moves),
        "elapsed_seconds": float(elapsed),
    }


def _print_table(results: list[dict[str, Any]]) -> None:
    header = ["Algorithm", "Winning rate", "Total score", "Std score", "Max tile", "Games", "Seed", "Time [s]"]
    rows = [
        [
            str(item["label"]),
            f"{item['win_rate']:.4f}",
            f"{item['mean_score']:.1f}",
            f"{item['std_score']:.1f}",
            str(item["max_tile"]),
            str(item["games"]),
            str(item["seed"]),
            f"{item['elapsed_seconds']:.2f}",
        ]
        for item in results
    ]
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))]
    print("  ".join(header[i].ljust(widths[i]) for i in range(len(header))))
    print("  ".join("-" * widths[i] for i in range(len(header))))
    for row in rows:
        print("  ".join(row[i].ljust(widths[i]) for i in range(len(header))))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.games <= 0:
        parser.error("--games must be positive")
    if args.list:
        return _list_models()
    if args.all and (args.checkpoint is not None or args.algorithm is not None):
        parser.error("--all cannot be combined with --checkpoint/--algorithm")
    if not args.all and args.checkpoint is None and args.algorithm is None:
        parser.error("specify --checkpoint, --algorithm or --all")

    config.ensure_output_dirs()
    evaluate = _evaluate_numba if args.backend == "numba" else _evaluate_python
    targets: list[tuple[str, Path]] = []
    if args.all:
        for algorithm in config.ALGORITHMS:
            targets.append((algorithm, _promoted_path(algorithm)))
    elif args.checkpoint is not None:
        targets.append(("", Path(args.checkpoint)))
    else:
        assert args.algorithm is not None
        targets.append((args.algorithm, _promoted_path(args.algorithm)))

    # For --all, evaluate every model on the same 1,000-game seed stream so the
    # comparison is paired; a single checkpoint defaults to its own eval seed.
    common_seed = args.seed
    if args.all and common_seed is None:
        common_seed = int(config.eval_seed(0))
    results: list[dict[str, Any]] = []
    for label, path in targets:
        if not path.exists():
            print(f"error: checkpoint not found: {path}", file=sys.stderr)
            return 1
        try:
            results.append(evaluate(path, args.games, common_seed))
        except Exception as error:
            print(f"error: evaluation of {path} failed: {error}", file=sys.stderr)
            return 1

    if not args.quiet:
        print()
        _print_table(results)
        print()

    payload: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "backend": args.backend,
        "results": results,
    }
    json_path: Path | None = args.json
    if json_path is None and args.all:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = config.EVAL_LOG_DIR / f"eval_all_{stamp}.json"
    if json_path is not None:
        json_path = Path(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        if not args.quiet:
            print(f"results saved: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())