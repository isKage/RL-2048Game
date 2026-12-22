#!/usr/bin/env python3
"""CLI for the post-decision TD experiments (TD-Afterstate + Coupled Dual-TD).

Examples
--------
One-click reproduction of the whole 25,000-game preliminary study::

    conda activate rl
    python -m main.post_decision all

Individual commands::

    python -m main.post_decision train --method td_afterstate --resume
    python -m main.post_decision train --method td_coupled_dual --resume
    python -m main.post_decision evaluate --method td_coupled_dual
    python -m main.post_decision report
    python -m main.post_decision status

The command is resume-aware: an interrupted run continues from the latest
interval checkpoint under outputs/checkpoints/post_decision/<method>/latest.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.post_decision import config  # noqa: E402
from src.post_decision.checkpoint import load_checkpoint, read_metadata  # noqa: E402
from src.post_decision.report import build_summary, plot_all  # noqa: E402
from src.post_decision.trainer import (  # noqa: E402
    PostDecisionTrainer,
    evaluate_checkpoint,
    evaluate_weights,
    write_json_atomic,
)

METHOD_CHOICES = ("td_afterstate", "td_coupled_dual", "both", "all")


def _resolve_methods(value: str) -> list[str]:
    if value in ("both", "all"):
        return list(config.METHODS)
    return [value]


def _configured_games(method: str, games: int | None) -> int:
    cfg = config.get_config(method)
    return int(cfg.games if games is None else games)


def cmd_train(args: argparse.Namespace) -> int:
    for method in _resolve_methods(args.method):
        cfg = config.get_config(method)
        if args.games is not None and int(args.games) != cfg.games:
            cfg = replace(cfg, games=int(args.games))
        trainer = PostDecisionTrainer(cfg, resume=bool(args.resume), verbose=not args.quiet)
        summary = trainer.run()
        final = summary.get("final_eval") or {}
        print(
            f"[{method}] trained_games={summary['trained_games']} "
            f"completed={summary['completed']} "
            f"win_rate={final.get('win_rate', float('nan')):.4f} "
            f"mean_score={final.get('mean_score', float('nan')):.1f}"
        )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    for method in _resolve_methods(args.method):
        cfg = config.get_config(method)
        if args.checkpoint:
            path = Path(args.checkpoint)
        else:
            path = config.latest_checkpoint_path(method)
        if not path.exists():
            print(f"[{method}] latest checkpoint not found: {path}", file=sys.stderr)
            continue
        num_games = int(args.games if args.games is not None else cfg.eval_games)
        seed = int(args.seed if args.seed is not None else cfg.eval_seed)
        metrics = evaluate_checkpoint(path, num_games=num_games, seed=seed)
        output_path = config.EVAL_LOG_DIR / f"{method}_final_eval.json"
        payload = dict(metrics)
        payload.update(
            {
                "label": cfg.label,
                "trained_games": int(metrics.get("trained_games", cfg.games)),
                "eval_games": num_games,
                "eval_seed": seed,
                "checkpoint_latest": str(path),
                "re_evaluated": True,
            }
        )
        if num_games == cfg.eval_games and seed == cfg.eval_seed:
            write_json_atomic(output_path, payload)
            print(f"[{method}] wrote {output_path}")
        print(
            f"[{method}] eval {num_games} games @ seed {seed}: "
            f"win_rate={metrics['win_rate']:.4f} mean_score={metrics['mean_score']:.1f} "
            f"max_tile={metrics['max_tile']} mean_moves={metrics['mean_moves']:.1f}"
        )
        print(json.dumps(metrics.get("max_tile_distribution", []), ensure_ascii=False))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    summary = plot_all(write_summary=True) if not args.no_plot else build_summary(write=True)
    print(f"[report] wrote {config.LOG_DIR / 'summary.json'}")
    for row in summary["comparison"]:
        print(
            f"  {row['label']:<16s} win={row['win_rate'] * 100:6.2f}% "
            f"score={row['mean_score']:9.1f} max_tile={row['max_tile']:>5d} "
            f"cpu={row['cpu_time_seconds']:7.1f}s"
        )
    if not args.no_plot:
        print(f"[report] wrote figures under {config.FIGURE_DIR}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    for method in config.METHODS:
        cfg = config.get_config(method)
        if args.games is not None and int(args.games) != cfg.games:
            cfg = replace(cfg, games=int(args.games))
        trainer = PostDecisionTrainer(cfg, resume=not bool(args.fresh), verbose=not args.quiet)
        summary = trainer.run()
        final = summary.get("final_eval") or {}
        print(
            f"[all] {method}: trained_games={summary['trained_games']} "
            f"completed={summary['completed']} win_rate={final.get('win_rate', float('nan')):.4f} "
            f"mean_score={final.get('mean_score', float('nan')):.1f}"
        )
    summary = plot_all(write_summary=True)
    print(f"[all] summary: {config.LOG_DIR / 'summary.json'}")
    print(f"[all] figures: {config.FIGURE_DIR}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    for method in config.METHODS:
        cfg = config.get_config(method)
        resume_path = config.resume_checkpoint_path(method)
        latest_path = config.latest_checkpoint_path(method)
        status = "not started"
        trained = 0
        if resume_path.exists():
            try:
                meta = read_metadata(resume_path)
                trained = int(meta.get("trained_games", 0))
                status = "completed" if meta.get("status") == "completed" else "in progress"
            except Exception as exc:  # noqa: BLE001
                status = f"unreadable ({exc})"
        print(
            f"{method:<16s} target={cfg.games:>6d} trained={trained:>6d} status={status:<12s} "
            f"interval={resume_path.exists()} latest={latest_path.exists()}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m main.post_decision",
        description=(
            "Post-Decision State TD and Coupled Dual-TD: 25,000-game preliminary experiments "
            "(17 x 4-tuple n-tuple networks, alpha=0.0025, epsilon=0, shared seeds)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train one/both methods (resume-aware)")
    p_train.add_argument("--method", choices=METHOD_CHOICES, default="both")
    p_train.add_argument("--games", type=int, default=None, help="override training games")
    p_train.add_argument("--resume", action="store_true", help="resume from latest interval checkpoint")
    p_train.add_argument("--quiet", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="evaluate the latest usable checkpoints")
    p_eval.add_argument("--method", choices=METHOD_CHOICES, default="both")
    p_eval.add_argument("--games", type=int, default=None)
    p_eval.add_argument("--seed", type=int, default=None)
    p_eval.add_argument("--checkpoint", default=None, help="explicit checkpoint path (single method)")
    p_eval.set_defaults(func=cmd_evaluate)

    p_report = sub.add_parser("report", help="build summary JSON/CSV + learning-curve figures")
    p_report.add_argument("--no-plot", action="store_true")
    p_report.set_defaults(func=cmd_report)

    p_all = sub.add_parser("all", help="one-click: train both (resume) + evaluate + report")
    p_all.add_argument("--games", type=int, default=None, help="override training games")
    p_all.add_argument("--fresh", action="store_true", help="ignore existing checkpoints and retrain")
    p_all.add_argument("--quiet", action="store_true")
    p_all.set_defaults(func=cmd_all)

    p_status = sub.add_parser("status", help="show post_decision checkpoint status")
    p_status.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
