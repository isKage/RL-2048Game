#!/usr/bin/env python3
"""Run the full experiment campaign (30 runs x 3 algorithms, 500k games).

By default this script runs every ``(algorithm, run)`` pair of the default
protocol in parallel subprocesses (``--workers``), resuming any interrupted or
pending run from its cache checkpoint, then aggregates the logs into
``outputs/logs/reproduce/training/summary.json`` + ``learning_curves.csv`` and promotes
the best final checkpoint of each method to ``outputs/checkpoints/reproduce/<alg>.npz``.

Each training subprocess is simply ``main/train.py``; the campaign is therefore
fully resumable: stopping it (Ctrl-C or crash) and re-running the same command
continues from the latest cache checkpoint of every run.

Examples
--------
Activate your environment first (``conda activate rl``), then from the project root.

Full experiment (30 runs of 500,000 games for the three algorithms)::

    python main/reproduce.py

Pilot (1 run per algorithm, 500,000 games)::

    python main/reproduce.py --runs 1 --workers 3

Quick smoke campaign::

    python main/reproduce.py --runs 2 --games 2000 --eval-interval 1000 \
        --curve-eval-games 20 --final-eval-games 50 --workers 2 \
        --checkpoint-dir /tmp/ckpt --log-dir /tmp/logs

Aggregate only (no training; e.g. after editing figures or re-promoting)::

    python main/reproduce.py --skip-training

Equivalent wrappers: ``bash scripts/reproduce.sh`` (macOS / Linux / Git Bash / WSL)
or ``.\\scripts\\reproduce.ps1`` (Windows PowerShell).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reproduce import config  # noqa: E402


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run / resume the full 2048 TD experiment campaign and aggregate the results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--algorithms", nargs="+", choices=list(config.ALGORITHMS), default=list(config.ALGORITHMS), help="algorithms to train/aggregate")
    parser.add_argument("--runs", type=int, default=config.NUM_RUNS, help="number of independent repetitions (runs 0..runs-1)")
    parser.add_argument("--run-ids", default=None, help="optional comma-separated run indices (overrides --runs)")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4), help="parallel training subprocesses")
    parser.add_argument("--games", type=int, default=config.TRAIN_GAMES, help="training games per run")
    parser.add_argument("--alpha", type=float, default=config.ALPHA, help="TD learning rate")
    parser.add_argument("--eval-interval", type=int, default=config.CURVE_EVAL_INTERVAL, help="learning-curve evaluation interval (training games)")
    parser.add_argument("--curve-eval-games", type=int, default=config.CURVE_EVAL_GAMES, help="games per learning-curve evaluation")
    parser.add_argument("--final-eval-games", type=int, default=config.EVAL_GAMES, help="games for the final evaluation")
    parser.add_argument("--chunk-games", type=int, default=config.TRAIN_CHUNK_GAMES, help="training games per Numba batch call")
    parser.add_argument("--checkpoint-dir", type=Path, default=config.CHECKPOINT_DIR, help="checkpoint output directory")
    parser.add_argument("--log-dir", type=Path, default=config.TRAIN_LOG_DIR, help="training log directory")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="ignore existing cache checkpoints and start every run from scratch")
    parser.add_argument("--skip-training", action="store_true", help="do not launch training; only aggregate existing logs")
    parser.add_argument("--no-promote", dest="promote", action="store_false", help="do not copy the best final checkpoints to outputs/checkpoints/reproduce/<algorithm>.npz")
    parser.add_argument("--retries", type=int, default=1, help="number of automatic resume-retries for a failed run")
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="scheduler poll interval")
    parser.add_argument("--dry-run", action="store_true", help="print the planned jobs and exit")
    parser.set_defaults(resume=True, promote=True)
    return parser


# ---------------------------------------------------------------------------
# Job scheduling helpers
# ---------------------------------------------------------------------------
@dataclass
class Job:
    algorithm: str
    run: int
    attempt: int = 1
    proc: subprocess.Popen[bytes] | None = None
    console_path: Path = field(default_factory=Path)
    started_at: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.algorithm} run{self.run:02d}"


def _run_json_path(log_dir: Path, algorithm: str, run: int) -> Path:
    return log_dir / f"{algorithm}_run{run:02d}.json"


def _is_completed(log_dir: Path, algorithm: str, run: int, games: int) -> bool:
    path = _run_json_path(log_dir, algorithm, run)
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, ValueError):
        return False
    final = data.get("final")
    return (
        str(data.get("status")) == "completed"
        and isinstance(final, dict)
        and int(final.get("trained_games", 0)) >= int(games)
    )


def _parse_run_ids(args: argparse.Namespace) -> list[int]:
    if args.run_ids:
        runs = sorted({int(part.strip()) for part in str(args.run_ids).split(",") if part.strip()})
        if any(run < 0 for run in runs):
            raise ValueError("run indices must be >= 0")
        return runs
    if args.runs <= 0:
        raise ValueError("--runs must be positive")
    return list(range(int(args.runs)))


def _build_command(args: argparse.Namespace, job: Job) -> list[str]:
    script = Path(__file__).resolve().parent / "train.py"
    command = [
        sys.executable,
        "-u",
        str(script),
        "--algorithm", job.algorithm,
        "--run", str(job.run),
        "--games", str(args.games),
        "--alpha", str(args.alpha),
        "--eval-interval", str(args.eval_interval),
        "--curve-eval-games", str(args.curve_eval_games),
        "--final-eval-games", str(args.final_eval_games),
        "--chunk-games", str(args.chunk_games),
        "--checkpoint-dir", str(args.checkpoint_dir),
        "--log-dir", str(args.log_dir),
    ]
    if args.resume:
        command.append("--resume")
    return command


def _start_job(args: argparse.Namespace, job: Job, log_dir: Path) -> None:
    job.console_path = log_dir / f"{job.algorithm}_run{job.run:02d}.console.log"
    job.console_path.parent.mkdir(parents=True, exist_ok=True)
    handle = job.console_path.open("ab")
    job.started_at = time.perf_counter()
    job.proc = subprocess.Popen(
        _build_command(args, job),
        cwd=str(config.PROJECT_ROOT),
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    handle.close()


def _format_table(rows: Sequence[Sequence[str]]) -> str:
    header = ["Algorithm", "Winning rate", "Total score", "CPU time [s]"]
    widths = [max(len(header[i]), *(len(str(row[i])) for row in rows)) if rows else len(header[i]) for i in range(4)]
    lines = ["  ".join(str(header[i]).ljust(widths[i]) for i in range(4)), "  ".join("-" * widths[i] for i in range(4))]
    for row in rows:
        lines.append("  ".join(str(row[i]).ljust(widths[i]) for i in range(4)))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Campaign running
# ---------------------------------------------------------------------------
def run_campaign(args: argparse.Namespace) -> int:
    config.ensure_output_dirs()
    log_dir = Path(args.log_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_ids = _parse_run_ids(args)
    jobs: list[Job] = []
    # Round-robin over algorithms (run-major order) so that the slow TD-state
    # runs start immediately instead of waiting behind all fast Q-learning runs.
    for run in run_ids:
        for algorithm in args.algorithms:
            if args.resume and _is_completed(log_dir, algorithm, run, args.games):
                continue
            jobs.append(Job(algorithm=algorithm, run=run))

    total_planned = len(args.algorithms) * len(run_ids)
    print(f"campaign: algorithms={list(args.algorithms)} runs={run_ids[0]}..{run_ids[-1]} ({len(run_ids)})")
    print(f"protocol: games={args.games} alpha={args.alpha} eval_interval={args.eval_interval} "
          f"curve_eval_games={args.curve_eval_games} final_eval_games={args.final_eval_games}")
    print(f"outputs : checkpoints={checkpoint_dir} logs={log_dir}")
    print(f"jobs    : {len(jobs)} to run / {total_planned} planned ({total_planned - len(jobs)} already complete), workers={args.workers}")
    if args.dry_run:
        for job in jobs:
            print("  ", " ".join(_build_command(args, job)))
        return 0

    failures: list[Job] = []
    if not args.skip_training and jobs:
        pending = list(jobs)
        running: list[Job] = []
        started = time.perf_counter()
        finished_count = 0
        try:
            while pending or running:
                while pending and len(running) < max(1, int(args.workers)):
                    job = pending.pop(0)
                    _start_job(args, job, log_dir)
                    running.append(job)
                    print(f"[campaign] start {job.label} (attempt {job.attempt}) -> {job.console_path.name}", flush=True)
                time.sleep(max(0.2, float(args.poll_seconds)))
                for job in list(running):
                    assert job.proc is not None
                    code = job.proc.poll()
                    if code is None:
                        continue
                    running.remove(job)
                    wall = time.perf_counter() - job.started_at
                    if code != 0 and job.attempt <= int(args.retries):
                        print(f"[campaign] RETRY {job.label} (rc={code}, wall={wall:.1f}s) attempt {job.attempt + 1}", flush=True)
                        pending.insert(0, Job(algorithm=job.algorithm, run=job.run, attempt=job.attempt + 1))
                        continue
                    if code != 0:
                        failures.append(job)
                        print(f"[campaign] FAILED {job.label} rc={code} after {wall:.1f}s; see {job.console_path}", flush=True)
                    else:
                        finished_count += 1
                        print(f"[campaign] done {job.label} in {wall:.1f}s ({finished_count}/{len(jobs)})", flush=True)
        except KeyboardInterrupt:
            print("\ncampaign interrupted: stopping training subprocesses (cache checkpoints are kept for resume)...", flush=True)
            for job in running:
                if job.proc is not None and job.proc.poll() is None:
                    job.proc.terminate()
            deadline = time.perf_counter() + 10.0
            for job in running:
                if job.proc is None:
                    continue
                try:
                    job.proc.wait(timeout=max(0.1, deadline - time.perf_counter()))
                except subprocess.TimeoutExpired:
                    job.proc.kill()
            print("campaign stopped; re-run the same command to resume.", flush=True)
            return 130
        elapsed = time.perf_counter() - started
        print(f"campaign training phase finished in {elapsed:.1f}s; failures={len(failures)}")
        if failures:
            print("failed jobs: " + ", ".join(job.label for job in failures))
            print("re-run the same command to resume/retry them.")
            return 1
    elif args.skip_training:
        print("skipping training (--skip-training); aggregating existing logs only.")

    from src.reproduce.training.campaign import aggregate_campaign

    result = aggregate_campaign(
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
        algorithms=list(args.algorithms),
        runs=run_ids,
        promote=bool(args.promote),
    )
    print()
    print("=" * 78)
    print("2048 n-tuple TD experiment - summary (alpha = 0.0025, final evaluation)")
    print("=" * 78)
    print(_format_table(result["table"]["rows"]))
    print()
    print(f"completed runs : {result['completed_runs']}")
    print(f"summary json   : {result['summary_path']}")
    print(f"learning curves: {result['learning_curves_csv']}")
    for promotion in result["promotions"]:
        if promotion.get("promoted"):
            print(f"promoted model : {promotion['algorithm']} <- run {promotion.get('selected_run')} -> {promotion['promoted']}")
        else:
            print(f"promotion      : {promotion['algorithm']} skipped ({promotion.get('reason')})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.games <= 0:
        parser.error("--games must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    try:
        return run_campaign(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())