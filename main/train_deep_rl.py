#!/usr/bin/env python3
"""Formal Deep RL training entry point (FC-CNN + TD-afterstate / Double DQN).

Each method runs **exactly once** for 500,000 training games on the fixed
configuration in ``configs/deep_rl/``.  The entry point refuses to overwrite a
completed formal run; use ``--resume`` to continue the *same* interrupted run
from its latest checkpoint (same seed, counters, optimizer, RNG and buffer).

Examples (activate ``rl`` environment first, run from the project root)::

    python -m main.train_deep_rl --method fc_cnn_td_afterstate \\
        --config configs/deep_rl/fc_cnn_td_afterstate.yaml
    python -m main.train_deep_rl --method fc_cnn_double_dqn \\
        --config configs/deep_rl/fc_cnn_double_dqn.yaml
    python -m main.train_deep_rl --method all            # A then B (one run each)
    python -m main.train_deep_rl --method fc_cnn_double_dqn --resume

There is intentionally no option to force a fresh run over an existing
checkpoint and no CLI flag to change the fixed hyper-parameters.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl import METHODS  # noqa: E402
from src.deep_rl.config_io import config_path_for, load_config, resolve_paths  # noqa: E402
from src.deep_rl.trainers import create_trainer  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the Deep RL extensions (FC-CNN+TD-afterstate / FC-CNN+Double DQN): "
            "one formal run x 500,000 training games per method, fixed config, resumable."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--method",
        choices=[*METHODS, "all"],
        default="all",
        help="which method to train (or 'all' = both, sequentially)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config path (only for a single --method; defaults to configs/deep_rl/<method>.yaml)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume the same unfinished run from cache/latest.pt (never creates a new run)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="torch device (auto = cuda when available)",
    )
    parser.add_argument(
        "--no-graph",
        action="store_true",
        help="disable CUDA graph capture (debug / CPU fallback)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-checkpoint console lines")
    return parser


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("error: --device cuda requested but CUDA is not available")
        return "cuda"
    if requested == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _run_one(
    method: str,
    args: argparse.Namespace,
    *,
    allow_skip_completed: bool,
) -> int:
    """Train one method.  Returns 0 on completion/skip, 2 on refusal."""
    config_path = Path(args.config) if args.config else config_path_for(method)
    cfg = load_config(method, config_path)
    paths = resolve_paths(cfg)
    final_checkpoint = Path(paths["final_checkpoint"])
    cache_dir = Path(paths["cache_dir"])
    log_dir = Path(paths["log_dir"])

    if final_checkpoint.exists():
        message = (
            f"[{method}] formal run already COMPLETED ({final_checkpoint} exists); "
            "refusing to train it again (completed formal results are never overwritten)."
        )
        if allow_skip_completed:
            print(message + " Skipping.", flush=True)
            return 0
        print("error: " + message, file=sys.stderr)
        return 2

    partial = sorted(cache_dir.glob("*.pt")) if cache_dir.exists() else []
    if partial and not args.resume:
        print(
            f"error: [{method}] found unfinished run checkpoints in {cache_dir} "
            f"(e.g. {partial[0].name}). Re-run with --resume to continue the SAME run; "
            "a new formal run is never started over existing checkpoints.",
            file=sys.stderr,
        )
        return 2

    resume = bool(args.resume)
    if resume and not partial:
        print(
            f"[{method}] --resume requested but no checkpoint exists yet; starting the fresh run once.",
            flush=True,
        )
    if resume and final_checkpoint.exists():  # already handled above
        return 2

    device = _resolve_device(args.device)
    use_graph = (not args.no_graph) and device == "cuda"
    try:
        trainer = create_trainer(
            method,
            cfg,
            config_path=str(config_path),
            device=device,
            use_graph=use_graph,
            resume=resume,
            quiet=bool(args.quiet),
        )
        trainer.train()
    except SystemExit:
        raise
    except Exception:
        print(f"error: [{method}] training failed:", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config is not None and args.method == "all":
        parser.error("--config can only be used with a single --method")
    if args.method == "all":
        exit_code = 0
        for method in METHODS:
            code = _run_one(method, args, allow_skip_completed=True)
            exit_code = max(exit_code, code)
            if code != 0:
                break
        return exit_code
    return _run_one(args.method, args, allow_skip_completed=False)


if __name__ == "__main__":
    raise SystemExit(main())
