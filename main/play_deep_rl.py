#!/usr/bin/env python3
"""Start the existing 2048 GAME web UI with the Deep RL (FC-CNN) models.

This is an *add-only* entry point: the 2014 UI (``GAME/``), ``main/play.py``
and the original ``RLModelProvider`` are untouched.  The Deep RL checkpoints
written by ``main/train_deep_rl.py`` are exposed through
:class:`src.deep_rl.ui_adapter.DeepRLModelProvider`, which implements the same
duck-typed ``GAME.server.PolicyProvider`` protocol used by ``main/play.py``.
The existing browser UI is then reused as-is: pick ``FC-CNN+TD-Afterstate`` or
``FC-CNN+Double DQN`` on the model card, switch to auto mode and watch it play.

Checkpoints are discovered as ``<checkpoint-root>/<method>/final.pt`` (default
root: ``outputs/checkpoints/deep-rl`` under the project root).  A single
``.pt`` file or a run directory containing ``final.pt`` can also be passed to
``--checkpoint-root``.  Weights are loaded lazily on first use, not at startup.

Examples
--------
Activate the environment first (``pip install -r requirements.txt -r
requirements-deep-rl.txt``), then run from the project root::

    python main/play_deep_rl.py --port 8000
    python main/play_deep_rl.py --port 8000 --open-browser
    python main/play_deep_rl.py --checkpoint-root outputs/checkpoints/deep-rl
    python main/play_deep_rl.py --port 8000 --no-models       # manual play only

Equivalent wrappers: ``bash scripts/play_deep_rl.sh`` (macOS / Linux / Git Bash
/ WSL) or ``.\\scripts\\play_deep_rl.ps1`` (Windows PowerShell).
The same provider can be plugged into the original entry point with::

    python main/play.py --provider src.deep_rl.ui_adapter:create_provider --port 8000

If the checkpoint root is missing or contains no usable models, a friendly
message is printed and the UI still starts for manual play (auto mode is simply
unavailable until a model has been trained).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: Keep in sync with ``src.deep_rl.ui_adapter.DEFAULT_CHECKPOINT_ROOT``; defined
#: locally so ``--help`` works without importing torch or the Deep RL package.
DEFAULT_CHECKPOINT_ROOT = PROJECT_ROOT / "outputs" / "checkpoints" / "deep-rl"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the existing 2048 GAME web UI with the Deep RL (FC-CNN) checkpoints "
            "selectable in auto mode. The UI itself is the unchanged 2014 GAME/ app."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Checkpoints are scanned as <root>/*/final.pt (also <root>/*.pt or a single "
            ".pt file). If no model is found the UI still starts for manual play."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="bind address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port (0 picks a free port)")
    parser.add_argument("--open-browser", action="store_true", help="open the UI in the default browser")
    parser.add_argument("--seed", type=int, default=None, help="initial game RNG seed (optional)")
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help=(
            "Deep RL checkpoint root (scans <root>/*/final.pt), a single .pt file, or a run "
            "directory containing final.pt; default: outputs/checkpoints/deep-rl under the "
            "project root (the DEEP_RL_CHECKPOINT_ROOT environment variable also overrides it)"
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device for inference ('cpu' is fastest to start and deterministic for UI play)",
    )
    parser.add_argument(
        "--no-models",
        action="store_true",
        help="start without Deep RL models (manual play only; skips loading torch)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress HTTP request logs")
    return parser


def _print_skipped(provider: object) -> None:
    for item in getattr(provider, "skipped", None) or []:
        if isinstance(item, dict):
            print(
                f"warning: skipped checkpoint {item.get('path')}: {item.get('reason')}",
                file=sys.stderr,
            )


def build_provider(args: argparse.Namespace) -> object | None:
    """Create the Deep RL provider (``None`` when ``--no-models``).

    Import errors (e.g. torch not installed) are reported as a warning so the
    UI can still start in manual-only mode.
    """
    if args.no_models:
        return None
    try:
        from src.deep_rl.ui_adapter import DeepRLModelProvider

        return DeepRLModelProvider(checkpoint_root=args.checkpoint_root, device=args.device)
    except Exception as error:  # pragma: no cover - defensive wiring (missing torch etc.)
        print(
            f"warning: Deep RL models unavailable ({type(error).__name__}: {error}); "
            "manual play still works.",
            file=sys.stderr,
        )
        return None


def _report_models(provider: object, args: argparse.Namespace) -> None:
    """Print which Deep RL models were found (or a friendly no-model hint)."""
    if args.no_models:
        print("Deep RL models disabled (--no-models); manual play only.")
        return
    if provider is None:
        return
    try:
        models = provider.list_models()  # type: ignore[attr-defined]
    except Exception as error:  # pragma: no cover - defensive wiring
        print(f"warning: Deep RL model discovery failed ({error}); manual play still works.", file=sys.stderr)
        return
    if models:
        names = ", ".join(str(model.get("name") or model.get("id")) for model in models)
        print(f"Deep RL models available: {names}")
        print(f"checkpoint root: {getattr(provider, 'checkpoint_root', args.checkpoint_root or DEFAULT_CHECKPOINT_ROOT)}")
        _print_skipped(provider)
        return
    root = getattr(provider, "checkpoint_root", args.checkpoint_root or DEFAULT_CHECKPOINT_ROOT)
    print(f"warning: no Deep RL models found under {root}")
    print("         auto mode will be unavailable; manual play still works.")
    print("         train a model first, e.g. bash scripts/train_deep_rl.sh all")
    print("         (or pass --checkpoint-root <dir-or-final.pt>; the 2014 UI entry stays unchanged).")
    _print_skipped(provider)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        from GAME.server import run_server
    except Exception as error:  # pragma: no cover - GAME package must be present
        print(f"error: could not import the GAME web server: {error}", file=sys.stderr)
        return 1

    provider = build_provider(args)
    _report_models(provider, args)

    try:
        return int(
            run_server(
                provider=provider,
                host=str(args.host),
                port=int(args.port),
                open_browser=bool(args.open_browser),
                seed=args.seed,
                quiet=bool(args.quiet),
            )
        )
    except KeyboardInterrupt:
        print("\nserver stopped.")
        return 130
    except OSError as error:
        print(
            f"error: could not start the web server on {args.host}:{args.port}: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
