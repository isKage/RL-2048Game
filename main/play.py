#!/usr/bin/env python3
"""Start the 2048 glassmorphism web UI with the trained RL models wired in.

The game itself lives in ``GAME/`` and can run standalone (``python GAME/run.py``).
Here we build a policy provider and inject it into the GAME server: by default
:class:`src.serving.policy_provider.RLModelProvider` exposes the checkpoints in
``outputs/checkpoints/*.npz`` to the UI, which lets you switch between manual
play and auto mode (pick a trained model, drag the move-speed slider, switch
models or modes at any time) without the GAME package importing anything from
``src/``.  A custom provider (e.g. a new model you wrote) can be plugged in with
``--provider package.module:attribute``; see README section "接入你自己的模型".

Examples
--------
Activate your environment first, then run from the project root::

    conda activate rl
    python main/play.py --port 8000
    python main/play.py --port 8000 --open-browser
    python main/play.py --checkpoint-dir outputs/checkpoints --port 8090
    python main/play.py --provider my_package.provider:create_provider --port 8000

Equivalent wrappers: ``bash scripts/play.sh`` (macOS / Linux / Git Bash / WSL)
or ``.\\scripts\\play.ps1`` (Windows PowerShell).
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


def _load_provider(spec: str) -> Any:
    """Load a custom ``PolicyProvider`` from ``module:attribute``.

    ``attribute`` may be a provider object or a zero-argument callable returning
    one.  The provider must implement the GAME ``PolicyProvider`` protocol:
    ``list_models()``, ``select_model(model_id)`` and ``choose_action(game)``.
    """
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name.strip() or not attribute.strip():
        raise ValueError(
            "--provider must look like 'package.module:attribute' "
            "(e.g. my_models.provider:create_provider)"
        )
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    module = importlib.import_module(module_name.strip())
    try:
        obj = getattr(module, attribute.strip())
    except AttributeError as error:
        raise ValueError(
            f"provider attribute {attribute.strip()!r} not found in module {module_name.strip()!r}"
        ) from error
    if isinstance(obj, type) or not (hasattr(obj, "list_models") and hasattr(obj, "choose_action")):
        if callable(obj):
            obj = obj()
    if not (hasattr(obj, "list_models") and hasattr(obj, "choose_action")):
        raise TypeError(
            f"provider {spec!r} must provide list_models(), select_model() and "
            "choose_action() (the GAME PolicyProvider protocol)"
        )
    return obj


def build_parser() -> argparse.ArgumentParser:
    defaults = config.PLAY_DEFAULTS
    parser = argparse.ArgumentParser(
        description="Run the 2048 game web UI with trained RL models selectable in auto mode.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=defaults["host"], help="bind address")
    parser.add_argument("--port", type=int, default=defaults["port"], help="port (0 picks a free port)")
    parser.add_argument("--open-browser", action="store_true", help="open the UI in the default browser")
    parser.add_argument("--seed", type=int, default=None, help="initial game RNG seed (optional)")
    parser.add_argument("--checkpoint-dir", type=Path, default=config.CHECKPOINT_DIR, help="directory scanned for trained *.npz models")
    parser.add_argument("--provider", default=None, metavar="MODULE:ATTR", help="load a custom GAME PolicyProvider (callable or object) instead of scanning checkpoints; lets you plug in other models")
    parser.add_argument("--no-models", action="store_true", help="start without RL models (manual play only)")
    parser.add_argument("--quiet", action="store_true", help="suppress HTTP request logs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.no_models and args.provider:
        parser.error("--no-models and --provider are mutually exclusive")
    config.ensure_output_dirs()
    try:
        from GAME.server import run_server
    except Exception as error:  # pragma: no cover - GAME package must be present
        print(f"error: could not import the GAME web server: {error}", file=sys.stderr)
        return 1

    provider = None
    provider_source: str | None = None
    if args.provider:
        try:
            provider = _load_provider(str(args.provider))
            provider_source = f"custom provider: {args.provider}"
        except Exception as error:
            print(f"error: could not load custom provider {args.provider!r}: {error}", file=sys.stderr)
            return 1
    elif not args.no_models:
        try:
            from src.serving.policy_provider import RLModelProvider

            provider = RLModelProvider(checkpoint_dir=Path(args.checkpoint_dir))
            provider_source = f"checkpoint directory: {Path(args.checkpoint_dir)}"
        except Exception as error:  # pragma: no cover - defensive wiring
            print(f"warning: RL models disabled ({error}); manual play still works.", file=sys.stderr)
            provider = None

    if provider is not None:
        try:
            models = provider.list_models()
        except Exception as error:  # pragma: no cover - defensive wiring
            models = []
            print(f"warning: model discovery failed: {error}", file=sys.stderr)
        names = ", ".join(str(model.get("name") or model.get("id")) for model in models)
        if models:
            print(f"RL models available: {names}")
            if provider_source:
                print(provider_source)
        else:
            if args.provider:
                print(f"warning: custom provider {args.provider!r} returned no models;")
                print("         auto mode will be unavailable; manual play still works.")
            else:
                print("warning: no trained models found in " + str(Path(args.checkpoint_dir)))
                print("         auto mode will be unavailable until a model is promoted, e.g.:")
                print("           python main/train.py --algorithm td-afterstate --run 0 --promote")
                print("           # or run the full experiment: python main/reproduce.py")
        if getattr(provider, "skipped", None):
            for item in provider.skipped:  # pragma: no cover - diagnostics only
                print(f"warning: skipped checkpoint {item.get('path')}: {item.get('reason')}", file=sys.stderr)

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
        print(f"error: could not start the web server on {args.host}:{args.port}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())