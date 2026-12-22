#!/usr/bin/env python3
"""Start the unified 2048 web UI with all seven trained RL models wired in.

The game itself lives in ``GAME/`` and can run standalone (``python GAME/run.py``).
This entry point builds the unified :class:`src.integration.adapters.UnifiedModelProvider`
and injects it into the GAME server.  The provider exposes exactly the seven
completed models recorded in :mod:`src.integration.model_registry`, grouped in
the UI as ``Reproduce (2014)`` (Q-Learning, TD-State, TD-Afterstate),
``Deep RL`` (FC-CNN+TD-Afterstate, FC-CNN+Double DQN) and
``Post-Decision TD (500k)`` (TD-Afterstate, Coupled Dual-TD).  You can switch between
manual play and auto mode (pick a trained model, adjust the move-speed slider,
pause/resume, switch models or modes at any time).  A custom provider can still
be plugged in with ``--provider package.module:attribute``.

Examples
--------
Activate your environment first, then run from the project root::

    conda activate rl
    python main/play.py --port 8000
    python main/play.py --port 8000 --open-browser
    python main/play.py --no-models --port 8000              # manual play only
    python main/play.py --provider my_package.provider:create_provider --port 8000

The same entry point also works as a module from the project root::

    python -m main.play --port 8000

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

from src.reproduce import config  # noqa: E402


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


def _resolve_reproduce_checkpoint_dir(path: Path) -> Path:
    """Accept the pre-migration ``outputs/checkpoints`` directory as an alias.

    The three 2014 checkpoints now live in ``outputs/checkpoints/reproduce``.
    If the caller passes the legacy root (no ``*.npz`` files directly inside,
    but a ``reproduce/`` subdirectory exists), use that subdirectory.
    """
    candidate = Path(path)
    try:
        if candidate.is_dir():
            top_level_npz = [p for p in candidate.iterdir() if p.is_file() and p.suffix.lower() == ".npz"]
            legacy = candidate / "reproduce"
            if not top_level_npz and legacy.is_dir():
                return legacy
    except OSError:
        pass
    return candidate


def build_parser() -> argparse.ArgumentParser:
    defaults = config.PLAY_DEFAULTS
    parser = argparse.ArgumentParser(
        description=(
            "Run the 2048 game web UI with all seven trained RL models selectable in auto mode "
            "(Reproduce (2014), Deep RL and Post-Decision TD (500k) groups)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=defaults["host"], help="bind address")
    parser.add_argument("--port", type=int, default=defaults["port"], help="port (0 picks a free port)")
    parser.add_argument("--open-browser", action="store_true", help="open the UI in the default browser")
    parser.add_argument("--seed", type=int, default=None, help="initial game RNG seed (optional)")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help=(
            "override the reproduce checkpoint directory "
            "(default: outputs/checkpoints/reproduce; the legacy outputs/checkpoints path "
            "is mapped to its reproduce/ subdirectory)"
        ),
    )
    parser.add_argument("--provider", default=None, metavar="MODULE:ATTR", help="load a custom GAME PolicyProvider (callable or object) instead of the unified registry provider")
    parser.add_argument("--device", default="cpu", help="torch device for Deep RL inference ('cpu' is fastest to start and deterministic for UI play)")
    parser.add_argument("--no-models", action="store_true", help="start without RL models (manual play only)")
    parser.add_argument("--quiet", action="store_true", help="suppress HTTP request logs")
    return parser


def _print_model_summary(provider: Any) -> None:
    """Print the discovered models grouped by branch (plus unavailable reasons)."""
    try:
        models = provider.list_models()
    except Exception as error:  # pragma: no cover - defensive wiring
        print(f"warning: model discovery failed: {error}", file=sys.stderr)
        return
    available = [model for model in models if model.get("available", True)]
    unavailable = [model for model in models if not model.get("available", True)]
    if available:
        parts: list[str] = []
        for group in ("Reproduce (2014)", "Deep RL", "Post-Decision TD (500k)"):
            names = [
                str(model.get("name") or model.get("id"))
                for model in available
                if str(model.get("group") or "") == group
            ]
            if names:
                parts.append(f"{group}: {', '.join(names)}")
        rest = [
            str(model.get("name") or model.get("id"))
            for model in available
            if str(model.get("group") or "") not in ("Reproduce (2014)", "Deep RL", "Post-Decision TD (500k)")
        ]
        if rest:
            parts.append("Other: " + ", ".join(rest))
        print("RL models available: " + " | ".join(parts))
    else:
        print("warning: no trained models found in the registry checkpoint locations")
        print("         auto mode will be unavailable until a model is promoted, e.g.:")
        print("           python main/train.py --algorithm td-afterstate --run 0 --promote")
        print("           # or run the full experiment: python main/reproduce.py")
    for model in unavailable:
        print(
            f"warning: model {model.get('id')!r} unavailable: {model.get('error', 'unknown reason')}",
            file=sys.stderr,
        )
    for item in getattr(provider, "skipped", None) or []:  # pragma: no cover - diagnostics only
        if isinstance(item, dict) and item.get("path") and item.get("reason"):
            if not any(str(item.get("path", "")) == str(model.get("path", "")) for model in unavailable):
                print(f"warning: skipped checkpoint {item.get('path')}: {item.get('reason')}", file=sys.stderr)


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
            from src.integration.adapters import UnifiedModelProvider

            checkpoint_dir = (
                _resolve_reproduce_checkpoint_dir(args.checkpoint_dir)
                if args.checkpoint_dir is not None
                else None
            )
            provider = UnifiedModelProvider(
                device=str(args.device),
                reproduce_checkpoint_dir=checkpoint_dir,
            )
            provider_source = "unified registry: Reproduce (2014) + Deep RL + Post-Decision TD (500k) (seven trained models)"
        except Exception as error:  # pragma: no cover - defensive wiring
            print(f"warning: RL models disabled ({error}); manual play still works.", file=sys.stderr)
            provider = None

    if provider is not None:
        _print_model_summary(provider)
        if provider_source:
            print(provider_source)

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
