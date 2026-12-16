#!/usr/bin/env python3
"""Launch the standalone 2048 game UI (manual play, standard library only).

The GAME/ package is deliberately isolated from ``src/``: this entrypoint runs
with no RL dependencies at all.  For auto play with trained RL models, inject a
``PolicyProvider`` from the project entrypoint (``main/play.py``)::

    from GAME.server import run_server
    run_server(provider=my_provider, host="127.0.0.1", port=8000, open_browser=True)

Examples
--------
::

    python GAME/run.py                              # http://127.0.0.1:8000/
    python -m GAME.run --port 8765                  # same, module form
    python GAME/run.py --port 0                     # pick a free port
    python GAME/run.py --port 9000 --open-browser   # open the default browser
    python GAME/run.py --seed 42                    # deterministic games

Options
-------
``--host`` / ``--port``
    Bind address; ``--port 0`` lets the OS choose a free port (printed on start).
``--open-browser``
    Open the URL in the default browser once the server is listening.
``--seed``
    Deterministic seed: the first game uses it and each new game derives its seed
    from a master RNG, so an entire session is reproducible for tests/screenshots.
``--quiet``
    Suppress the startup banner and per-request logs (useful for scripts/tests).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``python GAME/run.py`` work from any working directory and as a module.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from GAME.server import DEFAULT_HOST, DEFAULT_PORT, run_server  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python GAME/run.py",
        description="Standalone 2048 glassmorphism web UI (manual play; inject a PolicyProvider for RL auto play).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples", 1)[-1] if __doc__ else None,
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Interface to bind (default: {DEFAULT_HOST}; use 0.0.0.0 to expose on LAN).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"TCP port to listen on (default: {DEFAULT_PORT}; 0 picks a free port).",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the UI in the default web browser after the server starts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic seed for the game sequence (default: random).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the startup banner and per-request logs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (0 <= args.port <= 65535):
        parser.error(f"--port must be in 0..65535, got {args.port}")
    try:
        return run_server(
            provider=None,
            host=args.host,
            port=args.port,
            open_browser=args.open_browser,
            seed=args.seed,
            quiet=args.quiet,
        )
    except OSError as exc:
        print(
            f"error: cannot listen on {args.host}:{args.port} ({exc}). "
            "Try another --port or stop the process using it.",
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:  # pragma: no cover - interactive Ctrl+C
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
