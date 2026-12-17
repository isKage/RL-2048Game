#!/usr/bin/env python3
"""Run the project test suites with the standard-library ``unittest`` runner.

Two suites are executed:

* ``tests/``      -- all Python suites: reproduce tests (``tests/reproduce/``),
  Deep RL tests (``tests/deep_rl/``), integration tests (``tests/integration/``) and
  the report/plotting scripts (``tests/report/``);
* ``GAME/tests/`` -- the isolated 2048 game engine and HTTP server tests.

Examples
--------
Activate your environment first (``conda activate rl``), then from the project root::

    python main/test.py             # everything
    python main/test.py --quick     # skip the slow CLI/subprocess tests
    python main/test.py --game-only

Equivalent wrappers: ``bash scripts/test.sh`` / ``.\\scripts\\test.ps1``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reproduce import config  # noqa: E402

QUICK_ENV_VAR = "CLI_QUICK"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 2048-RL test suite (unittest discovery over tests/ and GAME/tests/).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--quick", action="store_true", help=f"skip slower CLI/subprocess tests (sets {QUICK_ENV_VAR}=1)")
    parser.add_argument("--pattern", default="test_*.py", help="unittest discovery file pattern")
    parser.add_argument("--core-only", action="store_true", help="only run tests/ (skip GAME/tests/)")
    parser.add_argument("--game-only", action="store_true", help="only run GAME/tests/")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose unittest output")
    return parser


def _run_suite(label: str, start_dir: Path, pattern: str, env: dict[str, str], verbose: bool) -> tuple[bool, float, str]:
    if not start_dir.is_dir():
        print(f"warning: test directory not found, skipping: {start_dir}", flush=True)
        return True, 0.0, "skipped"
    command = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(start_dir),
        "-t",
        str(config.PROJECT_ROOT),
        "-p",
        pattern,
    ]
    if verbose:
        command.append("-v")
    print(f"== {label} ==", flush=True)
    print(f"   command: {' '.join(command)}", flush=True)
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=str(config.PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - started
    output = completed.stdout or ""
    print(output, end="" if output.endswith("\n") else "\n", flush=True)
    last_line = ""
    for line in reversed(output.splitlines()):
        if line.strip():
            last_line = line.strip()
            break
    ok = completed.returncode == 0
    print(f"   -> {'OK' if ok else 'FAILED'} ({last_line or 'no summary'}) in {elapsed:.2f}s", flush=True)
    print(flush=True)
    return ok, elapsed, last_line


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    env = os.environ.copy()
    if args.quick:
        env[QUICK_ENV_VAR] = "1"
    suites: list[tuple[str, Path]] = []
    if not args.game_only:
        suites.append(("core tests (tests/)", config.TESTS_DIR))
    if not args.core_only:
        suites.append(("GAME tests (GAME/tests/)", config.GAME_DIR / "tests"))
    if not suites:
        print("error: no test suite selected", file=sys.stderr)
        return 1

    print("=" * 74)
    print(f"2048-RL test suite [{'quick' if args.quick else 'full'}]", flush=True)
    print("=" * 74)
    print(flush=True)
    started = time.perf_counter()
    results: list[tuple[str, bool, float, str]] = []
    for label, directory in suites:
        ok, elapsed, last = _run_suite(label, directory, args.pattern, env, args.verbose)
        results.append((label, ok, elapsed, last))
    total = time.perf_counter() - started
    all_ok = all(ok for _, ok, _, _ in results)
    print("=" * 74)
    for label, ok, elapsed, last in results:
        print(f"  {'PASS' if ok else 'FAIL'}: {label:<28s} {elapsed:7.2f}s  {last}")
    print(f"RESULT: {'OK' if all_ok else 'FAILED'} in {total:.2f}s")
    print("=" * 74)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())