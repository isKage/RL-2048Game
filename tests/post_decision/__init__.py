"""Unit tests for the post_decision branch (TD-Afterstate + Coupled Dual-TD).

Import ``src.post_decision`` (or any of its submodules) before importing
``src.common.game_rules``: the package __init__ registers the repo-local
``.deps/`` numba wheel on ``sys.path`` which the shared rule module needs.
"""

from __future__ import annotations

import unittest
from pathlib import Path


def load_tests(
    loader: unittest.TestLoader,
    tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    """Let ``python -m unittest tests.post_decision`` collect the submodules.

    ``unittest`` only inspects a package ``__init__`` when a package name is
    passed directly (without ``discover``), so load every ``test_*.py`` module
    found next to this file.
    """
    names = sorted(
        f"{__name__}.{path.stem}"
        for path in Path(__file__).resolve().parent.glob("test_*.py")
    )
    return loader.loadTestsFromNames(names)
