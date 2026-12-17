"""Statistics used by the reporting layer.

The reporting layer deliberately reuses the exact functions from
:mod:`src.deep_rl.metrics` (Wilson score interval + percentile bootstrap with
``numpy.random.Generator(PCG64(seed))``) so a recomputation from
``evaluation_episodes.csv`` can be compared bit-for-bit with the training log.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.metrics import (  # noqa: E402
    Z_95,
    bootstrap_mean_ci,
    compute_evaluation_metrics,
    wilson_interval,
)

DEFAULT_BOOTSTRAP_SEED = 20_261_216
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_CONFIDENCE = 0.95


def recompute_evaluation_metrics(
    scores: Sequence[float],
    max_tiles: Sequence[int],
    steps: Sequence[int],
    reached_2048: Sequence[bool],
    *,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Recompute all evaluation metrics from episode-level records."""
    return compute_evaluation_metrics(
        scores,
        max_tiles,
        steps,
        reached_2048=reached_2048,
        bootstrap_resamples=int(bootstrap_resamples),
        bootstrap_seed=int(bootstrap_seed),
        confidence=float(confidence),
    )


def abs_diff(a: Any, b: Any) -> float | None:
    """Absolute difference of two optional numeric values (``None`` if either is missing)."""
    if a is None or b is None:
        return None
    try:
        return abs(float(a) - float(b))
    except (TypeError, ValueError):
        return None


def within_tolerance(
    recomputed: float,
    logged: float,
    *,
    atol: float,
    rtol: float = 0.0,
) -> bool:
    return math.isfinite(float(recomputed)) and math.isfinite(float(logged)) and (
        abs(float(recomputed) - float(logged)) <= atol + rtol * abs(float(logged))
    )


__all__ = [
    "Z_95",
    "bootstrap_mean_ci",
    "wilson_interval",
    "recompute_evaluation_metrics",
    "abs_diff",
    "within_tolerance",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_CONFIDENCE",
]
