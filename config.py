"""Project-wide configuration for the 2048 n-tuple TD project.

Paths, the default experimental protocol (based on Szubert & Jaskowski, CIG 2014),
and the exact 17-tuple "standard" network layout are defined here so that the
package, the entry scripts and the tests all share a single source of truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
GAME_DIR: Path = PROJECT_ROOT / "GAME"
SRC_DIR: Path = PROJECT_ROOT / "src"
MAIN_DIR: Path = PROJECT_ROOT / "main"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
TESTS_DIR: Path = PROJECT_ROOT / "tests"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
REPRODUCE_DOC_DIR: Path = DOCS_DIR / "reproduce"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR: Path = OUTPUTS_DIR / "checkpoints"
CHECKPOINT_CACHE_DIR: Path = CHECKPOINT_DIR / "cache"
LOG_DIR: Path = OUTPUTS_DIR / "logs"
TRAIN_LOG_DIR: Path = LOG_DIR / "training"
EVAL_LOG_DIR: Path = LOG_DIR / "evaluation"
FIGURE_DIR: Path = OUTPUTS_DIR / "figures"
REPORT_DIR: Path = OUTPUTS_DIR / "reports"
REPRODUCE_REPORT_DIR: Path = REPORT_DIR / "reproduce"

# ---------------------------------------------------------------------------
# Default experimental protocol (17-tuple TD, alpha = 0.0025)
# ---------------------------------------------------------------------------
ALGORITHMS: tuple[str, ...] = ("q-learning", "td-state", "td-afterstate")
ALGORITHM_LABELS: dict[str, str] = {
    "q-learning": "Q-Learning",
    "td-state": "TD-State",
    "td-afterstate": "TD-Afterstate",
}
NETWORKS: tuple[str, ...] = ("standard",)
NETWORK = "standard"

#: Learning rate used by default for all three methods (alpha = 0.0025).
ALPHA: float = 0.0025
#: No explicit exploration: actions are chosen greedily.
EPSILON: float = 0.0
#: Training games per independent run.
TRAIN_GAMES: int = 500_000
#: Number of independent repetitions per algorithm used for the reported mean
#: and 95% confidence interval half-width.
NUM_RUNS: int = 30
#: Evaluation games used to measure winning rate and total score.
EVAL_GAMES: int = 1_000
#: Winning tile (a game is "won" once a 2048 tile appears).
WIN_TILE: int = 2048
#: Evaluate the greedy policy during training for the learning-curve figures
#: and write a resumable cache checkpoint at every evaluation point.
CURVE_EVAL_INTERVAL: int = 25_000
#: Save a resumable cache checkpoint every this many training games.  Cache
#: writes happen at evaluation points that are multiples of this value (the
#: default 25,000 aligns with CURVE_EVAL_INTERVAL, so every evaluation point is
#: also a resume point).
SAVE_EVERY: int = 25_000
#: Games per learning-curve evaluation point (kept small to bound overhead).
CURVE_EVAL_GAMES: int = 200
#: Training games per Numba batch call (bounds work lost on interruption).
TRAIN_CHUNK_GAMES: int = 5_000
#: Base RNG seed; run r uses SEED_BASE + r for training and a disjoint stream
#: for evaluation.
SEED_BASE: int = 20_240_614
#: Offset added to the run seed to derive the evaluation RNG seed.
EVAL_SEED_OFFSET: int = 1_000_003


# ---------------------------------------------------------------------------
# Reference values from the literature (Szubert & Jaskowski, CIG 2014, Table I,
# alpha = 0.0025).  These are NOT used for training or evaluation; they only
# feed the optional comparison table / dotted reference lines in the experiment
# report and plotting scripts (tests/report/).  The project itself is independent
# of these numbers: results always come from the local runs in outputs/logs.
# ---------------------------------------------------------------------------
#: Literature means and 95% CI half-widths over 30 runs (alpha = 0.0025).
PAPER_REFERENCE: dict[str, dict[str, float]] = {
    "q-learning": {
        "win_rate": 0.4796,
        "win_rate_ci": 0.0058,
        "total_score": 20453.40,
        "score_ci": 122.38,
    },
    "td-state": {
        "win_rate": 0.8672,
        "win_rate_ci": 0.0122,
        "total_score": 48929.66,
        "score_ci": 702.47,
    },
    "td-afterstate": {
        "win_rate": 0.9062,
        "win_rate_ci": 0.0051,
        "total_score": 51320.93,
        "score_ci": 358.42,
    },
}


# ---------------------------------------------------------------------------
# N-tuple network layout (paper Section IV-A: 17 straight + square 4-tuples)
# ---------------------------------------------------------------------------
BOARD_SIZE: int = 4
BOARD_CELLS: int = BOARD_SIZE * BOARD_SIZE
TUPLE_LENGTH: int = 4
NUM_VALUES: int = 15  # c = 15: empty=0, 2^k -> k, values 0..14
NUM_TUPLES: int = 17
TUPLE_WEIGHTS: int = NUM_VALUES ** TUPLE_LENGTH  # 50_625
TOTAL_WEIGHTS: int = NUM_TUPLES * TUPLE_WEIGHTS  # 860_625

#: Canonical tuple order and cell order (flat row-major cell indices 0..15):
#: 4 horizontal 4-tuples, 4 vertical 4-tuples, 9 2x2 square 4-tuples.  Each
#: tuple lists its cells in ascending flat index, matching the reference Java
#: implementation (NTuplesBuilder sorts tuple locations).
ROW_TUPLES: tuple[tuple[int, int, int, int], ...] = tuple(
    tuple(range(row * 4, row * 4 + 4)) for row in range(4)
)
COLUMN_TUPLES: tuple[tuple[int, int, int, int], ...] = tuple(
    (col, col + 4, col + 8, col + 12) for col in range(4)
)
SQUARE_TUPLES: tuple[tuple[int, int, int, int], ...] = tuple(
    (row * 4 + col, row * 4 + col + 1, (row + 1) * 4 + col, (row + 1) * 4 + col + 1)
    for row in range(3)
    for col in range(3)
)
TUPLE_CELLS: tuple[tuple[int, int, int, int], ...] = (
    *ROW_TUPLES,
    *COLUMN_TUPLES,
    *SQUARE_TUPLES,
)
#: 15^3, 15^2, 15^1, 15^0 for the four tuple positions.
POSITION_WEIGHTS: tuple[int, int, int, int] = (3375, 225, 15, 1)

#: The 15 possible tile exponents (0 = empty, k = tile value 2^k).
MAX_EXPONENT: int = NUM_VALUES - 1  # 14 -> tile 16384; larger tiles are clamped
MAX_TILE_REPRESENTABLE: int = 1 << MAX_EXPONENT

# ---------------------------------------------------------------------------
# Defaults for the command-line entry points (all overridable)
# ---------------------------------------------------------------------------
TRAIN_DEFAULTS: dict[str, Any] = {
    "algorithm": "td-afterstate",
    "network": NETWORK,
    "games": TRAIN_GAMES,
    "alpha": ALPHA,
    "epsilon": EPSILON,
    "eval_games": EVAL_GAMES,
    "eval_interval": CURVE_EVAL_INTERVAL,
    "curve_eval_games": CURVE_EVAL_GAMES,
    "save_every": SAVE_EVERY,
    "chunk_games": TRAIN_CHUNK_GAMES,
    "seed": SEED_BASE,
    "run": 0,
    "backend": "auto",
    "device": "cpu",
}

EVAL_DEFAULTS: dict[str, Any] = {
    "checkpoint": None,
    "algorithm": None,
    "games": EVAL_GAMES,
    "seed": SEED_BASE + EVAL_SEED_OFFSET,
    "backend": "auto",
}

PLAY_DEFAULTS: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8000,
    "checkpoint": None,
    "open_browser": False,
}


def ensure_output_dirs() -> None:
    """Create every output directory used by training, evaluation and UI."""
    for directory in (
        OUTPUTS_DIR,
        CHECKPOINT_DIR,
        CHECKPOINT_CACHE_DIR,
        LOG_DIR,
        TRAIN_LOG_DIR,
        EVAL_LOG_DIR,
        FIGURE_DIR,
        REPORT_DIR,
        REPRODUCE_REPORT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def run_seed(run: int) -> int:
    """Training RNG seed for repetition ``run`` (0-based)."""
    return SEED_BASE + int(run)


def eval_seed(run: int) -> int:
    """Evaluation RNG seed for repetition ``run`` (disjoint from training)."""
    return SEED_BASE + EVAL_SEED_OFFSET + int(run)


def checkpoint_name(algorithm: str) -> str:
    """Canonical file name (without suffix) for a method checkpoint."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm!r}")
    return algorithm


def cache_name(algorithm: str, run: int, games: int | None = None) -> str:
    """File name (without suffix) for a resumable cache checkpoint."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm!r}")
    suffix = "latest" if games is None else f"games{games}"
    return f"{algorithm}_run{int(run):02d}_{suffix}"