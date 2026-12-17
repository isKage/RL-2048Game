"""Project-wide configuration for the 2048 n-tuple TD reproduction.

The reproducible experiment parameters live in ``configs/reproduce/``:
``q_learning.yaml``, ``td_state.yaml`` and ``td_afterstate.yaml``.  Each file
is the resolved configuration of the completed 30-run / 500k-game experiment
that produced the kept checkpoints and reports (see
``docs/structure-migration/config-diff.md`` for the field-by-field check).

This module is the code half of the former root ``config.py``: paths, the
17-tuple network layout derived from the YAML, CLI defaults and the small path
helpers.  The YAML files are loaded with a built-in parser for the YAML subset
used here (PyYAML is optional and not required at runtime).
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
GAME_DIR: Path = PROJECT_ROOT / "GAME"
SRC_DIR: Path = PROJECT_ROOT / "src"
REPRODUCE_SRC_DIR: Path = SRC_DIR / "reproduce"
MAIN_DIR: Path = PROJECT_ROOT / "main"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
TESTS_DIR: Path = PROJECT_ROOT / "tests"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
REPRODUCE_DOC_DIR: Path = DOCS_DIR / "reproduce"
CONFIG_DIR: Path = PROJECT_ROOT / "configs" / "reproduce"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR: Path = OUTPUTS_DIR / "checkpoints" / "reproduce"
CHECKPOINT_CACHE_DIR: Path = CHECKPOINT_DIR / "cache"
LOG_DIR: Path = OUTPUTS_DIR / "logs" / "reproduce"
TRAIN_LOG_DIR: Path = LOG_DIR / "training"
EVAL_LOG_DIR: Path = LOG_DIR / "evaluation"
CACHE_LOG_DIR: Path = LOG_DIR / "cache"
FIGURE_DIR: Path = OUTPUTS_DIR / "figures" / "reproduce"
REPORT_DIR: Path = OUTPUTS_DIR / "reports"
REPRODUCE_REPORT_DIR: Path = REPORT_DIR / "reproduce"

# ---------------------------------------------------------------------------
# Built-in YAML-subset loader for configs/reproduce/*.yaml
# ---------------------------------------------------------------------------
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


def _strip_comment(line: str) -> str:
    quote = ""
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == "#":
            return line[:index]
    return line


def _split_flow(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    quote = ""
    current: list[str] = []
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
            current.append(char)
        elif char in "[{":
            depth += 1
            current.append(char)
        elif char in "]}":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_scalar(text: str) -> Any:
    text = text.strip()
    if text == "":
        return ""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [] if not inner else [_parse_scalar(part) for part in _split_flow(inner)]
    lowered = text.lower()
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    if lowered in ("null", "~"):
        return None
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text) and any(ch in text for ch in ".eE"):
        return float(text)
    return text


def _parse_block(lines: list[tuple[int, str]], index: int, indent: int) -> tuple[Any, int]:
    if lines[index][1].startswith("- "):
        items: list[Any] = []
        while index < len(lines):
            line_indent, text = lines[index]
            if line_indent != indent or not text.startswith("- "):
                break
            items.append(_parse_scalar(text[2:].strip()))
            index += 1
        return items, index
    result: dict[str, Any] = {}
    while index < len(lines):
        line_indent, text = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ValueError(f"unexpected indentation in config near: {text!r}")
        if ":" not in text:
            raise ValueError(f"expected 'key: value' in config, got: {text!r}")
        key, _, rest = text.partition(":")
        key = key.strip()
        rest = rest.strip()
        index += 1
        if rest:
            result[key] = _parse_scalar(rest)
        elif index < len(lines) and lines[index][0] > indent:
            child, index = _parse_block(lines, index, lines[index][0])
            result[key] = child
        else:
            result[key] = {}
    return result, index


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load one configs/reproduce YAML mapping with the built-in subset parser."""
    path = Path(path)
    lines: list[tuple[int, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = _strip_comment(raw).rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        if "\t" in stripped[:indent]:
            raise ValueError(f"{path}: tabs are not supported in config YAML")
        lines.append((indent, stripped.strip()))
    if not lines:
        return {}
    data, index = _parse_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise ValueError(f"{path}: could not parse the whole config file")
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML value must be a mapping")
    return data


# ---------------------------------------------------------------------------
# Resolved reproduce experiment configuration (configs/reproduce/*.yaml)
# ---------------------------------------------------------------------------
_CONFIG_FILES: dict[str, str] = {
    "q-learning": "q_learning.yaml",
    "td-state": "td_state.yaml",
    "td-afterstate": "td_afterstate.yaml",
}
ALGORITHMS: tuple[str, ...] = tuple(_CONFIG_FILES)


def _load_experiment_configs() -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for algorithm, filename in _CONFIG_FILES.items():
        path = CONFIG_DIR / filename
        data = load_yaml_file(path)
        if data.get("algorithm") != algorithm:
            raise ValueError(
                f"{path}: algorithm={data.get('algorithm')!r} does not match {algorithm!r}"
            )
        if data.get("schema") != "2048-reproduce-resolved-config/v1":
            raise ValueError(f"{path}: unexpected schema {data.get('schema')!r}")
        loaded[algorithm] = data
    shared_keys = ("experiment", "environment", "network")
    reference = loaded[ALGORITHMS[0]]
    for algorithm in ALGORITHMS[1:]:
        for key in shared_keys:
            if loaded[algorithm].get(key) != reference.get(key):
                raise ValueError(
                    f"configs/reproduce: {algorithm!r} differs from {ALGORITHMS[0]!r} in {key!r}"
                )
    return loaded


_CONFIGS: dict[str, dict[str, Any]] = _load_experiment_configs()
_BASE: dict[str, Any] = _CONFIGS[ALGORITHMS[0]]
_EXPERIMENT: dict[str, Any] = _BASE["experiment"]
_ENVIRONMENT: dict[str, Any] = _BASE["environment"]
_NETWORK: dict[str, Any] = _BASE["network"]

ALGORITHM_LABELS: dict[str, str] = {
    algorithm: str(_CONFIGS[algorithm]["label"]) for algorithm in ALGORITHMS
}
NETWORK: str = str(_NETWORK["name"])
NETWORKS: tuple[str, ...] = (NETWORK,)

#: Learning rate used for all three methods (alpha = 0.0025).
ALPHA: float = float(_EXPERIMENT["alpha"])
#: No explicit exploration: actions are chosen greedily.
EPSILON: float = float(_EXPERIMENT["epsilon"])
#: Training games per independent run.
TRAIN_GAMES: int = int(_EXPERIMENT["games"])
#: Number of independent repetitions per algorithm used for the reported mean
#: and 95% confidence interval half-width.
NUM_RUNS: int = int(_EXPERIMENT["runs"])
#: Evaluation games used to measure winning rate and total score.
EVAL_GAMES: int = int(_EXPERIMENT["eval_games"])
#: Winning tile (a game is "won" once a 2048 tile appears).
WIN_TILE: int = int(_ENVIRONMENT["win_tile"])
#: Evaluate the greedy policy during training for the learning-curve figures
#: and write a resumable cache checkpoint at every evaluation point.
CURVE_EVAL_INTERVAL: int = int(_EXPERIMENT["curve_eval_interval"])
#: Save a resumable cache checkpoint every this many training games.
SAVE_EVERY: int = int(_EXPERIMENT["save_every"])
#: Games per learning-curve evaluation point.
CURVE_EVAL_GAMES: int = int(_EXPERIMENT["curve_eval_games"])
#: Training games per Numba batch call (bounds work lost on interruption).
TRAIN_CHUNK_GAMES: int = int(_EXPERIMENT["chunk_games"])
#: Base RNG seed; run r uses SEED_BASE + r for training and a disjoint stream
#: for evaluation.
SEED_BASE: int = int(_EXPERIMENT["seed_base"])
#: Offset added to the run seed to derive the evaluation RNG seed.
EVAL_SEED_OFFSET: int = int(_EXPERIMENT["eval_seed_offset"])


# ---------------------------------------------------------------------------
# Reference values from the literature (Szubert & Jaskowski, CIG 2014, Table I,
# alpha = 0.0025).  These are NOT used for training or evaluation; they only
# feed the optional comparison table / dotted reference lines in the experiment
# report and plotting scripts (tests/report/).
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
BOARD_SIZE: int = int(_ENVIRONMENT["board_size"])
BOARD_CELLS: int = BOARD_SIZE * BOARD_SIZE
TUPLE_LENGTH: int = int(_NETWORK["tuple_length"])
NUM_VALUES: int = int(_NETWORK["num_values"])
NUM_TUPLES: int = int(_NETWORK["num_tuples"])
TUPLE_WEIGHTS: int = int(_NETWORK["tuple_weights"])
TOTAL_WEIGHTS: int = int(_NETWORK["total_weights"])

if TUPLE_WEIGHTS != NUM_VALUES ** TUPLE_LENGTH:
    raise ValueError("configs/reproduce: tuple_weights must equal num_values ** tuple_length")
if TOTAL_WEIGHTS != NUM_TUPLES * TUPLE_WEIGHTS:
    raise ValueError("configs/reproduce: total_weights must equal num_tuples * tuple_weights")

#: Canonical tuple order and cell order (flat row-major cell indices 0..15):
#: 4 horizontal 4-tuples, 4 vertical 4-tuples, 9 2x2 square 4-tuples.  Each
#: tuple lists its cells in ascending flat index, matching the reference Java
#: implementation (NTuplesBuilder sorts tuple locations).
TUPLE_CELLS: tuple[tuple[int, int, int, int], ...] = tuple(
    tuple(int(cell) for cell in row) for row in _NETWORK["tuple_cells"]
)
ROW_TUPLES: tuple[tuple[int, int, int, int], ...] = TUPLE_CELLS[:4]
COLUMN_TUPLES: tuple[tuple[int, int, int, int], ...] = TUPLE_CELLS[4:8]
SQUARE_TUPLES: tuple[tuple[int, int, int, int], ...] = TUPLE_CELLS[8:17]
#: 15^3, 15^2, 15^1, 15^0 for the four tuple positions.
POSITION_WEIGHTS: tuple[int, int, int, int] = tuple(
    int(weight) for weight in _NETWORK["position_weights"]
)

#: The 15 possible tile exponents (0 = empty, k = tile value 2^k).
MAX_EXPONENT: int = NUM_VALUES - 1  # 14 -> tile 16384; larger tiles are clamped
MAX_TILE_REPRESENTABLE: int = 1 << MAX_EXPONENT

if len(TUPLE_CELLS) != NUM_TUPLES or any(len(row) != TUPLE_LENGTH for row in TUPLE_CELLS):
    raise ValueError("configs/reproduce: tuple_cells shape does not match num_tuples/tuple_length")
if len(POSITION_WEIGHTS) != TUPLE_LENGTH:
    raise ValueError("configs/reproduce: position_weights length does not match tuple_length")
if MAX_EXPONENT != int(_NETWORK["max_exponent"]) or MAX_TILE_REPRESENTABLE != int(
    _NETWORK["max_tile_representable"]
):
    raise ValueError("configs/reproduce: max_exponent/max_tile_representable mismatch")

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


def resolved_config(algorithm: str) -> dict[str, Any]:
    """Return a deep copy of the resolved configuration for ``algorithm``."""
    if algorithm not in _CONFIGS:
        raise ValueError(f"unknown algorithm: {algorithm!r}")
    return copy.deepcopy(_CONFIGS[algorithm])


def resolved_run_config(algorithm: str, run: int = 0) -> dict[str, Any]:
    """Resolved per-run training config (same fields as the run JSON "config")."""
    exp = _CONFIGS[algorithm]["experiment"]
    return {
        "algorithm": algorithm,
        "run": int(run),
        "games": exp["games"],
        "alpha": exp["alpha"],
        "epsilon": exp["epsilon"],
        "eval_interval": exp["curve_eval_interval"],
        "curve_eval_games": exp["curve_eval_games"],
        "final_eval_games": exp["eval_games"],
        "save_every": exp["save_every"],
        "chunk_games": exp["chunk_games"],
        "seed": int(exp["seed_base"]) + int(run),
        "backend": exp["backend"],
    }


def resolved_protocol() -> dict[str, Any]:
    """Resolved campaign protocol (same fields as summary.json "protocol")."""
    exp = _CONFIGS[ALGORITHMS[0]]["experiment"]
    return {
        "alpha": exp["alpha"],
        "epsilon": exp["epsilon"],
        "games": exp["games"],
        "runs": exp["runs"],
        "eval_games": exp["eval_games"],
        "curve_eval_interval": exp["curve_eval_interval"],
        "curve_eval_games": exp["curve_eval_games"],
        "win_tile": _CONFIGS[ALGORITHMS[0]]["environment"]["win_tile"],
        "network": _CONFIGS[ALGORITHMS[0]]["network"]["name"],
        "num_tuples": _CONFIGS[ALGORITHMS[0]]["network"]["num_tuples"],
        "num_values": _CONFIGS[ALGORITHMS[0]]["network"]["num_values"],
        "total_weights": _CONFIGS[ALGORITHMS[0]]["network"]["total_weights"],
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
        CACHE_LOG_DIR,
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
