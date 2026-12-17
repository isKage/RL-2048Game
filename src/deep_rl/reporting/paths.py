"""Shared paths, method registries and fixed series styling for the reports.

Only *new* output locations are written by the reporting package.  The 2014
baseline files (``outputs/logs/reproduce/training/*`` and
``outputs/reports/reproduce/reproduce.tex``) are treated as strictly read-only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: Repository root (``.../RL-2048Game``): reporting -> deep_rl -> src -> root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]

DEFAULT_LOG_ROOT: Path = PROJECT_ROOT / "outputs" / "logs" / "deep-rl"
DEFAULT_REPORT_DATA_DIR: Path = DEFAULT_LOG_ROOT / "report"
DEFAULT_FIGURE_DIR: Path = PROJECT_ROOT / "outputs" / "figures" / "deep-rl"
DEFAULT_REPORT_DIR: Path = PROJECT_ROOT / "outputs" / "reports" / "deep-rl"
DEFAULT_FULL_REPORT_DIR: Path = PROJECT_ROOT / "outputs" / "reports" / "full"
DEFAULT_BASELINE_LOG_DIR: Path = PROJECT_ROOT / "outputs" / "logs" / "training"
DEFAULT_REPRODUCE_TEX: Path = PROJECT_ROOT / "outputs" / "reports" / "reproduce" / "reproduce.tex"
DEFAULT_AUDIT_HASHES: Path = DEFAULT_LOG_ROOT / "_audit" / "baseline_hashes.json"
DEFAULT_CONFIG_DIR: Path = PROJECT_ROOT / "configs" / "deep_rl"

#: The two new methods, in report order.
METHODS: tuple[str, ...] = ("fc_cnn_td_afterstate", "fc_cnn_double_dqn")

#: The three 2014 reproduction methods, in report order.
BASELINE_METHODS: tuple[str, ...] = ("q-learning", "td-state", "td-afterstate")

#: All five series, in report order.
SERIES_ORDER: tuple[str, ...] = BASELINE_METHODS + METHODS

METHODS_META: dict[str, dict[str, Any]] = {
    "fc_cnn_td_afterstate": {
        "label": "FC-CNN+TD-Afterstate",
        "full_label": "FC-CNN + Global Embedding + TD-afterstate",
        "algorithm": "td_afterstate",
        "config_file": "fc_cnn_td_afterstate.yaml",
        "curve_stem": "fc_cnn_td_afterstate_curve",
        "color": "#CC79A7",  # Okabe-Ito reddish purple
        "linestyle": "--",
        "marker": "D",
        "linewidth": 1.9,
        "markersize": 4.2,
    },
    "fc_cnn_double_dqn": {
        "label": "FC-CNN+Double DQN",
        "full_label": "FC-CNN + Global Embedding + Double DQN",
        "algorithm": "double_dqn",
        "config_file": "fc_cnn_double_dqn.yaml",
        "curve_stem": "fc_cnn_double_dqn_curve",
        "color": "#111111",  # Okabe-Ito black
        "linestyle": "-.",
        "marker": "v",
        "linewidth": 1.9,
        "markersize": 4.4,
    },
}

BASELINE_LABELS: dict[str, str] = {
    "q-learning": "Q-Learning",
    "td-state": "TD-State",
    "td-afterstate": "TD-Afterstate",
}

#: Fixed colours / line styles / markers shared by BOTH merged figures.
SERIES_STYLE: dict[str, dict[str, Any]] = {
    "q-learning": {
        "label": "Q-Learning",
        "color": "#D55E00",  # vermillion (same as the 2014 reproduction report)
        "linestyle": "-",
        "marker": "o",
        "linewidth": 1.55,
        "markersize": 4.0,
        "band_alpha": 0.16,
        "markevery": 1,
        "kind": "baseline_2014",
    },
    "td-state": {
        "label": "TD-State",
        "color": "#0072B2",  # blue
        "linestyle": "-",
        "marker": "s",
        "linewidth": 1.55,
        "markersize": 3.8,
        "band_alpha": 0.16,
        "markevery": 1,
        "kind": "baseline_2014",
    },
    "td-afterstate": {
        "label": "TD-Afterstate",
        "color": "#009E73",  # bluish green
        "linestyle": "-",
        "marker": "^",
        "linewidth": 1.55,
        "markersize": 4.0,
        "band_alpha": 0.16,
        "markevery": 1,
        "kind": "baseline_2014",
    },
    "fc_cnn_td_afterstate": {
        "label": "FC-CNN+TD-Afterstate",
        "color": "#CC79A7",  # reddish purple
        "linestyle": "--",
        "marker": "D",
        "linewidth": 2.0,
        "markersize": 4.2,
        "band_alpha": 0.20,
        "markevery": 5,
        "kind": "deep_rl_new",
    },
    "fc_cnn_double_dqn": {
        "label": "FC-CNN+Double DQN",
        "color": "#111111",  # black
        "linestyle": "-.",
        "marker": "v",
        "linewidth": 2.0,
        "markersize": 4.4,
        "band_alpha": 0.18,
        "markevery": 5,
        "kind": "deep_rl_new",
    },
}

#: Colours used by the standalone new-method learning-curve figures.
NEW_CURVE_STYLE: dict[str, dict[str, Any]] = {
    method: {
        "color": METHODS_META[method]["color"],
        "marker": METHODS_META[method]["marker"],
        "linestyle": METHODS_META[method]["linestyle"],
        "label": METHODS_META[method]["label"],
    }
    for method in METHODS
}

#: Fixed protocol constants stated by the task / specification.
EXPECTED_TRAINING_GAMES = 500_000
EXPECTED_TRAIN_RUNS = 1
EXPECTED_EVAL_GAMES = 1_000
EXPECTED_EVAL_INTERVAL = 10_000
EXPECTED_CHECKPOINTS = 51
BASELINE_RUNS = 30
BASELINE_GAMES = 500_000
BASELINE_EVAL_GAMES = 1_000
BASELINE_CURVE_INTERVAL = 25_000
BASELINE_CURVE_EVAL_GAMES = 200
BASELINE_CHECKPOINTS = 20
BOOTSTRAP_SEED = 20_261_216
BOOTSTRAP_RESAMPLES = 10_000
CONFIDENCE_LEVEL = 0.95


def relpath(path: str | Path, root: str | Path = PROJECT_ROOT) -> str:
    """Return a POSIX path relative to the project root when possible."""
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def method_log_dir(method: str, log_root: str | Path = DEFAULT_LOG_ROOT) -> Path:
    return Path(log_root) / method


def method_info(method: str) -> dict[str, Any]:
    try:
        return METHODS_META[method]
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(f"unknown deep RL method: {method!r}") from exc


__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_LOG_ROOT",
    "DEFAULT_REPORT_DATA_DIR",
    "DEFAULT_FIGURE_DIR",
    "DEFAULT_REPORT_DIR",
    "DEFAULT_FULL_REPORT_DIR",
    "DEFAULT_BASELINE_LOG_DIR",
    "DEFAULT_REPRODUCE_TEX",
    "DEFAULT_AUDIT_HASHES",
    "DEFAULT_CONFIG_DIR",
    "METHODS",
    "BASELINE_METHODS",
    "SERIES_ORDER",
    "METHODS_META",
    "BASELINE_LABELS",
    "SERIES_STYLE",
    "NEW_CURVE_STYLE",
    "EXPECTED_TRAINING_GAMES",
    "EXPECTED_TRAIN_RUNS",
    "EXPECTED_EVAL_GAMES",
    "EXPECTED_EVAL_INTERVAL",
    "EXPECTED_CHECKPOINTS",
    "BASELINE_RUNS",
    "BASELINE_GAMES",
    "BASELINE_EVAL_GAMES",
    "BASELINE_CURVE_INTERVAL",
    "BASELINE_CURVE_EVAL_GAMES",
    "BASELINE_CHECKPOINTS",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_RESAMPLES",
    "CONFIDENCE_LEVEL",
    "relpath",
    "method_log_dir",
    "method_info",
]
