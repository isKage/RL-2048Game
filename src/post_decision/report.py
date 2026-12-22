"""Aggregate post-decision results: summary JSON/CSV and learning-curve figures."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .trainer import read_json, write_csv_atomic, write_json_atomic


# ---------------------------------------------------------------------------
# Loading training/evaluation logs
# ---------------------------------------------------------------------------
def train_log_path(method: str) -> Path:
    return config.TRAIN_LOG_DIR / f"{method}_train_log.json"


def final_eval_path(method: str) -> Path:
    return config.EVAL_LOG_DIR / f"{method}_final_eval.json"


def load_train_log(method: str) -> dict[str, Any]:
    path = train_log_path(method)
    if not path.exists():
        raise FileNotFoundError(f"training log not found: {path}")
    return read_json(path)


def load_final_eval(method: str) -> dict[str, Any]:
    path = final_eval_path(method)
    if not path.exists():
        raise FileNotFoundError(f"final evaluation not found: {path}")
    return read_json(path)


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mean_ci95(values: np.ndarray) -> tuple[float, float]:
    """Normal-approximation 95% half-width of the mean of per-game scores."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n <= 1:
        return 0.0, 0.0
    mean = float(arr.mean())
    half = 1.959963984540054 * float(arr.std(ddof=1)) / math.sqrt(n)
    return mean, half


# ---------------------------------------------------------------------------
# Summary building
# ---------------------------------------------------------------------------
def summarize_method(method: str) -> dict[str, Any]:
    log = load_train_log(method)
    final = load_final_eval(method)
    history = list(log.get("history") or [])
    wins = int(final.get("wins", round(float(final["win_rate"]) * int(final["num_games"]))))
    total = int(final["num_games"])
    low, high = wilson_interval(wins, total)
    mean_score = float(final["mean_score"])
    std_score = float(final["std_score"])
    score_half = 1.959963984540054 * std_score / math.sqrt(total) if total > 1 else 0.0
    return {
        "method": method,
        "label": final.get("label", config.METHOD_LABELS[method]),
        "trained_games": int(log.get("trained_games", final.get("trained_games", 0))),
        "eval_games": total,
        "eval_seed": int(final.get("eval_seed", 0)),
        "win_rate": float(final["win_rate"]),
        "wins": wins,
        "win_rate_ci95_low": low,
        "win_rate_ci95_high": high,
        "mean_score": mean_score,
        "std_score": std_score,
        "mean_score_ci95_halfwidth": score_half,
        "median_score": float(final.get("median_score", 0.0)),
        "max_tile": int(final["max_tile"]),
        "mean_moves": float(final.get("mean_moves", 0.0)),
        "max_tile_distribution": list(final.get("max_tile_distribution") or []),
        "cpu_time_seconds": float(log.get("timing", {}).get("cpu_time_seconds", 0.0)),
        "wall_time_seconds": float(log.get("timing", {}).get("wall_time_seconds", 0.0)),
        "eval_time_seconds": float(log.get("timing", {}).get("eval_time_seconds", 0.0)),
        "history": history,
        "checkpoint_latest": str(config.latest_checkpoint_path(method)),
        "train_log": str(train_log_path(method)),
        "final_eval_log": str(final_eval_path(method)),
    }


def build_summary(*, write: bool = True) -> dict[str, Any]:
    """Build (and by default write) the cross-method summary + comparison CSV."""
    methods = [summarize_method(m) for m in config.METHODS]
    cfg = config.get_config("td_afterstate")
    summary: dict[str, Any] = {
        "branch": "post_decision",
        "schema": "2048-post-decision-summary/v1",
        "protocol": {
            "games": cfg.games,
            "runs": cfg.runs,
            "alpha": cfg.alpha,
            "epsilon": cfg.epsilon,
            "eval_games": cfg.eval_games,
            "curve_eval_interval": cfg.curve_eval_interval,
            "curve_eval_games": cfg.curve_eval_games,
            "train_seed": cfg.train_seed,
            "eval_seed": cfg.eval_seed,
            "curve_eval_seed": cfg.curve_eval_seed,
            "num_tuples": cfg.num_tuples,
            "num_values": cfg.num_values,
            "tuple_length": cfg.tuple_length,
            "total_weights_per_table": cfg.total_weights,
            "win_tile": cfg.win_tile,
        },
        "methods": {m["method"]: m for m in methods},
    }

    comparison_rows = []
    for item in methods:
        comparison_rows.append(
            {
                "method": item["method"],
                "label": item["label"],
                "trained_games": item["trained_games"],
                "eval_games": item["eval_games"],
                "win_rate": item["win_rate"],
                "win_rate_ci95_low": item["win_rate_ci95_low"],
                "win_rate_ci95_high": item["win_rate_ci95_high"],
                "mean_score": item["mean_score"],
                "std_score": item["std_score"],
                "mean_score_ci95_halfwidth": item["mean_score_ci95_halfwidth"],
                "median_score": item["median_score"],
                "max_tile": item["max_tile"],
                "mean_moves": item["mean_moves"],
                "cpu_time_seconds": item["cpu_time_seconds"],
                "wall_time_seconds": item["wall_time_seconds"],
            }
        )
    summary["comparison"] = comparison_rows

    if write:
        config.ensure_output_dirs()
        write_json_atomic(config.LOG_DIR / "summary.json", summary)
        write_csv_atomic(
            config.LOG_DIR / "final_comparison.csv",
            list(comparison_rows[0].keys()),
            comparison_rows,
        )
        # Flattened learning curves: both methods in one CSV.
        curve_rows = []
        for item in methods:
            for row in item["history"]:
                curve_rows.append(
                    {
                        "method": item["method"],
                        "label": item["label"],
                        "trained_games": row["trained_games"],
                        "win_rate": row["win_rate"],
                        "mean_score": row["mean_score"],
                        "std_score": row.get("std_score", 0.0),
                        "max_tile": row["max_tile"],
                        "eval_games": row["eval_games"],
                        "mean_moves": row.get("mean_moves", 0.0),
                        "eval_seed": row.get("eval_seed", 0),
                        "cpu_time_seconds": row.get("cpu_time_seconds", 0.0),
                    }
                )
        write_csv_atomic(
            config.TRAIN_LOG_DIR / "learning_curves.csv",
            [
                "method",
                "label",
                "trained_games",
                "win_rate",
                "mean_score",
                "std_score",
                "max_tile",
                "eval_games",
                "mean_moves",
                "eval_seed",
                "cpu_time_seconds",
            ],
            curve_rows,
        )
    return summary


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
_COLORS = {"td_afterstate": "#2563eb", "td_coupled_dual": "#dc2626"}
_MARKERS = {"td_afterstate": "o", "td_coupled_dual": "s"}


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _curve_xy(history: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    games = np.array([float(row["trained_games"]) for row in history])
    win = np.array([float(row["win_rate"]) for row in history])
    score = np.array([float(row["mean_score"]) for row in history])
    return games, win, score


def plot_learning_curves(summary: dict[str, Any] | None = None) -> list[Path]:
    """Learning-curve figures: combined 2-panel + per-metric PNG/PDF."""
    plt = _import_pyplot()
    from matplotlib.ticker import FuncFormatter

    if summary is None:
        summary = build_summary(write=False)
    methods = [summary["methods"][m] for m in config.METHODS]

    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for metric, ylabel, fname, formatter in (
        (
            "win",
            "Winning rate (2048 reached)",
            "learning_curve_win_rate",
            FuncFormatter(lambda v, _: f"{100 * v:.0f}%"),
        ),
        ("score", "Mean total score", "learning_curve_mean_score", None),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
        for item in methods:
            games, win, score = _curve_xy(item["history"])
            y = win if metric == "win" else score
            ax.plot(
                games,
                y,
                marker=_MARKERS[item["method"]],
                color=_COLORS[item["method"]],
                linewidth=2.0,
                markersize=4.5,
                label=item["label"],
            )
        ax.set_xlabel("Training games")
        ax.set_ylabel(ylabel)
        ax.set_xlim(left=0)
        if metric == "win":
            ax.set_ylim(bottom=0.0, top=1.0)
            if formatter is not None:
                ax.yaxis.set_major_formatter(formatter)
        ax.grid(alpha=0.3, linewidth=0.6)
        ax.legend(frameon=False)
        ax.set_title(
            f"Post-decision TD: {ylabel.lower()} vs training games\n"
            f"(greedy, {summary['protocol']['curve_eval_games']} fixed-seed games per point; "
            f"last point = {summary['protocol']['eval_games']}-game final eval)",
            fontsize=10,
        )
        fig.tight_layout()
        for suffix in (".png", ".pdf"):
            path = config.FIGURE_DIR / f"{fname}{suffix}"
            fig.savefig(path, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    # Combined two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), dpi=160)
    for item in methods:
        games, win, score = _curve_xy(item["history"])
        axes[0].plot(games, win, marker=_MARKERS[item["method"]], color=_COLORS[item["method"]],
                     linewidth=2.0, markersize=4.0, label=item["label"])
        axes[1].plot(games, score, marker=_MARKERS[item["method"]], color=_COLORS[item["method"]],
                     linewidth=2.0, markersize=4.0, label=item["label"])
    axes[0].set_ylabel("Winning rate")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    axes[0].set_ylim(bottom=0.0, top=1.0)
    axes[1].set_ylabel("Mean total score")
    for ax in axes:
        ax.set_xlabel("Training games")
        ax.grid(alpha=0.3, linewidth=0.6)
        ax.legend(frameon=False)
    fig.suptitle(
        "Post-decision TD: 25,000-game learning curves (fixed-seed greedy evaluation)",
        fontsize=11,
    )
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        path = config.FIGURE_DIR / f"learning_curves{suffix}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)

    return written


def plot_final_comparison(summary: dict[str, Any] | None = None) -> list[Path]:
    """Bar charts of the final 1,000-game evaluation + max-tile distribution."""
    plt = _import_pyplot()
    if summary is None:
        summary = build_summary(write=False)
    methods = [summary["methods"][m] for m in config.METHODS]
    labels = [m["label"] for m in methods]
    colors = [_COLORS[m["method"]] for m in methods]
    written: list[Path] = []
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)
    win = [100.0 * m["win_rate"] for m in methods]
    win_err = [
        [100.0 * (m["win_rate"] - m["win_rate_ci95_low"]) for m in methods],
        [100.0 * (m["win_rate_ci95_high"] - m["win_rate"]) for m in methods],
    ]
    axes[0].bar(labels, win, color=colors, yerr=win_err, capsize=4)
    axes[0].set_ylabel("Winning rate (%)")
    axes[0].set_title("Winning rate (95% CI)")
    for i, v in enumerate(win):
        axes[0].text(i, v + win_err[1][i] + 0.8, f"{v:.2f}%", ha="center", fontsize=9)
    axes[0].set_ylim(0.0, max(v + e for v, e in zip(win, win_err[1])) * 1.15)

    scores = [m["mean_score"] for m in methods]
    score_err = [m["mean_score_ci95_halfwidth"] for m in methods]
    axes[1].bar(labels, scores, color=colors, yerr=score_err, capsize=4)
    axes[1].set_ylabel("Mean total score")
    axes[1].set_title("Mean total score (95% CI)")
    for i, v in enumerate(scores):
        axes[1].text(i, v + score_err[i] + 300, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0.0, max(v + e for v, e in zip(scores, score_err)) * 1.12)

    tiles = sorted(
        {int(d["max_tile"]) for m in methods for d in m.get("max_tile_distribution", [])}
    )
    x = np.arange(len(tiles))
    width = 0.38
    for j, m in enumerate(methods):
        lookup = {int(d["max_tile"]): float(d["fraction"]) for d in m.get("max_tile_distribution", [])}
        vals = [100.0 * lookup.get(t, 0.0) for t in tiles]
        axes[2].bar(x + (j - 0.5) * width, vals, width=width, color=colors[j], label=m["label"])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([str(t) for t in tiles], rotation=45, fontsize=8)
    axes[2].set_ylabel("Share of evaluation games (%)")
    axes[2].set_title("Max-tile distribution (1,000-game final eval)")
    axes[2].legend(frameon=False, fontsize=8)

    for ax in axes[:2]:
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=0.25, axis="y")
    axes[2].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        path = config.FIGURE_DIR / f"final_comparison{suffix}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)

    # Standalone max-tile distribution figure.
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=160)
    for j, m in enumerate(methods):
        lookup = {int(d["max_tile"]): float(d["fraction"]) for d in m.get("max_tile_distribution", [])}
        vals = [100.0 * lookup.get(t, 0.0) for t in tiles]
        ax.bar(x + (j - 0.5) * width, vals, width=width, color=colors[j], label=m["label"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in tiles], rotation=45, fontsize=8)
    ax.set_ylabel("Share of evaluation games (%)")
    ax.set_title("Max-tile distribution: final 1,000-game evaluation")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        path = config.FIGURE_DIR / f"max_tile_distribution{suffix}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)

    return written


def plot_all(*, write_summary: bool = True) -> dict[str, Any]:
    """Build the summary + all figures; return the summary dictionary."""
    summary = build_summary(write=write_summary)
    written = plot_learning_curves(summary) + plot_final_comparison(summary)
    summary["figures"] = [str(p) for p in written]
    if write_summary:
        write_json_atomic(config.LOG_DIR / "summary.json", summary)
    return summary


__all__ = [
    "build_summary",
    "load_final_eval",
    "load_train_log",
    "plot_all",
    "plot_final_comparison",
    "plot_learning_curves",
    "summarize_method",
    "train_log_path",
    "wilson_interval",
]
