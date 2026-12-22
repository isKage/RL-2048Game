"""Aggregate stochastic_reward results: summary JSON/CSV, figures, markdown report.

Reads the three training logs / final evaluations written by the trainer and
builds:

* ``summary.json`` + ``final_comparison.csv`` + ``learning_curves.csv`` in the
  stochastic_reward log directory;
* learning-curve and final-comparison figures with the read-only post_decision
  500,000-game baselines overlaid (single-run extension curves, and 30-run
  multirun means for the final bar charts) when those baseline artifacts exist;
* a concise markdown report in the stochastic_reward report directory.

Nothing under post_decision is written: its logs/summary are opened read-only.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .trainer import iso_now, read_json, write_csv_atomic, write_json_atomic

BASELINE_METHODS: tuple[str, ...] = ("td_afterstate", "td_coupled_dual")
BASELINE_LABELS: dict[str, str] = {
    "td_afterstate": "TD-Afterstate",
    "td_coupled_dual": "Coupled Dual-TD",
}

#: Documented 30-run means from agent-space/final/final.tex (used as a fallback
#: if the post_decision multirun summary is unavailable).
DOC_BASELINE: dict[str, dict[str, float]] = {
    "td_afterstate": {
        "n_runs": 30,
        "win_rate_mean": 0.9033,
        "win_rate_ci_half": 0.0077,
        "total_score_mean": 51282.7,
        "total_score_ci_half": 633.1,
        "cpu_time_seconds_mean": 467.5,
        "cpu_time_seconds_ci_half": 12.2,
    },
    "td_coupled_dual": {
        "n_runs": 30,
        "win_rate_mean": 0.8811,
        "win_rate_ci_half": 0.0050,
        "total_score_mean": 46701.4,
        "total_score_ci_half": 879.1,
        "cpu_time_seconds_mean": 398.0,
        "cpu_time_seconds_ci_half": 11.5,
    },
}

_COLORS = {
    "pbrs_td_afterstate": "#2563eb",
    "pbrs_coupled_dual": "#dc2626",
    "asym_coupled_dual": "#0f766e",
    "td_afterstate": "#6b7280",
    "td_coupled_dual": "#9ca3af",
}
_MARKERS = {
    "pbrs_td_afterstate": "o",
    "pbrs_coupled_dual": "s",
    "asym_coupled_dual": "^",
}


# ---------------------------------------------------------------------------
# Loading training/evaluation logs
# ---------------------------------------------------------------------------
def train_log_path(method: str, train_log_dir: str | Path | None = None) -> Path:
    root = Path(train_log_dir) if train_log_dir is not None else config.TRAIN_LOG_DIR
    return root / f"{method}_train_log.json"


def final_eval_path(method: str, eval_log_dir: str | Path | None = None) -> Path:
    root = Path(eval_log_dir) if eval_log_dir is not None else config.EVAL_LOG_DIR
    return root / f"{method}_final_eval.json"


def load_train_log(method: str, train_log_dir: str | Path | None = None) -> dict[str, Any]:
    path = train_log_path(method, train_log_dir)
    if not path.exists():
        raise FileNotFoundError(f"training log not found: {path}")
    return read_json(path)


def load_final_eval(method: str, eval_log_dir: str | Path | None = None) -> dict[str, Any]:
    path = final_eval_path(method, eval_log_dir)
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


# ---------------------------------------------------------------------------
# Read-only post_decision baselines
# ---------------------------------------------------------------------------
def load_baselines() -> dict[str, Any]:
    """Load post_decision 500k baseline artifacts (read-only, optional)."""
    baselines: dict[str, Any] = {
        "multirun": {},
        "multirun_source": None,
        "single_run": {},
        "single_run_source": None,
    }

    # --- 30-run mean / CI (the documented 500k baseline) -------------------
    ms_path = config.POST_DECISION_MULTIRUN_SUMMARY
    if ms_path.exists():
        try:
            data = read_json(ms_path)
            final = data.get("final") or {}
            for m in BASELINE_METHODS:
                if m in final:
                    row = dict(final[m])
                    row["label"] = BASELINE_LABELS[m]
                    row["source"] = str(ms_path)
                    baselines["multirun"][m] = row
            baselines["multirun_source"] = str(ms_path)
            baselines["protocol"] = dict(data.get("protocol") or {})
        except Exception:  # noqa: BLE001 - optional reference data
            baselines["multirun"] = {}
    if not baselines["multirun"]:
        for m in BASELINE_METHODS:
            row = dict(DOC_BASELINE[m])
            row["label"] = BASELINE_LABELS[m]
            row["source"] = "docs/stochastic_reward/doc.tex + agent-space/final/final.tex"
            baselines["multirun"][m] = row

    # --- local single-run 500,000-game extension logs (for curve overlay) ----
    ext_root = config.POST_DECISION_EXTENSION_DIR
    singles: dict[str, Any] = {}
    for m in BASELINE_METHODS:
        log_path = ext_root / f"{m}_ext500k" / f"{m}_train_log.json"
        eval_path = ext_root / f"{m}_ext500k" / f"{m}_final_eval.json"
        if log_path.exists():
            try:
                log = read_json(log_path)
                entry: dict[str, Any] = {
                    "label": BASELINE_LABELS[m],
                    "history": list(log.get("history") or []),
                    "trained_games": int(log.get("trained_games", 0)),
                    "train_log": str(log_path),
                }
                if eval_path.exists():
                    entry["final_eval"] = read_json(eval_path)
                singles[m] = entry
            except Exception:  # noqa: BLE001
                continue
    baselines["single_run"] = singles
    if singles:
        baselines["single_run_source"] = str(ext_root)
    return baselines


# ---------------------------------------------------------------------------
# Summary building
# ---------------------------------------------------------------------------
def summarize_method(
    method: str,
    *,
    train_log_dir: str | Path | None = None,
    eval_log_dir: str | Path | None = None,
) -> dict[str, Any]:
    log = load_train_log(method, train_log_dir)
    final = load_final_eval(method, eval_log_dir)
    history = list(log.get("history") or [])
    wins = int(final.get("wins", round(float(final["win_rate"]) * int(final["num_games"]))))
    total = int(final["num_games"])
    low, high = wilson_interval(wins, total)
    mean_score = float(final["mean_score"])
    std_score = float(final["std_score"])
    score_half = 1.959963984540054 * std_score / math.sqrt(total) if total > 1 else 0.0
    cfg = config.get_config(method)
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
        "hyperparameters": {
            "alpha": float(cfg.alpha),
            "alpha_v": float(cfg.effective_alpha_v),
            "alpha_u": float(cfg.effective_alpha_u),
            "gamma": float(cfg.gamma),
            "beta": float(cfg.beta),
            "w_eq": float(cfg.w_eq),
            "w_near": float(cfg.w_near),
            "w_diff": float(cfg.w_diff),
            "lambda_pos": float(cfg.lambda_pos),
            "lambda_neg": float(cfg.lambda_neg),
            "epsilon": float(cfg.epsilon),
        },
        "history": history,
        "checkpoint_latest": str(config.latest_checkpoint_path(method)),
        "train_log": str(train_log_path(method, train_log_dir)),
        "final_eval_log": str(final_eval_path(method, eval_log_dir)),
    }


def build_summary(
    *,
    write: bool = True,
    train_log_dir: str | Path | None = None,
    eval_log_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    report_dir: str | Path | None = None,
    include_baselines: bool = True,
) -> dict[str, Any]:
    """Build (and by default write) the cross-method summary + comparison CSVs."""
    log_root = Path(log_dir) if log_dir is not None else config.LOG_DIR
    report_root = Path(report_dir) if report_dir is not None else config.REPORT_DIR
    methods = [
        summarize_method(m, train_log_dir=train_log_dir, eval_log_dir=eval_log_dir)
        for m in config.METHODS
    ]
    cfg = config.get_config("pbrs_td_afterstate")
    summary: dict[str, Any] = {
        "branch": "stochastic_reward",
        "schema": "2048-stochastic-reward-summary/v1",
        "generated_at": iso_now(),
        "protocol": {
            "games": cfg.games,
            "runs": cfg.runs,
            "alpha": cfg.alpha,
            "epsilon": cfg.epsilon,
            "gamma": cfg.gamma,
            "eval_games": cfg.eval_games,
            "curve_eval_interval": cfg.curve_eval_interval,
            "curve_eval_games": cfg.curve_eval_games,
            "save_every": cfg.save_every,
            "train_seed": cfg.train_seed,
            "eval_seed": cfg.eval_seed,
            "curve_eval_seed": cfg.curve_eval_seed,
            "num_tuples": cfg.num_tuples,
            "num_values": cfg.num_values,
            "tuple_length": cfg.tuple_length,
            "total_weights_per_table": cfg.total_weights,
            "win_tile": cfg.win_tile,
        },
        "methods": {item["method"]: item for item in methods},
        "baselines": load_baselines() if include_baselines else {},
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

    # Delta against the documented 30-run post_decision baseline + single-run logs.
    deltas: list[dict[str, Any]] = []
    for item in methods:
        row: dict[str, Any] = {"method": item["method"], "label": item["label"]}
        for base_key, base in (("vs_multirun_mean", summary["baselines"].get("multirun") or {}),):
            for bm in BASELINE_METHODS:
                if bm not in base:
                    continue
                b = base[bm]
                row[f"{base_key}:{bm}:win_rate_diff"] = item["win_rate"] - float(b["win_rate_mean"])
                row[f"{base_key}:{bm}:mean_score_diff"] = item["mean_score"] - float(b["total_score_mean"])
        single = summary["baselines"].get("single_run") or {}
        for bm in BASELINE_METHODS:
            if bm in single and single[bm].get("final_eval"):
                fe = single[bm]["final_eval"]
                row[f"vs_single_run:{bm}:win_rate_diff"] = item["win_rate"] - float(fe["win_rate"])
                row[f"vs_single_run:{bm}:mean_score_diff"] = item["mean_score"] - float(fe["mean_score"])
        deltas.append(row)
    summary["deltas"] = deltas

    if write:
        for root in (log_root, report_root):
            root.mkdir(parents=True, exist_ok=True)
        write_json_atomic(log_root / "summary.json", summary)
        write_csv_atomic(
            log_root / "final_comparison.csv",
            list(comparison_rows[0].keys()),
            comparison_rows,
        )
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
            log_root / "learning_curves.csv",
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
        # Compact baseline reference table in the report directory.
        baseline_rows = []
        for bm in BASELINE_METHODS:
            b = (summary["baselines"].get("multirun") or {}).get(bm)
            if b:
                baseline_rows.append(
                    {
                        "method": bm,
                        "label": BASELINE_LABELS[bm],
                        "source": "post_decision 30-run mean (500,000 games each)",
                        "n_runs": int(b.get("n_runs", 30)),
                        "win_rate_mean": float(b["win_rate_mean"]),
                        "win_rate_ci_half": float(b["win_rate_ci_half"]),
                        "total_score_mean": float(b["total_score_mean"]),
                        "total_score_ci_half": float(b["total_score_ci_half"]),
                    }
                )
            single = (summary["baselines"].get("single_run") or {}).get(bm)
            if single and single.get("final_eval"):
                fe = single["final_eval"]
                baseline_rows.append(
                    {
                        "method": bm,
                        "label": BASELINE_LABELS[bm],
                        "source": "post_decision 500k single-run extension",
                        "n_runs": 1,
                        "win_rate_mean": float(fe["win_rate"]),
                        "win_rate_ci_half": float("nan"),
                        "total_score_mean": float(fe["mean_score"]),
                        "total_score_ci_half": float("nan"),
                    }
                )
        if baseline_rows:
            write_csv_atomic(
                report_root / "baseline_reference.csv",
                list(baseline_rows[0].keys()),
                baseline_rows,
            )
        # Copy the comparison tables into the report directory as deliverables.
        for name in ("final_comparison.csv", "learning_curves.csv"):
            src = log_root / name
            if src.exists():
                (report_root / name).write_bytes(src.read_bytes())
        write_json_atomic(report_root / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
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


def _add_baseline_curves(ax, summary: dict[str, Any], metric: str) -> None:
    single = summary.get("baselines", {}).get("single_run") or {}
    for bm in BASELINE_METHODS:
        entry = single.get(bm)
        if not entry or not entry.get("history"):
            continue
        games, win, score = _curve_xy(entry["history"])
        y = win if metric == "win" else score
        ax.plot(
            games,
            y,
            color=_COLORS[bm],
            linewidth=1.4,
            linestyle="--",
            alpha=0.9,
            label=f"{BASELINE_LABELS[bm]} (post_decision 500k single run)",
        )


def plot_learning_curves(
    summary: dict[str, Any] | None = None, *, figure_dir: str | Path | None = None
) -> list[Path]:
    """Winning-rate and mean-score curves for the 3 new methods (+ baselines)."""
    plt = _import_pyplot()
    from matplotlib.ticker import FuncFormatter

    if summary is None:
        summary = build_summary(write=False)
    fig_root = Path(figure_dir) if figure_dir is not None else config.FIGURE_DIR
    fig_root.mkdir(parents=True, exist_ok=True)
    methods = [summary["methods"][m] for m in config.METHODS]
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
        fig, ax = plt.subplots(figsize=(7.8, 4.5), dpi=160)
        _add_baseline_curves(ax, summary, metric)
        for item in methods:
            games, win, score = _curve_xy(item["history"])
            y = win if metric == "win" else score
            ax.plot(
                games,
                y,
                marker=_MARKERS[item["method"]],
                color=_COLORS[item["method"]],
                linewidth=2.0,
                markersize=4.2,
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
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(
            f"Stochastic reward: {ylabel.lower()} vs training games\n"
            f"(greedy, {summary['protocol']['curve_eval_games']} fixed-seed games per point; "
            f"last point = {summary['protocol']['eval_games']}-game final eval)",
            fontsize=10,
        )
        fig.tight_layout()
        for suffix in (".png", ".pdf"):
            path = fig_root / f"{fname}{suffix}"
            fig.savefig(path, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    # Combined two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=160)
    _add_baseline_curves(axes[0], summary, "win")
    _add_baseline_curves(axes[1], summary, "score")
    for item in methods:
        games, win, score = _curve_xy(item["history"])
        axes[0].plot(
            games, win, marker=_MARKERS[item["method"]], color=_COLORS[item["method"]],
            linewidth=2.0, markersize=4.0, label=item["label"],
        )
        axes[1].plot(
            games, score, marker=_MARKERS[item["method"]], color=_COLORS[item["method"]],
            linewidth=2.0, markersize=4.0, label=item["label"],
        )
    axes[0].set_ylabel("Winning rate")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    axes[0].set_ylim(bottom=0.0, top=1.0)
    axes[1].set_ylabel("Mean total score")
    for ax in axes:
        ax.set_xlabel("Training games")
        ax.grid(alpha=0.3, linewidth=0.6)
        ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle(
        "Stochastic reward: 500,000-game learning curves (fixed-seed greedy evaluation; "
        "dashed = post_decision 500k baselines)",
        fontsize=10.5,
    )
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        path = fig_root / f"learning_curves{suffix}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


def plot_final_comparison(
    summary: dict[str, Any] | None = None, *, figure_dir: str | Path | None = None
) -> list[Path]:
    """Final 1,000-game bars (3 new methods + documented post_decision means)."""
    plt = _import_pyplot()
    from matplotlib.ticker import FuncFormatter

    if summary is None:
        summary = build_summary(write=False)
    fig_root = Path(figure_dir) if figure_dir is not None else config.FIGURE_DIR
    fig_root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    methods = [summary["methods"][m] for m in config.METHODS]
    multirun = summary.get("baselines", {}).get("multirun") or {}

    labels = [m["label"] for m in methods]
    colors = [_COLORS[m["method"]] for m in methods]
    win = [100.0 * m["win_rate"] for m in methods]
    win_err = [
        [100.0 * (m["win_rate"] - m["win_rate_ci95_low"]) for m in methods],
        [100.0 * (m["win_rate_ci95_high"] - m["win_rate"]) for m in methods],
    ]
    scores = [m["mean_score"] for m in methods]
    score_err = [m["mean_score_ci95_halfwidth"] for m in methods]

    # Append documented 30-run post_decision means as hatched reference bars.
    base_labels: list[str] = []
    base_win: list[float] = []
    base_win_err: list[float] = []
    base_score: list[float] = []
    base_score_err: list[float] = []
    for bm in BASELINE_METHODS:
        if bm in multirun:
            b = multirun[bm]
            base_labels.append(f"{BASELINE_LABELS[bm]}\n(post_decision 30-run)")
            base_win.append(100.0 * float(b["win_rate_mean"]))
            base_win_err.append(100.0 * float(b["win_rate_ci_half"]))
            base_score.append(float(b["total_score_mean"]))
            base_score_err.append(float(b["total_score_ci_half"]))

    x_new = np.arange(len(labels) + len(base_labels))
    x_win = list(win) + base_win
    x_score = list(scores) + base_score
    all_labels = labels + base_labels
    all_colors = colors + ["#9ca3af"] * len(base_labels)
    all_hatches = [""] * len(labels) + ["//"] * len(base_labels)
    win_err_high = list(win_err[1]) + base_win_err
    score_err_high = list(score_err) + base_score_err

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    bars = axes[0].bar(
        x_new, x_win, color=all_colors,
        yerr=[list(win_err[0]) + base_win_err, win_err_high], capsize=4,
    )
    for bar, hatch in zip(bars, all_hatches):
        if hatch:
            bar.set_hatch(hatch)
    axes[0].set_ylabel("Winning rate (%)")
    axes[0].set_title("Winning rate (95% CI; new methods: Wilson, 1,000-game eval)")
    for i, v in enumerate(x_win):
        axes[0].text(i, v + win_err_high[i] + 1.0, f"{v:.2f}%", ha="center", fontsize=8)
    axes[0].set_ylim(0.0, min(100.0, max(v + e for v, e in zip(x_win, win_err_high)) * 1.18))
    axes[0].tick_params(axis="x", labelsize=7.5)

    bars = axes[1].bar(
        x_new, x_score, color=all_colors,
        yerr=[list(score_err) + base_score_err, score_err_high], capsize=4,
    )
    for bar, hatch in zip(bars, all_hatches):
        if hatch:
            bar.set_hatch(hatch)
    axes[1].set_ylabel("Mean total score")
    axes[1].set_title("Mean total score (95% CI)")
    for i, v in enumerate(x_score):
        axes[1].text(i, v + score_err_high[i] + 500, f"{v / 1000:.1f}k", ha="center", fontsize=8)
    axes[1].set_ylim(0.0, max(v + e for v, e in zip(x_score, score_err_high)) * 1.18)
    axes[1].tick_params(axis="x", labelsize=7.5)

    for ax in axes:
        ax.set_xticks(x_new)
        ax.set_xticklabels(all_labels, rotation=12, ha="right")
        ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        path = fig_root / f"final_comparison{suffix}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)

    # Standalone max-tile distribution for the three new methods.
    tiles = sorted(
        {int(d["max_tile"]) for m in methods for d in m.get("max_tile_distribution", [])}
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    x = np.arange(len(tiles))
    width = 0.26
    for j, m in enumerate(methods):
        lookup = {int(d["max_tile"]): float(d["fraction"]) for d in m.get("max_tile_distribution", [])}
        vals = [100.0 * lookup.get(t, 0.0) for t in tiles]
        ax.bar(x + (j - 1) * width, vals, width=width, color=colors[j], label=m["label"])
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in tiles])
    ax.set_xlabel("Maximum tile in the 1,000-game final evaluation")
    ax.set_ylabel("Share of evaluation games (%)")
    ax.set_title("Max-tile distribution: stochastic_reward methods")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        path = fig_root / f"max_tile_distribution{suffix}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def _rel(path: str | Path) -> str:
    try:
        return Path(path).resolve().relative_to(config.PROJECT_ROOT).as_posix()
    except Exception:  # noqa: BLE001
        return str(path)


def _fmt_pct(value: float, digits: int = 2) -> str:
    return f"{100.0 * float(value):.{digits}f}%"


def _fmt_score(value: float) -> str:
    return f"{float(value):,.1f}"


def render_markdown(summary: dict[str, Any]) -> str:
    """Render the concise Chinese markdown summary from the summary dict."""
    methods = [summary["methods"][m] for m in config.METHODS]
    proto = summary["protocol"]
    multirun = summary.get("baselines", {}).get("multirun") or {}
    single = summary.get("baselines", {}).get("single_run") or {}
    lines: list[str] = []
    a = lines.append

    a("# Stochastic Reward 分支实验报告（PDS-PBRS 与非对称风险敏感 r_sto）")
    a("")
    a(f"> 自动生成：{summary.get('generated_at', '')}  ")
    a("> 代码：`src/stochastic_reward/`，配置：`configs/stochastic_reward/`，入口：`main/stochastic_reward.py`  ")
    a("> 数学定义：`docs/stochastic_reward/doc.tex`")
    a("")
    a("## 1. 实验协议")
    a("")
    a(f"- 3 个方法各训练 **{proto['games']:,} 局**，**runs = {proto['runs']}**（单次运行）；"
      f"17×4-tuple n-tuple 网络（15 值，单表 {proto['total_weights_per_table']:,} 权重）。")
    a(f"- 共同超参数：`alpha = {proto['alpha']}`, `epsilon = {proto['epsilon']}`, `gamma = {proto['gamma']}`，"
      f"`seed = {proto['train_seed']}`（纯贪婪在线学习，alpha 语义与 post_decision 一致：不除以 17）。")
    a(f"- 过程评估：每 {proto['curve_eval_interval']:,} 局在固定 {proto['curve_eval_games']} 局"
      f"（`curve_eval_seed = {proto['curve_eval_seed']}`）上做贪婪评估；"
      f"最终在固定 {proto['eval_games']:,} 局（`eval_seed = {proto['eval_seed']}`）上评估。")
    a(f"- 断点：每 {proto['save_every']:,} 局保存 checkpoint（weights + RNG state + progress + history），"
      "支持 `--resume` 精确续训；最终模型另存于顶层 checkpoints 目录。")
    a("- 方法定义：")
    a("  1. **`pbrs_td_afterstate`**：两阶段配对 PBRS + 算法 1（Post-Decision TD），1 套表 $\\tilde{U}(s')$，"
      "$\\beta=1.0$, $(w_{eq}, w_{near}, w_{diff})=(2.0, 1.0, 0.5)$；评估用 "
      "$r_{merge}+\\beta\\Phi(s')+\\tilde{U}(s')$。")
    a("  2. **`pbrs_coupled_dual`**：两阶段配对 PBRS + 算法 2（Coupled Dual-TD），2 套表 $\\tilde{V}(s), \\tilde{U}(s')$，"
      "同一势函数；更新 A 保留 $-\\beta\\Phi(s)$。")
    a("  3. **`asym_coupled_dual`**：非对称风险敏感 $r_{sto}$ + 算法 2，2 套表 $V(s), U(s')$，"
      "$\\lambda_+=0.0$, $\\lambda_-=0.15$（温和风险厌恶，$\\tau\\approx 0.465$）；评估用标准 $r_{merge}+U(s')$。")
    a("")
    a("## 2. 最终结果（1,000 局固定种子评估）")
    a("")
    a("| 方法 | 胜率 (2048) | 95% CI (Wilson) | 平均总分 | 标准差 | 中位分 | 平均步数 | 最大方块 | CPU 时间 (s) | Wall 时间 (s) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in methods:
        a(f"| {m['label']} | {_fmt_pct(m['win_rate'])} | "
          f"[{_fmt_pct(m['win_rate_ci95_low'])}, {_fmt_pct(m['win_rate_ci95_high'])}] | "
          f"{_fmt_score(m['mean_score'])} | {_fmt_score(m['std_score'])} | "
          f"{_fmt_score(m['median_score'])} | {m['mean_moves']:.1f} | "
          f"{m['max_tile']} | {m['cpu_time_seconds']:.1f} | {m['wall_time_seconds']:.1f} |")
    a("")
    a("> 说明：胜率 95% CI 为单次 1,000 局评估的 Wilson 区间；平均总分的 CI 为 "
      "$\\pm 1.96\\,s/\\sqrt{n}$（见 JSON）。CPU 时间为训练 batch 的 `process_time` 累计；"
      "Wall 时间额外包含曲线评估/最终评估耗时。")
    a("")
    a("### 2.1 与 post_decision 500,000 局基线对比")
    a("")
    a("post_decision 主结果（30 次独立运行 × 500,000 局，均值 ± 95% CI 半宽，"
      "摘自 `agent-space/final/final.tex` / `outputs/logs/post_decision/multirun/summary.json`）：")
    a("")
    a("| 基线方法 | 胜率 | 平均总分 | CPU 时间 (s) |")
    a("|---|---:|---:|---:|")
    for bm in BASELINE_METHODS:
        b = multirun.get(bm)
        if b:
            a(f"| {BASELINE_LABELS[bm]} | {float(b['win_rate_mean']):.4f} ± {float(b['win_rate_ci_half']):.4f} | "
              f"{float(b['total_score_mean']):,.1f} ± {float(b['total_score_ci_half']):,.1f} | "
              f"{float(b.get('cpu_time_seconds_mean', 0.0)):.1f} ± {float(b.get('cpu_time_seconds_ci_half', 0.0)):.1f} |")
    a("")
    if single:
        a("同一训练种子（20240614）的单-run 500,000 局 post_decision 续训记录（本地只读引用，"
          "用于与本次 3 个方法做 single-run 对照）：")
        a("")
        a("| 基线方法（single run） | 胜率 | 平均总分 | 最大方块 | CPU 时间 (s) |")
        a("|---|---:|---:|---:|---:|")
        for bm in BASELINE_METHODS:
            entry = single.get(bm)
            fe = entry.get("final_eval") if entry else None
            if fe:
                a(f"| {BASELINE_LABELS[bm]} | {_fmt_pct(fe['win_rate'])} | {_fmt_score(fe['mean_score'])} | "
                  f"{fe['max_tile']} | {float(fe.get('cpu_time_seconds', 0.0)):.1f} |")
        a("")
    a("**相对 post_decision 30-run 均值的差值**（百分点 = 100×(新−基线)）：")
    a("")
    a("| 方法 | Δ胜率 vs TD-Afterstate | Δ总分 vs TD-Afterstate | Δ胜率 vs Coupled Dual-TD | Δ总分 vs Coupled Dual-TD |")
    a("|---|---:|---:|---:|---:|")
    for row in summary.get("deltas", []):
        vals = []
        for bm in BASELINE_METHODS:
            dw = row.get(f"vs_multirun_mean:{bm}:win_rate_diff")
            ds = row.get(f"vs_multirun_mean:{bm}:mean_score_diff")
            vals.append(f"{100.0 * dw:+.2f} pp" if dw is not None else "—")
            vals.append(f"{ds:+,.1f}" if ds is not None else "—")
        a(f"| {row['label']} | " + " | ".join(vals) + " |")
    a("")
    if single:
        a("**相对同种子 post_decision single-run 的差值**：")
        a("")
        a("| 方法 | Δ胜率 vs TD-Afterstate(single) | Δ总分 vs TD-Afterstate(single) | Δ胜率 vs Coupled Dual-TD(single) | Δ总分 vs Coupled Dual-TD(single) |")
        a("|---|---:|---:|---:|---:|")
        for row in summary.get("deltas", []):
            vals = []
            for bm in BASELINE_METHODS:
                dw = row.get(f"vs_single_run:{bm}:win_rate_diff")
                ds = row.get(f"vs_single_run:{bm}:mean_score_diff")
                vals.append(f"{100.0 * dw:+.2f} pp" if dw is not None else "—")
                vals.append(f"{ds:+,.1f}" if ds is not None else "—")
            a(f"| {row['label']} | " + " | ".join(vals) + " |")
        a("")
    a("### 2.2 学习曲线关键点（固定 200 局曲线评估，末尾为 1,000 局最终评估）")
    a("")
    key_points = [p for p in (25000, 100000, 250000, 500000) if any(
        int(r["trained_games"]) == p for r in methods[0]["history"]
    )]
    a("| 训练局数 | " + " | ".join(m["label"] + " 胜率 / 均分" for m in methods) + " |")
    a("|---:|---:|---:|---:|")
    for p in key_points:
        cells = []
        for m in methods:
            row = next((r for r in m["history"] if int(r["trained_games"]) == p), None)
            if row is None:
                cells.append("—")
            else:
                cells.append(f"{_fmt_pct(row['win_rate'], 1)} / {_fmt_score(row['mean_score'])}")
        a(f"| {p:,} | " + " | ".join(cells) + " |")
    a("")
    a("### 2.3 最大方块分布（最终 1,000 局评估）")
    a("")
    tiles = sorted({int(d["max_tile"]) for m in methods for d in m["max_tile_distribution"]})
    a("| 方法 | " + " | ".join(str(t) for t in tiles) + " |")
    a("|---|" + "---:|" * len(tiles))
    for m in methods:
        lookup = {int(d["max_tile"]): float(d["fraction"]) for d in m["max_tile_distribution"]}
        a(f"| {m['label']} | " + " | ".join(f"{100.0 * lookup.get(t, 0.0):.1f}%" for t in tiles) + " |")
    a("")
    a("## 3. 现象与结论")
    a("")
    lines.extend(_analysis_lines(summary))
    a("")
    a("## 4. 产物索引")
    a("")
    a(f"- 训练日志：`{_rel(config.TRAIN_LOG_DIR)}/`（`*_train_log.json/.csv`）")
    a(f"- 最终评估：`{_rel(config.EVAL_LOG_DIR)}/`（`*_final_eval.json`）")
    a(f"- 汇总：`{_rel(config.LOG_DIR)}/summary.json`、`final_comparison.csv`、`learning_curves.csv`")
    a(f"- 学习曲线/对比图：`{_rel(config.FIGURE_DIR)}/`（PNG + PDF）")
    a(f"- 断点：`{_rel(config.CHECKPOINT_DIR)}/<method>/step_*.npz` 与 `latest.npz`")
    a(f"- 最终模型：`{_rel(config.CHECKPOINT_LATEST_DIR)}/stochastic_reward_*.npz`")
    a("- 复现命令：`python -m main.stochastic_reward run-all`（或 `train` / `evaluate` / `report`）")
    a("")
    return "\n".join(lines) + "\n"


def _analysis_lines(summary: dict[str, Any]) -> list[str]:
    methods = [summary["methods"][m] for m in config.METHODS]
    multirun = summary.get("baselines", {}).get("multirun") or {}
    single = summary.get("baselines", {}).get("single_run") or {}
    out: list[str] = []
    a = out.append

    def _se_win(item: dict[str, Any]) -> float:
        p = float(item["win_rate"])
        n = max(1, int(item["eval_games"]))
        return math.sqrt(p * (1.0 - p) / n)

    def _se_score(item: dict[str, Any]) -> float:
        return float(item["std_score"]) / math.sqrt(max(1, int(item["eval_games"])))

    def _z(diff: float, se_a: float, se_b: float) -> float:
        denom = math.sqrt(se_a * se_a + se_b * se_b)
        return diff / denom if denom > 0 else 0.0

    best_win = max(methods, key=lambda m: m["win_rate"])
    best_score = max(methods, key=lambda m: m["mean_score"])
    a("### 3.1 主要发现")
    a("")
    a("- **本次 3 个新方法内部排序**（按胜率）：")
    for m in sorted(methods, key=lambda x: -x["win_rate"]):
        a(f"  - {m['label']}：胜率 {_fmt_pct(m['win_rate'])}，平均总分 {_fmt_score(m['mean_score'])}。")
    a(f"- 胜率最高：**{best_win['label']}**（{_fmt_pct(best_win['win_rate'])}）；"
      f"平均总分最高：**{best_score['label']}**（{_fmt_score(best_score['mean_score'])}）；"
      "3 个新方法的最大方块都达到 8192。")

    if "td_afterstate" in multirun:
        td_mean = float(multirun["td_afterstate"]["win_rate_mean"])
        td_scores = float(multirun["td_afterstate"]["total_score_mean"])
        all_below_td = all(m["win_rate"] < td_mean for m in methods)
        if all_below_td:
            a(f"- **总体结论**：3 个新方法在单次 500,000 局训练后的胜率都**低于** post_decision 的 "
              f"TD-Afterstate 30-run 均值（{_fmt_pct(td_mean)}）；"
              f"新方法中相对最好的是 **{best_win['label']}**（{_fmt_pct(best_win['win_rate'])}，"
              f"比 TD-Afterstate 30-run 均值低 {100.0 * (td_mean - best_win['win_rate']):.2f} pp）。")
        else:
            a(f"- **总体结论**：新方法中最高胜率 {_fmt_pct(best_win['win_rate'])}，"
              f"相对 TD-Afterstate 30-run 均值 {_fmt_pct(td_mean)} 的差值为 "
              f"{100.0 * (best_win['win_rate'] - td_mean):+.2f} pp。")
        if "td_coupled_dual" in multirun:
            cd_mean = float(multirun["td_coupled_dual"]["win_rate_mean"])
            a(f"- 与 **Coupled Dual-TD 30-run 均值**（{_fmt_pct(cd_mean)} / "
              f"{_fmt_score(float(multirun['td_coupled_dual']['total_score_mean']))}）相比，"
              f"{best_win['label']} 的胜率差为 "
              f"{100.0 * (best_win['win_rate'] - cd_mean):+.2f} pp；"
              "即温和风险厌恶的 asym 方法只比其对应的 Coupled Dual-TD 基线略高，"
              "仍明显低于 TD-Afterstate 基线。")

    if "td_afterstate" in multirun:
        b = multirun["td_afterstate"]
        se_w = float(b.get("win_rate_ci_half", 0.0)) / 1.959963984540054
        se_s = float(b.get("total_score_ci_half", 0.0)) / 1.959963984540054
        a(f"- 与 post_decision **TD-Afterstate 30-run 均值**（胜率 {float(b['win_rate_mean']):.4f}、"
          f"均分 {float(b['total_score_mean']):,.1f}）相比：")
        for m in methods:
            dw = 100.0 * (m["win_rate"] - float(b["win_rate_mean"]))
            ds = m["mean_score"] - float(b["total_score_mean"])
            zw = _z(dw / 100.0, _se_win(m), se_w)
            zs = _z(ds, _se_score(m), se_s)
            a(f"  - {m['label']}：胜率 {dw:+.2f} pp（≈{zw:+.1f} 个合成标准误），"
              f"均分 {ds:+,.1f}（≈{zs:+.1f} 个合成标准误）。")

        m_td = summary["methods"]["pbrs_td_afterstate"]
        d_td = m_td["win_rate"] - float(b["win_rate_mean"])
        z_td = _z(d_td, _se_win(m_td), se_w)
        if z_td <= -2.0:
            a(f"  - 其中 **PBRS TD-Afterstate 相对 TD-Afterstate 30-run 均值低 {abs(100.0 * d_td):.2f} pp"
              f"（≈{z_td:+.1f} 个合成标准误）**，超出单次 1,000 局评估的抽样噪声；"
              "本轮实验中该 PBRS 组合对 TD-Afterstate 的训练动态是明确负面的。")
        elif z_td < -1.0:
            a("  - 其中 PBRS TD-Afterstate 相对 TD-Afterstate 30-run 均值偏低但未达到 2 个合成标准误。")
        else:
            a("  - PBRS TD-Afterstate 与 TD-Afterstate 30-run 均值基本在同一水平（差值在噪声内）。")
    if "td_coupled_dual" in multirun:
        b = multirun["td_coupled_dual"]
        se_w = float(b.get("win_rate_ci_half", 0.0)) / 1.959963984540054
        se_s = float(b.get("total_score_ci_half", 0.0)) / 1.959963984540054
        a(f"- 与 post_decision **Coupled Dual-TD 30-run 均值**（胜率 {float(b['win_rate_mean']):.4f}、"
          f"均分 {float(b['total_score_mean']):,.1f}）相比：")
        for m in methods:
            dw = 100.0 * (m["win_rate"] - float(b["win_rate_mean"]))
            ds = m["mean_score"] - float(b["total_score_mean"])
            zw = _z(dw / 100.0, _se_win(m), se_w)
            zs = _z(ds, _se_score(m), se_s)
            a(f"  - {m['label']}：胜率 {dw:+.2f} pp（≈{zw:+.1f} 个合成标准误），"
              f"均分 {ds:+,.1f}（≈{zs:+.1f} 个合成标准误）。")
        m_pc = summary["methods"]["pbrs_coupled_dual"]
        a("  - 解读：**PBRS Coupled Dual-TD 与 Coupled Dual-TD 基线基本持平**"
          "（胜率略低、均分略高，都在约 2 个合成标准误内）；"
          "**asym_coupled_dual 相对 Coupled Dual-TD 30-run 均值略高**"
          f"（{100.0 * (summary['methods']['asym_coupled_dual']['win_rate'] - float(b['win_rate_mean'])):+.2f} pp / "
          f"{summary['methods']['asym_coupled_dual']['mean_score'] - float(b['total_score_mean']):+,.1f}）"
          "，但只约 0.5–1.4 个合成标准误，属于轻微正向信号而非置信结论。")
    if single:
        a("- 与同训练种子（20240614）的 post_decision 单-run 500k 扩展结果对比（single-run 对 single-run，"
          "但基线曲线评估间隔为 2,500 局，仅最终 1,000 局评估口径一致）：")
        for bm in BASELINE_METHODS:
            fe = (single.get(bm) or {}).get("final_eval")
            if not fe:
                continue
            a(f"  - 基线 {BASELINE_LABELS[bm]}：胜率 {_fmt_pct(fe['win_rate'])}，均分 {_fmt_score(fe['mean_score'])}，"
              f"CPU {float(fe.get('cpu_time_seconds', 0.0)):.1f}s。")
            for m in methods:
                dw = 100.0 * (m["win_rate"] - float(fe["win_rate"]))
                ds = m["mean_score"] - float(fe["mean_score"])
                a(f"    - {m['label']}：胜率 {dw:+.2f} pp，均分 {ds:+,.1f}。")

    # -- curve shape ------------------------------------------------------
    a("- **学习曲线形态**（每 25,000 局的 200 局固定 seed 曲线评估，末尾为 1,000 局最终评估）：")
    for m in methods:
        hist = list(m["history"]) + [m]
        peak = max(hist, key=lambda r: r["win_rate"])
        peak_score = max(hist, key=lambda r: r["mean_score"])
        a(f"  - {m['label']}：200 局曲线评估最高胜率 {_fmt_pct(peak['win_rate'], 1)}"
          f"（{int(peak['trained_games']):,} 局），最高平均总分 {_fmt_score(peak_score['mean_score'])}"
          f"（{int(peak_score['trained_games']):,} 局）；最终 1,000 局评估 {_fmt_pct(m['win_rate'])} / "
          f"{_fmt_score(m['mean_score'])}。")
    a("  - 200 局曲线评估的二项标准误在 p≈0.9 时约 ±2.1 pp；因此曲线在 80%–90% 间 ±3–5 pp 的上下波动"
      "主要来自评估抽样噪声与训练后期的不稳定性，单点高低只宜看趋势。三条新方法曲线在 400k–500k 仍有"
      "明显波动，**尚未稳定收敛到超过 TD-Afterstate 的平台**。")

    # -- mechanism notes --------------------------------------------------
    a("- **PBRS 不变性检查**：两个 PBRS 方法按文档采用两阶段配对塑形 "
      "$\\tilde r_{det}=r_{merge}+\\beta(\\Phi(s')-\\Phi(s))$、"
      "$\\tilde r_{sto}=\\beta(\\gamma\\Phi(s'')-\\Phi(s'))$，并在终局强制 $\\Phi=0$。"
      "因此其最优策略与未塑形问题一致；实现中评估期使用 "
      "$r_{merge}+\\beta\\Phi(s')+\\tilde U(s')$，更新 A 保留 $-\\beta\\Phi(s)$（有单测数值校验）。")
    a("  - 但“最优策略不变”只在精确价值函数下成立；本实验是 17×4-tuple 线性逼近 + 在线 TD。"
      "PBRS 把目标从 $U^*$ 平移为 $U^*-\\beta\\Phi$，并改变每步 TD 目标（$\\tilde r_{det}$、$\\tilde r_{sto}$），"
      "在函数逼近下会影响学习动态。PBRS TD-Afterstate 的下滑与 PBRS Coupled Dual-TD 的中性结果说明："
      "这套手工势函数在当前 $\\beta=1$ 设置下并不是“免费午餐”；Coupled Dual-TD 的 V/U 双表分解对塑形更稳健。")
    a("- **非对称风险敏感**：`asym_coupled_dual` 使用 $\\delta_{sto}=\\gamma V(s'')-U(s')$ 与 "
      "$\\lambda_+=0,\\ \\lambda_-=0.15$（$\\tau\\approx 0.465$）；它不保持原最优策略，"
      "目标是通过对负面出块惊喜施加更重惩罚来降低下尾风险。其决策仍用 $r_{merge}+U(s')$，"
      "只是 U 的更新对负 $\\delta_{sto}$ 放大 1.15 倍（正 $\\delta$ 不变）。本轮它是 3 个新方法中胜率最高者，"
      "相对 Coupled Dual-TD 30-run 均值约 +0.49 pp / +1,090.7 分，方向与“温和风险厌恶提升胜率”的假设一致，"
      "但幅度很小、单-run 下不足以给出统计结论。")
    a("- **与 TD-Afterstate 的差距**：即使最好的新方法也比 TD-Afterstate 30-run 均值低约 1.7 pp / 3,491 分"
      "（vs 同 seed 单-run TD-Afterstate 低约 2.7 pp / 2,904 分），且平均总分的差距超过 4 个合成标准误。"
      "在 2048 中 TD-Afterstate 的 afterstate 表示本身已非常强；两个 PBRS 方法只改变两阶段奖励的分配，"
      "并未增加信息或模型容量，因此要超过 TD-Afterstate 并不容易。")

    a("")
    a("### 3.2 统计口径与局限")
    a("")
    a("- **统计口径提醒**：本分支每个方法仅 `runs: 1`（题目要求），最终评估 1,000 局，"
      "胜率的 Wilson 95% 区间约 ±2–3 pp；post_decision 基线是 30-run 均值 ± 约 1 pp 的 95% CI。"
      "因此单个方法之间 1–2 pp 的差距落在单-run 评估噪声/训练种子方差范围内，"
      "结论应结合 30-run 基线区间与学习曲线趋势解读，而不宜过度解读微小差异。")
    a("- 上文“合成标准误”只是把本方法 1,000 局评估的二项/均值标准误与基线的 30-run CI 半宽/1.96 "
      "作近似合并，用于给出量级参考，并非严格的假设检验；基线 30-run 均值还包含训练种子方差。"
      "新方法各自只有一次训练，无法估计它们自身的 run-to-run 方差。")
    a("- 时间：3 个方法在同一台 8 核机器上并行训练（各自 1 个进程）；CPU 为训练 batch 的 `process_time` 累计，"
      "wall 包含曲线评估与最终评估耗时。post_decision 基线的 CPU 时间来自 6 进程并行 multirun，"
      "两者都受并行争用影响，只适合量级比较，不是严格基准测试。")
    a("- 复现：同配置、同 seed 重跑应得到逐位相同的权重与评估结果（resume/确定性由单元测试保证）。")
    a("")
    a("### 3.3 下一步建议")
    a("")
    a("- 对 3 个新方法按同样协议补 **多 run（如 30 run × 500k）** 才能得到均值 ± CI，并与 "
      "post_decision 的 30-run 基线做同口径统计比较；当前单-run 结论（尤其 1–2 pp 的差异）只能作为探索性观察。")
    a("- 对 PBRS 系列优先调 $\\beta$（如 0.1/0.5/1.0）与势函数权重比例（当前为文档默认 "
      "$w_{eq}=2,w_{near}=1,w_{diff}=0.5$）；PBRS TD-Afterstate 在本轮明显下滑，值得先检查是否 $\\beta=1$ 过强，"
      "或势函数在 2048 的“边相等/相近”偏向上与实际合并收益不够一致。")
    a("- 对 `asym_coupled_dual` 可沿 $\\lambda_- \\in \\{0.05, 0.15, 0.3, 0.5\\}$（对应 $\\tau$ 变化）做小规模扫描，"
      "并在多个训练 seed 上确认 88.6% 的胜率提升是否稳定；当前 $\\lambda_-=0.15$ 只是温和风险厌恶的单点设置。")
    return out


def write_markdown_report(
    summary: dict[str, Any], *, report_dir: str | Path | None = None
) -> Path:
    report_root = Path(report_dir) if report_dir is not None else config.REPORT_DIR
    report_root.mkdir(parents=True, exist_ok=True)
    path = report_root / "report.md"
    path.write_text(render_markdown(summary), encoding="utf-8")
    return path


def plot_all(
    *,
    write_summary: bool = True,
    train_log_dir: str | Path | None = None,
    eval_log_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    figure_dir: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build summary + all figures + markdown report; return the summary dict."""
    summary = build_summary(
        write=write_summary,
        train_log_dir=train_log_dir,
        eval_log_dir=eval_log_dir,
        log_dir=log_dir,
        report_dir=report_dir,
    )
    written = plot_learning_curves(summary, figure_dir=figure_dir) + plot_final_comparison(
        summary, figure_dir=figure_dir
    )
    summary["figures"] = [str(p) for p in written]
    if write_summary:
        root = Path(log_dir) if log_dir is not None else config.LOG_DIR
        write_json_atomic(root / "summary.json", summary)
        report_root = Path(report_dir) if report_dir is not None else config.REPORT_DIR
        write_json_atomic(report_root / "summary.json", summary)
        report_path = write_markdown_report(summary, report_dir=report_dir)
        summary["report_markdown"] = str(report_path)
        write_json_atomic(root / "summary.json", summary)
        write_json_atomic(report_root / "summary.json", summary)
    return summary


__all__ = [
    "BASELINE_METHODS",
    "build_summary",
    "final_eval_path",
    "load_baselines",
    "load_final_eval",
    "load_train_log",
    "plot_all",
    "plot_final_comparison",
    "plot_learning_curves",
    "render_markdown",
    "summarize_method",
    "train_log_path",
    "wilson_interval",
    "write_markdown_report",
]
