"""Matplotlib figures for the Deep RL reports (no model / training imports).

Two kinds of figures are produced:

* per-method learning curves (two stacked panels: winning rate and average
  total score), with evaluation-game-level 95% CI error bars at all 51
  checkpoints;
* two five-series merged comparison figures (winning rate / average total
  score vs training games), where the 2014 series are 30-run means with 95%
  CI bands and the new series are single-run curves with evaluation-game-level
  CI bands.  Both merged figures share exactly the same legend names, colours,
  line styles and markers.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless, deterministic rendering

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.baseline import BaselineData  # noqa: E402
from src.deep_rl.reporting.new_methods import MethodData  # noqa: E402
from src.deep_rl.reporting.paths import (  # noqa: E402
    BASELINE_METHODS,
    METHODS,
    NEW_CURVE_STYLE,
    SERIES_ORDER,
    SERIES_STYLE,
)

#: Colours / typography shared with the 2014 reproduction figures where possible.
GRID_COLOR = "#e2e8f0"
SPINE_COLOR = "#94a3b8"
TICK_COLOR = "#475569"
MUTED_INK = "#64748b"
DPI = 300


def apply_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.labelsize": 9.8,
            "axes.titlesize": 10.2,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.8,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
        }
    )


# ---------------------------------------------------------------------------
# Array helpers
# ---------------------------------------------------------------------------
def _as_float_list(values: Iterable[Any]) -> np.ndarray:
    out: list[float] = []
    for value in values:
        if value is None:
            out.append(float("nan"))
        else:
            out.append(float(value))
    return np.asarray(out, dtype=np.float64)


def _finite_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(arrays[0].shape[0], dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array)
    return mask


def _band_segments(
    x: np.ndarray, low: np.ndarray, high: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split a CI band into contiguous runs of finite points."""
    segments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    valid = np.isfinite(x) & np.isfinite(low) & np.isfinite(high)
    start: int | None = None
    for index, is_valid in enumerate(valid):
        if is_valid and start is None:
            start = index
        if start is not None and (not is_valid or index == len(valid) - 1):
            end = index if is_valid and index == len(valid) - 1 else index - 1
            if end >= start:
                segments.append((x[start : end + 1], low[start : end + 1], high[start : end + 1]))
            start = None
    return segments


def _style_axes(ax: Any) -> None:
    ax.grid(True, which="major", axis="both", color=GRID_COLOR, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        which="major",
        length=3.2,
        width=0.7,
        color=SPINE_COLOR,
        labelcolor=TICK_COLOR,
        pad=3.0,
    )


def _score_ticks(max_value: float) -> tuple[float, list[float]]:
    # Adaptive tick spacing so that high-scoring runs (e.g. 300k+) still get a
    # readable number of y ticks instead of dozens of 20k ticks.
    if max_value <= 30_000:
        step = 5_000.0
    elif max_value <= 100_000:
        step = 10_000.0
    elif max_value <= 250_000:
        step = 20_000.0
    elif max_value <= 600_000:
        step = 50_000.0
    else:
        step = 100_000.0
    top = max(step, math.ceil(max_value / step) * step)
    ticks = [float(value) for value in np.arange(0.0, top + step / 2.0, step)]
    return top, ticks


def _save_figure(fig: Any, pdf_path: Path, png_path: Path, *, dpi: int = DPI) -> dict[str, Path]:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
        fig.savefig(png_path, format="png", dpi=int(dpi), bbox_inches="tight", pad_inches=0.06)
    finally:
        plt.close(fig)
    return {"pdf": pdf_path, "png": png_path}


# ---------------------------------------------------------------------------
# Per-method learning curve (winning rate + average total score)
# ---------------------------------------------------------------------------
def build_method_curve_figure(data: MethodData) -> Any:
    """Build the two-panel figure for one new method (no file written)."""
    apply_matplotlib_style()
    style = NEW_CURVE_STYLE[data.method]
    color = style["color"]
    marker = style["marker"]
    linestyle = style["linestyle"]
    n_ckpt = len(data.points)

    x = np.asarray([p.games_k for p in data.points], dtype=np.float64)
    win_mean = _as_float_list(p.winning_rate for p in data.points)
    win_low = _as_float_list(p.winning_rate_ci_low for p in data.points)
    win_high = _as_float_list(p.winning_rate_ci_high for p in data.points)
    score_mean = _as_float_list(p.mean_total_score for p in data.points)
    score_low = _as_float_list(p.mean_total_score_ci_low for p in data.points)
    score_high = _as_float_list(p.mean_total_score_ci_high for p in data.points)

    fig, (ax_win, ax_score) = plt.subplots(
        2,
        1,
        figsize=(7.4, 6.1),
        sharex=True,
        layout="constrained",
    )

    def draw_metric(
        ax: Any,
        mean: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        ylabel: str,
        color_: str,
    ) -> None:
        # CI error bars only where the CI is finite (the 0-games point may have none).
        ci_mask = _finite_mask(x, mean, low, high)
        if ci_mask.any():
            lower_err = np.maximum(0.0, mean[ci_mask] - low[ci_mask])
            upper_err = np.maximum(0.0, high[ci_mask] - mean[ci_mask])
            ax.errorbar(
                x[ci_mask],
                mean[ci_mask],
                yerr=np.vstack([lower_err, upper_err]),
                fmt="none",
                ecolor=color_,
                elinewidth=0.9,
                capsize=2.1,
                capthick=0.8,
                alpha=0.55,
                zorder=2,
            )
        mean_mask = _finite_mask(x, mean)
        if mean_mask.any():
            ax.plot(
                x[mean_mask],
                mean[mean_mask],
                color=color_,
                linestyle=linestyle,
                linewidth=1.9,
                marker=marker,
                markersize=4.1,
                markevery=5,
                markerfacecolor=color_,
                markeredgecolor="white",
                markeredgewidth=0.55,
                zorder=3,
                label=f"Mean ({n_ckpt} checkpoints)",
            )

    draw_metric(
        ax_win,
        win_mean,
        win_low,
        win_high,
        ylabel="Winning rate",
        color_=color,
    )
    ax_win.set_ylim(0.0, 1.0)
    ax_win.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_win.set_ylabel("Winning rate")
    ax_win.set_title("(a) Winning rate", loc="left", color="#1f2937", fontweight="bold")

    draw_metric(
        ax_score,
        score_mean,
        score_low,
        score_high,
        ylabel="Average total score",
        color_=color,
    )
    finite_high = score_high[np.isfinite(score_high)]
    finite_mean = score_mean[np.isfinite(score_mean)]
    top_candidates = np.concatenate([finite_high, finite_mean]) if (finite_high.size or finite_mean.size) else np.array([0.0])
    top, ticks = _score_ticks(float(np.nanmax(top_candidates)))
    ax_score.set_ylim(0.0, top)
    ax_score.set_yticks(ticks)
    ax_score.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:,.0f}"))
    ax_score.set_ylabel("Average total score")
    ax_score.set_title("(b) Average total score", loc="left", color="#1f2937", fontweight="bold")

    if getattr(data, "early_stopped", False):
        stop_k = data.final_point.games_k
        for ax in (ax_win, ax_score):
            ax.axvline(stop_k, color="#64748b", linestyle=":", linewidth=1.1, zorder=1.5)
        ax_win.text(
            stop_k + 5.0,
            0.955,
            f"early stop at {int(data.final_point.training_games):,} games\n"
            f"(user-authorized; planned {int(getattr(data, 'planned_training_games', 500000)):,})",
            ha="left",
            va="top",
            fontsize=7.6,
            color="#475569",
        )

    for ax in (ax_win, ax_score):
        _style_axes(ax)
        handles = [
            Line2D(
                [0],
                [0],
                color=color,
                linestyle=linestyle,
                linewidth=1.9,
                marker=marker,
                markersize=4.1,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.55,
                label=f"Mean ({n_ckpt} checkpoints)",
            ),
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=0.9,
                alpha=0.6,
                label="95% CI (evaluation-game-level)",
            ),
        ]
        legend = ax.legend(
            handles=handles,
            loc="upper left",
            frameon=True,
            framealpha=0.94,
            facecolor="white",
            edgecolor="#dbe2ea",
            borderpad=0.5,
            labelspacing=0.3,
            handlelength=2.0,
            handletextpad=0.55,
            borderaxespad=0.6,
        )
        legend.get_frame().set_linewidth(0.6)

    ax_score.set_xlim(0.0, 500.0)
    ax_score.set_xticks([float(value) for value in range(0, 501, 50)])
    ax_score.set_xlabel("Training games (×1000)")

    if getattr(data, "early_stopped", False):
        suptitle = (
            f"{data.label}: greedy evaluation, 1 training run — early-stopped at "
            f"{int(data.final_point.training_games):,} games (user-authorized; planned "
            f"{int(getattr(data, 'planned_training_games', 500000)):,})"
        )
    else:
        suptitle = f"{data.label}: greedy evaluation, 1 training run (1,000 games per checkpoint)"
    fig.suptitle(suptitle, fontsize=10.0, color="#111827")
    return fig


def plot_method_curve(data: MethodData, out_dir: str | Path, *, dpi: int = DPI) -> dict[str, Path]:
    """Render ``<method>_curve.pdf`` and ``.png`` for one new method."""
    fig = build_method_curve_figure(data)
    out = Path(out_dir)
    stem = str(data.meta["curve_stem"])
    return _save_figure(fig, out / f"{stem}.pdf", out / f"{stem}.png", dpi=dpi)


# ---------------------------------------------------------------------------
# Five-series merged figures
# ---------------------------------------------------------------------------
def build_merged_series(
    baseline: BaselineData | None,
    methods: Sequence[MethodData],
) -> list[dict[str, Any]]:
    """Assemble the series (fixed order q, td-state, td-after, new A, new B)."""
    by_method = {data.method: data for data in methods}
    series: list[dict[str, Any]] = []
    for key in SERIES_ORDER:
        style = SERIES_STYLE[key]
        if key in BASELINE_METHODS:
            if baseline is None or key not in baseline.curves:
                continue
            rows = baseline.curves[key]
            series.append(
                {
                    "key": key,
                    "label": style["label"],
                    "style": style,
                    "kind": "baseline_2014",
                    "x": np.asarray([p.games_k for p in rows], dtype=np.float64),
                    "win_mean": np.asarray([p.winning_rate for p in rows], dtype=np.float64),
                    "win_low": np.asarray([p.winning_rate_ci_low for p in rows], dtype=np.float64),
                    "win_high": np.asarray([p.winning_rate_ci_high for p in rows], dtype=np.float64),
                    "score_mean": np.asarray([p.mean_total_score for p in rows], dtype=np.float64),
                    "score_low": np.asarray([p.mean_total_score_ci_low for p in rows], dtype=np.float64),
                    "score_high": np.asarray([p.mean_total_score_ci_high for p in rows], dtype=np.float64),
                    "n_runs": 30,
                }
            )
        else:
            data = by_method.get(key)
            if data is None:
                continue
            rows = data.points
            x = np.asarray([p.games_k for p in rows], dtype=np.float64)
            win_mean = _as_float_list(p.winning_rate for p in rows)
            win_low = _as_float_list(p.winning_rate_ci_low for p in rows)
            win_high = _as_float_list(p.winning_rate_ci_high for p in rows)
            score_mean = _as_float_list(p.mean_total_score for p in rows)
            score_low = _as_float_list(p.mean_total_score_ci_low for p in rows)
            score_high = _as_float_list(p.mean_total_score_ci_high for p in rows)
            series.append(
                {
                    "key": key,
                    "label": style["label"],
                    "style": style,
                    "kind": "deep_rl_new",
                    "x": x,
                    "win_mean": win_mean,
                    "win_low": win_low,
                    "win_high": win_high,
                    "score_mean": score_mean,
                    "score_low": score_low,
                    "score_high": score_high,
                    "n_runs": 1,
                }
            )
    return series


def build_merged_figure(series: Sequence[dict[str, Any]], metric: str) -> Any:
    """Build one merged figure (``winning_rate`` or ``mean_total_score``)."""
    if metric not in {"winning_rate", "mean_total_score"}:
        raise KeyError(f"unknown metric: {metric!r}")
    apply_matplotlib_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.965, bottom=0.31)

    mean_key = "win_mean" if metric == "winning_rate" else "score_mean"
    low_key = "win_low" if metric == "winning_rate" else "score_low"
    high_key = "win_high" if metric == "winning_rate" else "score_high"

    # Bands first (baseline behind new methods), then lines/markers.
    ordered = sorted(series, key=lambda item: 0 if item["kind"] == "baseline_2014" else 1)
    for item in ordered:
        style = item["style"]
        x = item["x"]
        low = item[low_key].copy()
        high = item[high_key].copy()
        mean = item[mean_key]
        if metric == "winning_rate":
            low = np.clip(low, 0.0, 1.0)
            high = np.clip(high, 0.0, 1.0)
        else:
            low = np.maximum(low, 0.0)
        for xs, lo, hi in _band_segments(x, low, high):
            ax.fill_between(
                xs,
                lo,
                hi,
                color=style["color"],
                alpha=float(style["band_alpha"]),
                linewidth=0.0,
                zorder=1.5 if item["kind"] == "baseline_2014" else 2.0,
            )

    handles: list[Line2D] = []
    for item in series:
        style = item["style"]
        x = item["x"]
        mean = item[mean_key]
        mask = _finite_mask(x, mean)
        if mask.any():
            ax.plot(
                x[mask],
                mean[mask],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=float(style["linewidth"]),
                marker=style["marker"],
                markersize=float(style["markersize"]),
                markevery=int(style["markevery"]),
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.55,
                zorder=3.0 if item["kind"] == "baseline_2014" else 3.6,
                label=item["label"],
            )
        handles.append(
            Line2D(
                [0],
                [0],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=float(style["linewidth"]),
                marker=style["marker"],
                markersize=float(style["markersize"]),
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.55,
                label=item["label"],
            )
        )

    ax.set_xlim(0.0, 500.0)
    ax.set_xticks([float(value) for value in range(0, 501, 50)])
    ax.set_xlabel("Training games (×1000)")

    if metric == "winning_rate":
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Winning rate")
    else:
        highs = []
        for item in series:
            high = item[high_key]
            mean = item[mean_key]
            highs.extend([float(v) for v in high[np.isfinite(high)]])
            highs.extend([float(v) for v in mean[np.isfinite(mean)]])
        top, ticks = _score_ticks(max(highs) if highs else 0.0)
        ax.set_ylim(0.0, top)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:,.0f}"))
        ax.set_ylabel("Average total score")

    _style_axes(ax)
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=3,
        frameon=False,
        fontsize=8.6,
        handlelength=2.9,
        handletextpad=0.65,
        columnspacing=1.5,
        labelspacing=0.55,
        borderaxespad=0.0,
    )
    return fig


def plot_merged_curves(
    baseline: BaselineData | None,
    methods: Sequence[MethodData],
    out_dir: str | Path,
    *,
    dpi: int = DPI,
) -> dict[str, dict[str, Path]]:
    """Render both merged figures into ``out_dir`` with the required names."""
    series = build_merged_series(baseline, methods)
    out = Path(out_dir)
    outputs: dict[str, dict[str, Path]] = {}
    for metric, stem in (
        ("winning_rate", "winning_rate_vs_training_games"),
        ("mean_total_score", "mean_total_score_vs_training_games"),
    ):
        fig = build_merged_figure(series, metric)
        outputs[metric] = _save_figure(fig, out / f"{stem}.pdf", out / f"{stem}.png", dpi=dpi)
    return outputs


__all__ = [
    "apply_matplotlib_style",
    "build_method_curve_figure",
    "plot_method_curve",
    "build_merged_series",
    "build_merged_figure",
    "plot_merged_curves",
    "DPI",
]
