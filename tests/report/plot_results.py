#!/usr/bin/env python3
"""Plot the two learning-curve figures of the 2048 TD reproduction.

Reads ``outputs/logs/reproduce/training/summary.json`` (preferred) and/or
``outputs/logs/reproduce/training/learning_curves.csv`` (both produced by
``main/reproduce.py``), validates the expected schema and renders:

* ``outputs/figures/reproduce/learning_curves_winning_rate.{pdf,png}``
  -- Winning rate vs Training games (x1000);
* ``outputs/figures/reproduce/learning_curves_total_score.{pdf,png}``
  -- Total score vs Training games (x1000).

Each curve is the mean over the 30 independent runs; the shaded band is the
95% confidence-interval half-width (``t_{0.975,29} * s / sqrt(30)``).  The
figures use a colourblind-safe palette (one fixed colour per method), a light
grid and no chartjunk; the vector PDFs (TrueType-embedded text) are copied to
``outputs/reports/reproduce/figures/`` for inclusion in ``reproduce.tex``, and
the 300 dpi PNGs are convenient previews.

Examples
--------
::

    # Full paper protocol (strict validation of 30 runs x 500,000 games):
    python tests/report/plot_results.py --expect-protocol

    # From a custom summary.json and/or learning_curves.csv:
    python tests/report/plot_results.py --summary path/to/summary.json \
        --curves path/to/learning_curves.csv --out-dir /tmp/figures

    # CSV only (e.g. if summary.json was not written):
    python tests/report/plot_results.py --source csv --curves outputs/logs/reproduce/training/learning_curves.csv
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # headless, deterministic rendering

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, FuncFormatter  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reproduce import config  # noqa: E402
from tests.report import common  # noqa: E402

#: Per-metric plotting configuration.
METRICS: dict[str, dict[str, Any]] = {
    "winning_rate": {
        "field": "win_rate_mean",
        "ci_field": "win_rate_ci_half",
        "ylabel": "Winning rate",
        "filename": "learning_curves_winning_rate",
        "paper_key": "win_rate",
    },
    "total_score": {
        "field": "score_mean",
        "ci_field": "score_ci_half",
        "ylabel": "Total score",
        "filename": "learning_curves_total_score",
        "paper_key": "total_score",
    },
}
METRIC_ORDER: tuple[str, ...] = ("winning_rate", "total_score")

#: Figure geometry: full width of the report text block (~15 cm), 16:9-ish.
FIGSIZE: tuple[float, float] = (7.2, 3.9)


# ---------------------------------------------------------------------------
# Axis helpers (pure functions, unit-testable without rendering)
# ---------------------------------------------------------------------------
def x_axis(data: common.CurveData) -> tuple[float, list[float]]:
    """X-axis limits and ticks for training games in thousands (paper: 0..500)."""
    max_games_k = max(
        point.games_k for rows in data.points.values() for point in rows
    )
    x_max = max(500.0, float(math.ceil(max_games_k / 125.0) * 125.0))
    ticks = [float(value) for value in range(0, int(x_max) + 1, 125)]
    return x_max, ticks


def y_axis(
    data: common.CurveData, metric: str, *, paper_ref: bool = True
) -> tuple[tuple[float, float], list[float], Any]:
    """Y-axis limits/ticks/formatter for one metric."""
    if metric == "winning_rate":
        return (0.0, 1.0), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], FormatStrFormatter("%.1f")
    if metric != "total_score":
        raise KeyError(f"unknown metric: {metric!r}")

    highest = max(
        point.score_mean + point.score_ci_half
        for rows in data.points.values()
        for point in rows
    )
    if paper_ref:
        for algorithm in common.ALGORITHMS:
            reference = common.paper_stat(algorithm, "total_score")
            highest = max(highest, reference["mean"] + reference["ci_half"])
    top = max(60000.0, math.ceil(highest / 10000.0) * 10000.0)
    ticks = [float(value) for value in range(0, int(top) + 1, 10000)]
    formatter = FuncFormatter(lambda value, _position: f"{value:,.0f}")
    return (0.0, top), ticks, formatter


# ---------------------------------------------------------------------------
# Figure construction
# ---------------------------------------------------------------------------
def build_figure(
    data: common.CurveData,
    metric: str,
    *,
    paper_ref: bool = True,
    figsize: tuple[float, float] = FIGSIZE,
):
    """Build (but do not save) the matplotlib figure for one metric."""
    if metric not in METRICS:
        raise KeyError(f"unknown metric: {metric!r}")
    cfg = METRICS[metric]
    common.apply_matplotlib_style()

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    x_max, xticks = x_axis(data)
    ylim, yticks, yformatter = y_axis(data, metric, paper_ref=paper_ref)

    # Subtle dotted lines: paper's final mean for each method (behind the data).
    if paper_ref:
        for algorithm in data.algorithms:
            reference = common.paper_stat(algorithm, cfg["paper_key"])
            if ylim[0] <= reference["mean"] <= ylim[1]:
                ax.axhline(
                    reference["mean"],
                    color=common.COLORS[algorithm],
                    linestyle=common.PAPER_REF_DASH,
                    linewidth=1.0,
                    alpha=0.55,
                    zorder=1,
                )

    for algorithm in data.algorithms:
        rows = data.points[algorithm]
        x_values = [point.games_k for point in rows]
        y_values = [float(getattr(point, cfg["field"])) for point in rows]
        half_widths = [float(getattr(point, cfg["ci_field"])) for point in rows]
        lower = [max(ylim[0], value - half) for value, half in zip(y_values, half_widths)]
        upper = [min(ylim[1], value + half) for value, half in zip(y_values, half_widths)]
        color = common.COLORS[algorithm]
        ax.fill_between(
            x_values,
            lower,
            upper,
            color=color,
            alpha=common.BAND_ALPHA,
            linewidth=0.0,
            zorder=2,
        )
        ax.plot(
            x_values,
            y_values,
            color=color,
            marker=common.MARKERS[algorithm],
            markersize=4.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            linewidth=1.9,
            zorder=3,
            label=common.ALGORITHM_LABELS[algorithm],
        )

    ax.set_xlim(0.0, x_max)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{int(value)}" for value in xticks])
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(yformatter)
    ax.set_xlabel("Training games (×1000)")
    ax.set_ylabel(cfg["ylabel"])
    ax.grid(True, which="major", axis="both", color=common.GRID_COLOR, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(common.SPINE_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        which="major",
        length=3.2,
        width=0.7,
        color=common.SPINE_COLOR,
        labelcolor=common.TICK_COLOR,
        pad=3.0,
    )

    handles: list[Line2D] = [
        Line2D(
            [0],
            [0],
            color=common.COLORS[algorithm],
            marker=common.MARKERS[algorithm],
            markersize=4.2,
            markerfacecolor=common.COLORS[algorithm],
            markeredgecolor="white",
            markeredgewidth=0.55,
            linewidth=1.9,
            label=common.ALGORITHM_LABELS[algorithm],
        )
        for algorithm in data.algorithms
    ]
    if paper_ref:
        handles.append(
            Line2D(
                [0],
                [0],
                color=common.PAPER_REF_COLOR,
                linestyle=common.PAPER_REF_DASH,
                linewidth=1.05,
                alpha=0.8,
                label="Paper mean (final)",
            )
        )
    legend = ax.legend(
        handles=handles,
        title=f"α = {data.alpha:g} · {data.n_runs_label()} · shaded: 95% CI",
        loc="lower right",
        ncol=2,
        frameon=True,
        framealpha=0.94,
        facecolor="white",
        edgecolor="#dbe2ea",
        borderpad=0.55,
        labelspacing=0.34,
        handlelength=1.85,
        handletextpad=0.55,
        columnspacing=1.15,
        borderaxespad=0.6,
    )
    legend.get_frame().set_linewidth(0.6)
    legend.get_title().set_color(common.MUTED_INK)
    legend.get_title().set_fontweight("normal")
    return fig


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def generate_figures(
    data: common.CurveData,
    *,
    out_dir: str | Path,
    copy_to: str | Path | None = None,
    paper_ref: bool = True,
    dpi: int = 300,
    quiet: bool = False,
) -> tuple[dict[str, list[Path]], list[Path]]:
    """Render both figures into ``out_dir`` and copy their PDFs to ``copy_to``.

    Returns ``(figures, copied)`` where ``figures`` maps the metric name to
    ``[pdf_path, png_path]`` and ``copied`` lists the copied PDF paths.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    copy_path = Path(copy_to) if copy_to is not None else None
    if copy_path is not None:
        copy_path.mkdir(parents=True, exist_ok=True)

    figures: dict[str, list[Path]] = {}
    copied: list[Path] = []
    for metric in METRIC_ORDER:
        filename = METRICS[metric]["filename"]
        fig = build_figure(data, metric, paper_ref=paper_ref)
        pdf_path = out_path / f"{filename}.pdf"
        png_path = out_path / f"{filename}.png"
        try:
            fig.savefig(pdf_path, format="pdf")
            fig.savefig(png_path, format="png", dpi=int(dpi))
        finally:
            plt.close(fig)
        figures[metric] = [pdf_path, png_path]
        if copy_path is not None:
            target = copy_path / pdf_path.name
            if target.resolve() != pdf_path.resolve():
                shutil.copy2(pdf_path, target)
            copied.append(target)
        if not quiet:
            print(f"wrote  {_display_path(pdf_path)}")
            print(f"wrote  {_display_path(png_path)}")
    if copy_path is not None and not quiet:
        for target in copied:
            print(f"copied {_display_path(target)}")
    return figures, copied


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot winning rate and total score vs training games (x1000) from the "
            "2048 reproduction campaign summary."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--summary", type=Path, default=common.DEFAULT_SUMMARY, metavar="PATH", help="summary.json written by main/reproduce.py")
    parser.add_argument("--curves", type=Path, default=common.DEFAULT_CURVES_CSV, metavar="PATH", help="learning_curves.csv written by main/reproduce.py")
    parser.add_argument("--source", choices=("auto", "summary", "csv"), default="auto", help="where to read the curves from (auto: summary.json if present, else CSV)")
    parser.add_argument("--out-dir", type=Path, default=common.DEFAULT_FIGURE_DIR, metavar="DIR", help="directory for the PDF + PNG figures")
    parser.add_argument("--copy-to", type=Path, default=common.DEFAULT_REPORT_FIGURE_DIR, metavar="DIR", help="directory receiving copies of the vector PDFs (for LaTeX)")
    parser.add_argument("--copy", action=argparse.BooleanOptionalAction, default=True, help="copy the vector PDFs into --copy-to (use --no-copy to disable)")
    parser.add_argument("--paper-ref", action=argparse.BooleanOptionalAction, default=True, help="draw the subtle dotted paper-reference lines (use --no-paper-ref to disable)")
    parser.add_argument("--cross-check", action=argparse.BooleanOptionalAction, default=True, help="verify learning_curves.csv against summary.json (use --no-cross-check to disable)")
    parser.add_argument("--dpi", type=int, default=300, help="resolution of the PNG previews")
    parser.add_argument("--expect-runs", type=int, default=0, metavar="N", help="require exactly N runs in every curve point (0 = no check)")
    parser.add_argument("--expect-games", type=int, default=0, metavar="G", help="require the last curve point at G training games (0 = no check)")
    parser.add_argument(
        "--expect-protocol",
        action="store_true",
        help=(
            "strictly require the full paper protocol "
            f"(alpha={config.ALPHA}, {config.NUM_RUNS} runs, {config.TRAIN_GAMES} games, "
            f"curve evals every {config.CURVE_EVAL_INTERVAL} on {config.CURVE_EVAL_GAMES} games, "
            f"final eval on {config.EVAL_GAMES} games)"
        ),
    )
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser


def _print_summary(data: common.CurveData, args: argparse.Namespace) -> None:
    counts = ", ".join(
        f"{algorithm} ({len(data.points[algorithm])} pts)" for algorithm in data.algorithms
    )
    grid = data.grid()
    eval_games = data.eval_games_values()
    eval_text = "/".join(f"{value:,}" for value in eval_games)
    print(f"source     : {data.source_detail}")
    print(f"algorithms : {counts}")
    print(
        f"grid       : {data.n_runs_label()}; {grid[0]:,}..{grid[-1]:,} games "
        f"({len(grid)} points; eval games: {eval_text})"
    )
    print(f"alpha      : {data.alpha:g}")
    print(f"paper ref  : {'on (dotted final means)' if args.paper_ref else 'off'}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    try:
        data = common.load_curves(
            summary_path=args.summary,
            curves_path=args.curves,
            source=args.source,
            cross_check=bool(args.cross_check),
            expect_runs=int(args.expect_runs),
            expect_games=int(args.expect_games),
            expect_protocol=bool(args.expect_protocol),
        )
        if not args.quiet:
            _print_summary(data, args)
        generate_figures(
            data,
            out_dir=args.out_dir,
            copy_to=args.copy_to if args.copy else None,
            paper_ref=bool(args.paper_ref),
            dpi=int(args.dpi),
            quiet=bool(args.quiet),
        )
    except (common.DataValidationError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
