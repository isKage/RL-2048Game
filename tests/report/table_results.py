#!/usr/bin/env python3
"""Render the Table II reproduction and cross-check the report's numbers.

Reads ``outputs/logs/reproduce/training/summary.json`` (written by ``main/reproduce.py``)
and produces:

* the paper-style Table II reproduction
  (``Algorithm | Winning rate | Total score | CPU time [s]``, mean ± 95% CI
  half-width, no "Best" column), in plain text, Markdown or LaTeX;
* a compact comparison with the paper reference values (Table I,
  alpha = 0.0025; the Q-learning reference is the alpha = 0.0025 row because
  this reproduction fixes alpha = 0.0025 for all three methods, whereas the
  paper's Table II Q-learning row uses its best alpha = 0.005);
* a consistency check of ``reproduce.tex`` (``--check-tex``): every number
  formatted from ``summary.json`` (our results, paper reference values, paper
  CPU times, protocol constants) must appear in the LaTeX source, so the report
  can never silently drift away from the data.

Examples
--------
::

    python tests/report/table_results.py                       # aligned text
    python tests/report/table_results.py --format markdown
    python tests/report/table_results.py --format latex --latex-float
    python tests/report/table_results.py --check-tex outputs/reports/reproduce/reproduce.tex
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reproduce import config  # noqa: E402
from src.reproduce.training.campaign import format_pm  # noqa: E402
from tests.report import common  # noqa: E402
from tests.report.common import (  # noqa: E402
    ALGORITHM_LABELS,
    ALGORITHMS,
    PAPER_REFERENCE,
    TABLE_HEADER,
)

#: Paper Table II CPU times [s] as (mean, 95% CI half-width).  The Q-learning
#: row in Table II uses the paper's best learning rate alpha = 0.005, while
#: TD-state / TD-afterstate use alpha = 0.0025.
PAPER_TABLE_II_CPU: dict[str, tuple[float, float]] = {
    "q-learning": (3136.8, 61.7),
    "td-state": (24334.7, 405.7),
    "td-afterstate": (7967.5, 165.3),
}

#: Paper Table II Q-learning row (best learning rate alpha = 0.005).
PAPER_TABLE_II_Q_BEST: dict[str, float] = {
    "win_rate": 0.4980,
    "win_rate_ci": 0.0078,
    "total_score": 20504.6,
    "score_ci": 163.5,
}


# ---------------------------------------------------------------------------
# Summary schema: loading and validation
# ---------------------------------------------------------------------------
@dataclass
class SummaryData:
    """Validated contents of ``summary.json``."""

    path: Path
    protocol: dict[str, Any]
    algorithms: dict[str, dict[str, Any]]
    table_header: list[str]
    table_rows: list[list[str]]
    completed_runs: dict[str, int]
    learning_curves: list[dict[str, Any]]
    generated_at: str | None = None

    def alpha(self) -> float:
        return float(self.protocol.get("alpha", config.ALPHA))

    def n_runs(self) -> int:
        return int(self.protocol.get("runs", min(s["n_runs"] for s in self.algorithms.values())))


def _as_float(value: Any, field_name: str, context: str) -> float:
    if isinstance(value, bool) or value is None:
        raise common.DataValidationError(
            f"{context}: {field_name} must be a number, got {value!r}"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise common.DataValidationError(
            f"{context}: {field_name} must be a number, got {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise common.DataValidationError(
            f"{context}: {field_name} must be finite, got {value!r}"
        )
    return number


def _as_int(value: Any, field_name: str, context: str) -> int:
    if isinstance(value, bool) or value is None:
        raise common.DataValidationError(
            f"{context}: {field_name} must be an integer, got {value!r}"
        )
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise common.DataValidationError(
                f"{context}: {field_name} must be an integer, got {value!r}"
            )
        return int(value)
    try:
        return int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise common.DataValidationError(
            f"{context}: {field_name} must be an integer, got {value!r}"
        ) from exc


def _validate_stat(
    algorithm: str, metric: str, raw: Any, *, n_runs: int, context: str
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise common.DataValidationError(
            f"{context}: algorithms.{algorithm}.{metric} must be an object"
        )
    missing = [name for name in ("mean", "ci_half", "n") if name not in raw]
    if missing:
        raise common.DataValidationError(
            f"{context}: algorithms.{algorithm}.{metric} is missing {', '.join(missing)}"
        )
    mean = _as_float(raw["mean"], f"{metric}.mean", context)
    ci_half = _as_float(raw["ci_half"], f"{metric}.ci_half", context)
    n = _as_int(raw["n"], f"{metric}.n", context)
    if n != n_runs:
        raise common.DataValidationError(
            f"{context}: algorithms.{algorithm}.{metric}.n={n} does not match n_runs={n_runs}"
        )
    if ci_half < 0.0:
        raise common.DataValidationError(
            f"{context}: algorithms.{algorithm}.{metric}.ci_half must be >= 0, got {ci_half}"
        )
    if metric == "win_rate" and not 0.0 <= mean <= 1.0:
        raise common.DataValidationError(
            f"{context}: algorithms.{algorithm}.win_rate.mean must be in [0, 1], got {mean}"
        )
    if metric in ("total_score", "cpu_time_seconds") and mean < 0.0:
        raise common.DataValidationError(
            f"{context}: algorithms.{algorithm}.{metric}.mean must be >= 0, got {mean}"
        )
    validated: dict[str, Any] = {"mean": mean, "ci_half": ci_half, "n": n}
    for optional in ("std", "min", "max"):
        if optional in raw and raw[optional] is not None:
            validated[optional] = _as_float(raw[optional], f"{metric}.{optional}", context)
    return validated


def expected_table_rows(data: SummaryData | Mapping[str, Any]) -> list[list[str]]:
    """Recompute the paper-style table rows from the per-algorithm statistics."""
    algorithms = data.algorithms if isinstance(data, SummaryData) else data
    rows: list[list[str]] = []
    for algorithm in ALGORITHMS:
        stats = algorithms[algorithm]
        rows.append(
            [
                ALGORITHM_LABELS.get(algorithm, algorithm),
                format_pm(stats["win_rate"], 4),
                format_pm(stats["total_score"], 1),
                format_pm(stats["cpu_time_seconds"], 1),
            ]
        )
    return rows


def load_summary(
    path: str | Path = common.DEFAULT_SUMMARY, *, expect_protocol: bool = False
) -> SummaryData:
    """Load and validate ``summary.json`` (schema, table and curve consistency)."""
    source = Path(path)
    data = common.read_json_object(source, context=str(source))
    required = ("algorithms", "table", "completed_runs", "learning_curves")
    missing = [key for key in required if key not in data]
    if missing:
        raise common.DataValidationError(
            f"{source}: missing top-level key(s): {', '.join(missing)}"
        )
    protocol = data.get("protocol") if isinstance(data.get("protocol"), Mapping) else {}

    # -- per-algorithm statistics -----------------------------------------
    raw_algorithms = data["algorithms"]
    if not isinstance(raw_algorithms, Mapping):
        raise common.DataValidationError(f"{source}: 'algorithms' must be an object")
    unknown = sorted(set(raw_algorithms) - set(ALGORITHMS))
    if unknown:
        raise common.DataValidationError(
            f"{source}: unexpected algorithm(s) in 'algorithms': {unknown}"
        )
    algorithms: dict[str, dict[str, Any]] = {}
    for algorithm in ALGORITHMS:
        context = f"{source}:algorithms.{algorithm}"
        if algorithm not in raw_algorithms:
            raise common.DataValidationError(
                f"{source}: missing algorithm {algorithm!r} in 'algorithms'"
            )
        entry = raw_algorithms[algorithm]
        if not isinstance(entry, Mapping):
            raise common.DataValidationError(f"{context}: expected an object")
        n_runs = _as_int(entry.get("n_runs"), "n_runs", context)
        if n_runs < 1:
            raise common.DataValidationError(f"{context}: n_runs must be >= 1, got {n_runs}")
        label = str(entry.get("label") or ALGORITHM_LABELS.get(algorithm, algorithm))
        if label != ALGORITHM_LABELS.get(algorithm, algorithm):
            raise common.DataValidationError(
                f"{context}: label {label!r} does not match config label "
                f"{ALGORITHM_LABELS.get(algorithm, algorithm)!r}"
            )
        stats: dict[str, Any] = {"label": label, "n_runs": n_runs}
        for metric in ("win_rate", "total_score", "cpu_time_seconds"):
            stats[metric] = _validate_stat(
                algorithm, metric, entry.get(metric), n_runs=n_runs, context=context
            )
        algorithms[algorithm] = stats

    # -- completed_runs ----------------------------------------------------
    raw_completed = data["completed_runs"]
    if not isinstance(raw_completed, Mapping):
        raise common.DataValidationError(f"{source}: 'completed_runs' must be an object")
    completed: dict[str, int] = {}
    for algorithm in ALGORITHMS:
        if algorithm not in raw_completed:
            raise common.DataValidationError(
                f"{source}: 'completed_runs' is missing {algorithm!r}"
            )
        value = _as_int(raw_completed[algorithm], f"completed_runs.{algorithm}", str(source))
        if value != algorithms[algorithm]["n_runs"]:
            raise common.DataValidationError(
                f"{source}: completed_runs[{algorithm!r}]={value} does not match "
                f"algorithms.{algorithm}.n_runs={algorithms[algorithm]['n_runs']} "
                f"(stale summary.json?)"
            )
        completed[algorithm] = value

    # -- table consistency -------------------------------------------------
    table = data["table"]
    if not isinstance(table, Mapping) or "header" not in table or "rows" not in table:
        raise common.DataValidationError(
            f"{source}: 'table' must be an object with 'header' and 'rows'"
        )
    header = table["header"]
    if (
        not isinstance(header, Sequence)
        or isinstance(header, (str, bytes))
        or [str(item) for item in header] != list(TABLE_HEADER)
    ):
        raise common.DataValidationError(
            f"{source}: unexpected table header {header!r}; expected {list(TABLE_HEADER)}"
        )
    rows = table["rows"]
    if (
        not isinstance(rows, Sequence)
        or isinstance(rows, (str, bytes))
        or len(rows) != len(ALGORITHMS)
    ):
        raise common.DataValidationError(
            f"{source}: 'table.rows' must contain {len(ALGORITHMS)} rows "
            f"(one per algorithm), got {rows!r}"
        )
    want_rows = expected_table_rows(algorithms)
    for index, (got, want) in enumerate(zip(rows, want_rows)):
        got_list = [str(item) for item in got] if isinstance(got, Sequence) and not isinstance(got, (str, bytes)) else None
        if got_list != want:
            raise common.DataValidationError(
                f"{source}: table row {index} {got!r} does not match the per-algorithm "
                f"statistics {want!r} (stale summary.json?)"
            )

    # -- learning curves (schema + consistency with the table) -------------
    raw_curves = data["learning_curves"]
    points = common.parse_curve_rows(raw_curves, context=f"{source}:learning_curves")
    alpha_value = _as_float(protocol.get("alpha", config.ALPHA), "protocol.alpha", str(source))
    common.validate_curve_points(
        points,
        context=f"{source}:learning_curves",
        expect_protocol=bool(expect_protocol),
        alpha=alpha_value,
    )
    for algorithm in ALGORITHMS:
        final = points[algorithm][-1]
        stats = algorithms[algorithm]
        pairs = (
            ("win_rate_mean", stats["win_rate"]["mean"]),
            ("win_rate_ci_half", stats["win_rate"]["ci_half"]),
            ("score_mean", stats["total_score"]["mean"]),
            ("score_ci_half", stats["total_score"]["ci_half"]),
        )
        for name, expected_value in pairs:
            actual = float(getattr(final, name))
            if not math.isclose(actual, expected_value, rel_tol=1e-9, abs_tol=1e-9):
                raise common.DataValidationError(
                    f"{source}: final learning-curve point for {algorithm} has {name}={actual!r} "
                    f"but the table statistics give {expected_value!r} (inconsistent summary.json?)"
                )

    # -- protocol checks (optional, full paper protocol) -------------------
    if expect_protocol:
        expected = {
            "alpha": float(config.ALPHA),
            "games": int(config.TRAIN_GAMES),
            "eval_games": int(config.EVAL_GAMES),
            "runs": int(config.NUM_RUNS),
        }
        for key, wanted in expected.items():
            if key in protocol:
                got = _as_float(protocol[key], f"protocol.{key}", str(source))
                if not math.isclose(got, float(wanted), rel_tol=1e-12, abs_tol=1e-12):
                    raise common.DataValidationError(
                        f"{source}: protocol.{key}={got!r}, expected {wanted!r}"
                    )
            elif key != "alpha":
                raise common.DataValidationError(
                    f"{source}: protocol.{key} is missing (full protocol check)"
                )
        for algorithm in ALGORITHMS:
            if algorithms[algorithm]["n_runs"] != int(config.NUM_RUNS):
                raise common.DataValidationError(
                    f"{source}: {algorithm}: n_runs={algorithms[algorithm]['n_runs']}, "
                    f"expected {config.NUM_RUNS}"
                )

    generated_at = data.get("generated_at")
    return SummaryData(
        path=source,
        protocol=dict(protocol),
        algorithms=algorithms,
        table_header=[str(item) for item in header],
        table_rows=want_rows,
        completed_runs=completed,
        learning_curves=[dict(row) for row in raw_curves],
        generated_at=str(generated_at) if generated_at is not None else None,
    )


# ---------------------------------------------------------------------------
# Paper reference formatting
# ---------------------------------------------------------------------------
def paper_cpu_stat(algorithm: str) -> dict[str, float]:
    mean, half = PAPER_TABLE_II_CPU[algorithm]
    return {"mean": float(mean), "ci_half": float(half)}


def paper_q_best_stats() -> dict[str, dict[str, float]]:
    return {
        "win_rate": {
            "mean": float(PAPER_TABLE_II_Q_BEST["win_rate"]),
            "ci_half": float(PAPER_TABLE_II_Q_BEST["win_rate_ci"]),
        },
        "total_score": {
            "mean": float(PAPER_TABLE_II_Q_BEST["total_score"]),
            "ci_half": float(PAPER_TABLE_II_Q_BEST["score_ci"]),
        },
    }


def _signed(value: float, decimals: int) -> str:
    return f"{float(value):+.{decimals}f}"


def comparison_rows(data: SummaryData) -> list[dict[str, str]]:
    """Paper comparison rows: our value, paper value and difference per metric."""
    rows: list[dict[str, str]] = []
    for algorithm in ALGORITHMS:
        stats = data.algorithms[algorithm]
        paper_win = common.paper_stat(algorithm, "win_rate")
        paper_score = common.paper_stat(algorithm, "total_score")
        paper_cpu = paper_cpu_stat(algorithm)
        rows.append(
            {
                "algorithm": algorithm,
                "label": ALGORITHM_LABELS.get(algorithm, algorithm),
                "win_ours": format_pm(stats["win_rate"], 4),
                "win_paper": format_pm(paper_win, 4),
                "win_delta": _signed(stats["win_rate"]["mean"] - paper_win["mean"], 4),
                "win_combined": f"{math.hypot(stats['win_rate']['ci_half'], paper_win['ci_half']):.4f}",
                "score_ours": format_pm(stats["total_score"], 1),
                "score_paper": format_pm(paper_score, 1),
                "score_delta": _signed(stats["total_score"]["mean"] - paper_score["mean"], 1),
                "score_combined": f"{math.hypot(stats['total_score']['ci_half'], paper_score['ci_half']):.1f}",
                "cpu_ours": format_pm(stats["cpu_time_seconds"], 1),
                "cpu_paper": format_pm(paper_cpu, 1),
                "cpu_ratio": f"{stats['cpu_time_seconds']['mean'] / paper_cpu['mean']:.2f}",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# LaTeX formatting (thin-space thousands separators, math-mode ±)
# ---------------------------------------------------------------------------
def latex_number(value: float, decimals: int) -> str:
    """Format a number for LaTeX with thin-space thousands separators."""
    text = f"{float(value):.{int(decimals)}f}"
    sign = ""
    if text.startswith("-"):
        sign, text = "-", text[1:]
    integer, _, fraction = text.partition(".")
    groups: list[str] = []
    while len(integer) > 3:
        groups.insert(0, integer[-3:])
        integer = integer[:-3]
    groups.insert(0, integer)
    grouped = r"\,".join(groups)
    return f"{sign}{grouped}" + (f".{fraction}" if fraction else "")


def format_pm_latex(stats: Mapping[str, Any], decimals: int) -> str:
    """Format ``mean ± half-width`` for LaTeX (e.g. ``$20\\,453.4 \\pm 122.4$``)."""
    mean = stats.get("mean")
    if mean is None:
        return "n/a"
    half = float(stats.get("ci_half") or 0.0)
    return f"${latex_number(float(mean), decimals)} \\pm {latex_number(half, decimals)}$"


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def _align_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [
        max(len(str(header[index])), *(len(str(row[index])) for row in rows))
        for index in range(len(header))
    ]
    lines = ["  ".join(str(header[index]).ljust(widths[index]) for index in range(len(header)))]
    lines.append("  ".join("-" * widths[index] for index in range(len(header))))
    for row in rows:
        lines.append("  ".join(str(row[index]).ljust(widths[index]) for index in range(len(header))))
    return lines


def _title_line(data: SummaryData) -> str:
    games = data.protocol.get("games", config.TRAIN_GAMES)
    runs = data.n_runs()
    return (
        f"Table II reproduction - alpha = {data.alpha():g}, {int(games):,} training games, "
        f"{runs} independent runs (mean +/- 95% CI half-width)"
    )


def render_text(data: SummaryData, *, include_comparison: bool = True) -> str:
    """Plain-text rendering of Table II and the paper comparison."""
    lines: list[str] = [_title_line(data), ""]
    lines.extend(_align_table(TABLE_HEADER, expected_table_rows(data)))
    lines.append("")
    lines.append(
        "Note: alpha = 0.0025 is fixed for all three methods; the Q-Learning reference is "
        "the alpha = 0.0025 row of the paper's Table I, while the TD rows match Table II."
    )
    if include_comparison:
        rows = comparison_rows(data)
        lines.append("")
        lines.append("Comparison with the paper (Table I, alpha = 0.0025; +/- = 95% CI half-width):")
        lines.append("")
        header = ["Algorithm", "Win (ours)", "Win (paper)", "delta win", "Score (ours)", "Score (paper)", "delta score"]
        body = [
            [row["label"], row["win_ours"], row["win_paper"], row["win_delta"], row["score_ours"], row["score_paper"], row["score_delta"]]
            for row in rows
        ]
        lines.extend(_align_table(header, body))
        lines.append("")
        lines.append("Deviation vs the combined 95% CI half-width sqrt(CI_ours^2 + CI_paper^2):")
        lines.append("")
        comb_header = ["Algorithm", "|d win|", "comb win", "|d score|", "comb score", "within"]
        comb_body = []
        for row, algorithm in zip(rows, ALGORITHMS):
            stats = data.algorithms[algorithm]
            d_win = abs(stats["win_rate"]["mean"] - common.paper_stat(algorithm, "win_rate")["mean"])
            d_score = abs(stats["total_score"]["mean"] - common.paper_stat(algorithm, "total_score")["mean"])
            within = d_win <= float(row["win_combined"]) and d_score <= float(row["score_combined"])
            comb_body.append(
                [
                    row["label"],
                    f"{d_win:.4f}",
                    row["win_combined"],
                    f"{d_score:.1f}",
                    row["score_combined"],
                    "yes" if within else "no",
                ]
            )
        lines.extend(_align_table(comb_header, comb_body))
        lines.append("")
        lines.append("CPU time [s]: ours vs paper Table II (NOT directly comparable: 2014 Java vs current Numba):")
        lines.append("")
        cpu_header = ["Algorithm", "CPU ours [s]", "CPU paper [s]", "ours/paper"]
        cpu_body = [[row["label"], row["cpu_ours"], row["cpu_paper"], row["cpu_ratio"]] for row in rows]
        lines.extend(_align_table(cpu_header, cpu_body))
        lines.append("")
        lines.append(
            "Paper Table II Q-Learning row uses its best learning rate alpha = 0.005: "
            f"{format_pm(paper_q_best_stats()['win_rate'], 4)} winning rate, "
            f"{format_pm(paper_q_best_stats()['total_score'], 1)} total score, "
            f"{format_pm(paper_cpu_stat('q-learning'), 1)} s CPU time."
        )
    return "\n".join(lines)


def render_markdown(data: SummaryData, *, include_comparison: bool = True) -> str:
    """Markdown rendering of Table II and the paper comparison."""
    lines: list[str] = [f"**{_title_line(data)}**", ""]
    rows = expected_table_rows(data)
    lines.append("| " + " | ".join(TABLE_HEADER) + " |")
    lines.append("| " + " | ".join(["---"] * len(TABLE_HEADER)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    if include_comparison:
        comp = comparison_rows(data)
        lines.extend(["", "**Comparison with the paper (Table I, alpha = 0.0025)**", ""])
        lines.append("| Algorithm | Win (ours) | Win (paper) | delta win | Score (ours) | Score (paper) | delta score |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in comp:
            lines.append(
                f"| {row['label']} | {row['win_ours']} | {row['win_paper']} | {row['win_delta']} | "
                f"{row['score_ours']} | {row['score_paper']} | {row['score_delta']} |"
            )
        lines.extend(["", "**Deviation vs the combined 95% CI half-width (a rough two-sample check)**", ""])
        lines.append("| Algorithm | abs delta win | combined win | abs delta score | combined score | within |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for row, algorithm in zip(comp, ALGORITHMS):
            stats = data.algorithms[algorithm]
            d_win = abs(stats["win_rate"]["mean"] - common.paper_stat(algorithm, "win_rate")["mean"])
            d_score = abs(stats["total_score"]["mean"] - common.paper_stat(algorithm, "total_score")["mean"])
            within = d_win <= float(row["win_combined"]) and d_score <= float(row["score_combined"])
            lines.append(
                f"| {row['label']} | {d_win:.4f} | {row['win_combined']} | {d_score:.1f} | {row['score_combined']} | {'yes' if within else 'no'} |"
            )
        lines.extend(["", "**CPU time [s] (ours vs paper Table II; not directly comparable)**", ""])
        lines.append("| Algorithm | CPU ours [s] | CPU paper [s] | ours/paper |")
        lines.append("| --- | --- | --- | --- |")
        for row in comp:
            lines.append(f"| {row['label']} | {row['cpu_ours']} | {row['cpu_paper']} | {row['cpu_ratio']} |")
        lines.extend(
            [
                "",
                "Note: alpha = 0.0025 is fixed for all three methods; the Q-Learning reference is the "
                "alpha = 0.0025 row of Table I. The paper's Table II Q-Learning row uses its best "
                f"alpha = 0.005 ({format_pm(paper_q_best_stats()['win_rate'], 4)}, "
                f"{format_pm(paper_q_best_stats()['total_score'], 1)}).",
            ]
        )
    return "\n".join(lines)


def _latex_main_body(data: SummaryData) -> list[str]:
    lines = [
        r"\toprule",
        "Algorithm & Winning rate & Total score & CPU time [s] \\\\",
        r"\midrule",
    ]
    for algorithm in ALGORITHMS:
        stats = data.algorithms[algorithm]
        lines.append(
            f"{ALGORITHM_LABELS.get(algorithm, algorithm)} & "
            f"{format_pm_latex(stats['win_rate'], 4)} & "
            f"{format_pm_latex(stats['total_score'], 1)} & "
            f"{format_pm_latex(stats['cpu_time_seconds'], 1)} \\\\"
        )
    lines.append(r"\bottomrule")
    return lines


def _latex_comparison_body(data: SummaryData) -> list[str]:
    lines = [
        r"\toprule",
        "Algorithm & \multicolumn{2}{c}{Winning rate} & \multicolumn{2}{c}{Total score} \\\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        " & Ours & Paper & Ours & Paper \\\\",
        r"\midrule",
    ]
    for algorithm in ALGORITHMS:
        stats = data.algorithms[algorithm]
        paper_win = common.paper_stat(algorithm, "win_rate")
        paper_score = common.paper_stat(algorithm, "total_score")
        lines.append(
            f"{ALGORITHM_LABELS.get(algorithm, algorithm)} & "
            f"{format_pm_latex(stats['win_rate'], 4)} & {format_pm_latex(paper_win, 4)} & "
            f"{format_pm_latex(stats['total_score'], 1)} & {format_pm_latex(paper_score, 1)} \\\\"
        )
    lines.append(r"\bottomrule")
    return lines


def _default_caption(data: SummaryData) -> str:
    games = latex_number(float(data.protocol.get("games", config.TRAIN_GAMES)), 0)
    return (
        f"{games} 次训练后的结果（$\\alpha = {data.alpha():g}$，{data.n_runs()} 次独立运行；"
        "均值 $\\pm$ 95\\% 置信区间半宽）"
    )


def render_latex(
    data: SummaryData,
    *,
    include_comparison: bool = False,
    latex_float: bool = False,
    caption: str | None = None,
    label: str | None = None,
    comparison_caption: str | None = None,
    comparison_label: str | None = None,
) -> str:
    """LaTeX rendering: tabular bodies by default, complete table floats on request."""
    main_body = _latex_main_body(data)
    comp_body = _latex_comparison_body(data) if include_comparison else []
    if not latex_float:
        blocks = ["\n".join(main_body)]
        if comp_body:
            blocks.append("\n".join(comp_body))
        return "\n\n".join(blocks)

    main_caption = caption or _default_caption(data)
    main_label = label or "tab:table-ii"
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{main_caption}}}",
        f"  \\label{{{main_label}}}",
        r"  \begin{tabular}{@{}lccc@{}}",
        *[f"    {line}" for line in main_body],
        r"  \end{tabular}",
        r"\end{table}",
    ]
    if comp_body:
        comp_caption = comparison_caption or (
            "本文结果与论文参考值对比（论文为 Table I 中 $\\alpha = 0.0025$ 行；"
            "Q-Learning 取同学习率参考值）"
        )
        comp_label = comparison_label or "tab:paper-comparison"
        lines.extend(
            [
                "",
                r"\begin{table}[htbp]",
                r"  \centering",
                f"  \\caption{{{comp_caption}}}",
                f"  \label{{{comp_label}}}",
                r"  \begin{tabular}{@{}lcccc@{}}",
                *[f"    {line}" for line in comp_body],
                r"  \end{tabular}",
                r"\end{table}",
            ]
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# reproduce.tex consistency check
# ---------------------------------------------------------------------------
_TEX_DROP_TOKENS: tuple[str, ...] = (r"\,", r"\;", r"\:", r"\!", r"\ ", "~", "$", "{,}", "\\ ")
#: Match \\pm even when it is immediately followed by a digit (e.g. \\pm61.7).
_TEX_PM_PATTERN = re.compile(r"\\pm(?![A-Za-z])")


def normalize_tex(text: str) -> str:
    """Normalise LaTeX for number matching (drops spacing, $, {,} and \\pm)."""
    result = str(text)
    for token in _TEX_DROP_TOKENS:
        result = result.replace(token, "")
    result = _TEX_PM_PATTERN.sub("±", result)
    # src.reproduce.training.campaign.format_pm writes "+/-" (ASCII), while LaTeX uses \pm.
    result = result.replace("+/-", "±")
    result = re.sub(r"\s+", "", result)
    return result


def check_tex(data: SummaryData, tex_path: str | Path = common.DEFAULT_REPORT_TEX) -> list[tuple[str, bool]]:
    """Check every data-derived number/string appears in ``reproduce.tex``."""
    path = Path(tex_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise common.DataValidationError(f"cannot read {path}: {exc}") from exc
    normalized = normalize_tex(text)

    checks: list[tuple[str, bool]] = []

    def raw(label: str, needle: str) -> None:
        checks.append((label, needle in text))

    def norm(label: str, needle: str) -> None:
        checks.append((label, normalize_tex(needle) in normalized))

    # Document structure / figure inclusions.
    raw("documentclass ctexart", "ctexart")
    raw("Fandol fonts (fontset=fandol)", "fontset=fandol")
    raw("winning-rate figure included", "figures/learning_curves_winning_rate.pdf")
    raw("total-score figure included", "figures/learning_curves_total_score.pdf")

    # Table header (no "Best" column in the paper-style table).
    for name in TABLE_HEADER:
        norm(f"table header {name!r}", name)

    # Our result rows (label + three formatted mean ± CI values).
    for algorithm in ALGORITHMS:
        stats = data.algorithms[algorithm]
        label = ALGORITHM_LABELS.get(algorithm, algorithm)
        raw(f"algorithm label {label}", label)
        norm(f"{label} winning rate", format_pm(stats["win_rate"], 4))
        norm(f"{label} total score", format_pm(stats["total_score"], 1))
        norm(f"{label} CPU time", format_pm(stats["cpu_time_seconds"], 1))

    # Paper reference values (Table I, alpha = 0.0025) for winning rate/score.
    for algorithm in ALGORITHMS:
        label = ALGORITHM_LABELS.get(algorithm, algorithm)
        norm(f"paper {label} winning rate", format_pm(common.paper_stat(algorithm, "win_rate"), 4))
        norm(f"paper {label} total score", format_pm(common.paper_stat(algorithm, "total_score"), 1))

    # Paper Table II CPU times.
    for algorithm in ALGORITHMS:
        label = ALGORITHM_LABELS.get(algorithm, algorithm)
        norm(f"paper {label} CPU time", format_pm(paper_cpu_stat(algorithm), 1))

    # Paper Table II Q-Learning row at its best alpha = 0.005.
    q_best = paper_q_best_stats()
    norm("paper Q-Learning best-alpha winning rate", format_pm(q_best["win_rate"], 4))
    norm("paper Q-Learning best-alpha total score", format_pm(q_best["total_score"], 1))

    # Signed differences between our results and the paper reference values.
    for row in comparison_rows(data):
        label = row["label"]
        norm(f"{label} winning-rate delta", row["win_delta"])
        norm(f"{label} total-score delta", row["score_delta"])
        norm(f"{label} combined winning-rate CI half-width", row["win_combined"])
        norm(f"{label} combined total-score CI half-width", row["score_combined"])

    # Protocol constants.
    norm("protocol alpha", f"{data.alpha():g}")
    norm("protocol training games", str(int(data.protocol.get("games", config.TRAIN_GAMES))))
    norm("protocol evaluation games", str(int(data.protocol.get("eval_games", config.EVAL_GAMES))))
    norm("protocol independent runs", str(data.n_runs()))
    norm("protocol total weights", str(config.TOTAL_WEIGHTS))
    norm("t critical value t_{0.975,29}", "2.0452")
    return checks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the paper-style Table II reproduction and cross-check reproduce.tex.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--summary", type=Path, default=common.DEFAULT_SUMMARY, metavar="PATH", help="summary.json written by main/reproduce.py")
    parser.add_argument("--format", choices=("text", "markdown", "latex"), default="text", help="output format")
    parser.add_argument("--comparison", action=argparse.BooleanOptionalAction, default=None, help="include the paper comparison table (default: on for text/markdown, off for latex)")
    parser.add_argument("--latex-float", action="store_true", help="with --format latex: emit complete table floats (booktabs) instead of bare tabular bodies")
    parser.add_argument("--caption", default=None, help="caption for the main LaTeX table float")
    parser.add_argument("--label", default=None, help="label for the main LaTeX table float")
    parser.add_argument("--comparison-caption", default=None, help="caption for the comparison LaTeX table float")
    parser.add_argument("--comparison-label", default=None, help="label for the comparison LaTeX table float")
    parser.add_argument("--out", type=Path, default=None, metavar="PATH", help="write the rendered table to PATH instead of stdout")
    parser.add_argument("--check-tex", type=Path, default=None, metavar="TEX", help="verify all data-derived numbers appear in this LaTeX file and exit")
    parser.add_argument("--expect-protocol", action="store_true", help="strictly require the full paper protocol (30 runs x 500,000 games, etc.)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.latex_float and args.format != "latex":
        parser.error("--latex-float requires --format latex")
    try:
        data = load_summary(args.summary, expect_protocol=bool(args.expect_protocol))
        if args.check_tex is not None:
            checks = check_tex(data, args.check_tex)
            failed = [label for label, ok in checks if not ok]
            for label, ok in checks:
                print(f"[{'ok' if ok else 'MISSING'}] {label}")
            print()
            if failed:
                print(f"FAILED: {len(failed)}/{len(checks)} checks missing from {args.check_tex}:")
                for label in failed:
                    print(f"  - {label}")
                return 1
            print(f"OK: all {len(checks)} checks passed for {args.check_tex}")
            return 0

        include_comparison = (
            args.format in ("text", "markdown") if args.comparison is None else bool(args.comparison)
        )
        if args.format == "text":
            rendered = render_text(data, include_comparison=include_comparison)
        elif args.format == "markdown":
            rendered = render_markdown(data, include_comparison=include_comparison)
        else:
            rendered = render_latex(
                data,
                include_comparison=include_comparison,
                latex_float=bool(args.latex_float),
                caption=args.caption,
                label=args.label,
                comparison_caption=args.comparison_caption,
                comparison_label=args.comparison_label,
            )
    except (common.DataValidationError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.out is not None:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
        print(f"wrote {target}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
