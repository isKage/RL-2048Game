"""Shared data model, validation and styling for the reporting scripts.

The two command-line tools that produce the reproduction report are:

* :mod:`tests.report.plot_results` -- reads
  ``outputs/logs/reproduce/training/summary.json`` and/or
  ``outputs/logs/reproduce/training/learning_curves.csv`` and draws the two
  learning-curve figures (winning rate and total score);
* :mod:`tests.report.table_results` -- renders the Table II reproduction and
  the comparison with the paper, and cross-checks the numbers written in
  ``outputs/reports/reproduce/reproduce.tex``.

This module holds what they share: the expected schema (the exact keys/columns
written by :mod:`src.reproduce.training.campaign`), strict-but-helpful loaders and
validators, the colour palette and the matplotlib typography.  Matplotlib is
imported lazily (only by :func:`apply_matplotlib_style`) so the data layer can
be imported and tested without a plotting backend.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reproduce import config  # noqa: E402

# ---------------------------------------------------------------------------
# Project constants (single source of truth: config.py)
# ---------------------------------------------------------------------------
ALGORITHMS: tuple[str, ...] = tuple(config.ALGORITHMS)
ALGORITHM_LABELS: dict[str, str] = dict(config.ALGORITHM_LABELS)
PAPER_REFERENCE: dict[str, dict[str, float]] = {
    algorithm: dict(values) for algorithm, values in config.PAPER_REFERENCE.items()
}

DEFAULT_SUMMARY: Path = Path(config.TRAIN_LOG_DIR) / "summary.json"
DEFAULT_CURVES_CSV: Path = Path(config.TRAIN_LOG_DIR) / "learning_curves.csv"
DEFAULT_FIGURE_DIR: Path = Path(config.FIGURE_DIR)
DEFAULT_REPORT_DIR: Path = Path(config.REPRODUCE_REPORT_DIR)
DEFAULT_REPORT_FIGURE_DIR: Path = DEFAULT_REPORT_DIR / "figures"
DEFAULT_REPORT_TEX: Path = DEFAULT_REPORT_DIR / "reproduce.tex"

#: Column order of ``learning_curves.csv`` (written by
#: :func:`src.reproduce.training.campaign.write_learning_curves_csv`) and the keys of every
#: row in ``summary.json['learning_curves']``.
CURVE_FIELDS: tuple[str, ...] = (
    "algorithm",
    "trained_games",
    "eval_games",
    "n_runs",
    "win_rate_mean",
    "win_rate_std",
    "win_rate_ci_half",
    "score_mean",
    "score_std",
    "score_ci_half",
)

#: Table header used by ``summary.json['table']`` and by the paper's Table II.
TABLE_HEADER: tuple[str, ...] = (
    "Algorithm",
    "Winning rate",
    "Total score",
    "CPU time [s]",
)

# ---------------------------------------------------------------------------
# Figure style: colourblind-safe Okabe-Ito palette, one fixed colour per method
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "q-learning": "#D55E00",     # vermillion
    "td-state": "#0072B2",       # blue
    "td-afterstate": "#009E73",  # bluish green
}
MARKERS: dict[str, str] = {
    "q-learning": "o",
    "td-state": "s",
    "td-afterstate": "^",
}
BAND_ALPHA: float = 0.18
GRID_COLOR: str = "#e2e8f0"
SPINE_COLOR: str = "#94a3b8"
TICK_COLOR: str = "#475569"
MUTED_INK: str = "#64748b"
PAPER_REF_COLOR: str = "#64748b"
PAPER_REF_DASH: tuple[int, tuple[float, float]] = (0, (1.6, 2.2))


# ---------------------------------------------------------------------------
# Errors and data model
# ---------------------------------------------------------------------------
class DataValidationError(ValueError):
    """Raised when ``summary.json`` / ``learning_curves.csv`` are malformed."""


@dataclass(frozen=True)
class CurvePoint:
    """One aggregated evaluation point of one algorithm (mean over runs)."""

    algorithm: str
    trained_games: int
    eval_games: int
    n_runs: int
    win_rate_mean: float
    win_rate_std: float | None
    win_rate_ci_half: float
    score_mean: float
    score_std: float | None
    score_ci_half: float

    @property
    def games_k(self) -> float:
        """Training games in thousands (the x-axis unit of the figures)."""
        return self.trained_games / 1000.0


@dataclass
class CurveData:
    """Validated learning curves for all three algorithms."""

    source: str
    points: dict[str, list[CurvePoint]]
    alpha: float
    protocol: dict[str, Any] = field(default_factory=dict)
    generated_at: str | None = None
    summary_path: Path | None = None
    curves_path: Path | None = None
    source_detail: str = ""

    @property
    def algorithms(self) -> list[str]:
        return [algorithm for algorithm in ALGORITHMS if algorithm in self.points]

    def grid(self) -> list[int]:
        """Training-game grid shared by every algorithm."""
        return [point.trained_games for point in self.points[ALGORITHMS[0]]]

    def n_runs_values(self) -> list[int]:
        return sorted({point.n_runs for rows in self.points.values() for point in rows})

    def eval_games_values(self) -> list[int]:
        return sorted({point.eval_games for rows in self.points.values() for point in rows})

    def n_runs_label(self) -> str:
        values = self.n_runs_values()
        if len(values) == 1:
            return f"{values[0]} runs"
        return f"{values[0]}-{values[-1]} runs"


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------
def _as_float(value: Any, field_name: str, context: str) -> float:
    if isinstance(value, bool) or value is None:
        raise DataValidationError(f"{context}: {field_name} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"{context}: {field_name} must be a number, got {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise DataValidationError(f"{context}: {field_name} must be finite, got {value!r}")
    return number


def _as_int(value: Any, field_name: str, context: str) -> int:
    if isinstance(value, bool) or value is None:
        raise DataValidationError(f"{context}: {field_name} must be an integer, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise DataValidationError(
                f"{context}: {field_name} must be an integer, got {value!r}"
            )
        return int(value)
    try:
        return int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"{context}: {field_name} must be an integer, got {value!r}"
        ) from exc


def _optional_float(value: Any, field_name: str, context: str) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _as_float(value, field_name, context)


def read_json_object(path: str | Path, *, context: str | None = None) -> dict[str, Any]:
    """Read a JSON object, turning I/O and parse errors into validation errors."""
    source = Path(path)
    label = context or str(source)
    try:
        with source.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise DataValidationError(f"{label}: file not found") from exc
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise DataValidationError(f"{label}: cannot parse JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise DataValidationError(f"{label}: expected a JSON object, got {type(data).__name__}")
    return data


# ---------------------------------------------------------------------------
# Learning-curve schema: parsing and validation
# ---------------------------------------------------------------------------
def _parse_curve_row(row: Mapping[str, Any], context: str) -> CurvePoint:
    missing = [name for name in CURVE_FIELDS if name not in row]
    if missing:
        raise DataValidationError(f"{context}: missing field(s): {', '.join(missing)}")
    algorithm = str(row["algorithm"]).strip().lower()
    return CurvePoint(
        algorithm=algorithm,
        trained_games=_as_int(row["trained_games"], "trained_games", context),
        eval_games=_as_int(row["eval_games"], "eval_games", context),
        n_runs=_as_int(row["n_runs"], "n_runs", context),
        win_rate_mean=_as_float(row["win_rate_mean"], "win_rate_mean", context),
        win_rate_std=_optional_float(row["win_rate_std"], "win_rate_std", context),
        win_rate_ci_half=_as_float(row["win_rate_ci_half"], "win_rate_ci_half", context),
        score_mean=_as_float(row["score_mean"], "score_mean", context),
        score_std=_optional_float(row["score_std"], "score_std", context),
        score_ci_half=_as_float(row["score_ci_half"], "score_ci_half", context),
    )


def parse_curve_rows(
    rows: Sequence[Mapping[str, Any]], *, context: str
) -> dict[str, list[CurvePoint]]:
    """Parse curve rows (from summary.json or CSV) into per-algorithm points."""
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise DataValidationError(f"{context}: expected a list of curve rows")
    points: dict[str, list[CurvePoint]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise DataValidationError(f"{context}: row {index} is not an object: {row!r}")
        point = _parse_curve_row(row, f"{context}[{index}]")
        points.setdefault(point.algorithm, []).append(point)
    return points


def validate_curve_points(
    points: dict[str, list[CurvePoint]],
    *,
    context: str = "curves",
    expect_runs: int = 0,
    expect_games: int = 0,
    expect_protocol: bool = False,
    alpha: float | None = None,
) -> None:
    """Validate the curve schema, values and (optionally) the full protocol.

    The function normalises each per-algorithm list to increasing
    ``trained_games`` order.  Raises :class:`DataValidationError` with a
    human-readable message on the first problem found.
    """
    expect_runs = int(expect_runs or 0)
    expect_games = int(expect_games or 0)
    if expect_protocol:
        expect_runs = int(config.NUM_RUNS)
        expect_games = int(config.TRAIN_GAMES)
        if alpha is not None and not math.isclose(
            float(alpha), float(config.ALPHA), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise DataValidationError(
                f"{context}: alpha is {alpha!r}, expected config.ALPHA={config.ALPHA!r}"
            )

    if not points:
        raise DataValidationError(f"{context}: no learning-curve rows to plot")
    unknown = sorted(set(points) - set(ALGORITHMS))
    if unknown:
        raise DataValidationError(
            f"{context}: unexpected algorithm(s) {unknown}; expected {list(ALGORITHMS)}"
        )
    missing = [algorithm for algorithm in ALGORITHMS if not points.get(algorithm)]
    if missing:
        raise DataValidationError(
            f"{context}: no learning-curve rows for algorithm(s) {missing}"
        )

    for algorithm in ALGORITHMS:
        ordered = sorted(points[algorithm], key=lambda point: point.trained_games)
        points[algorithm] = ordered
        games = [point.trained_games for point in ordered]
        if any(value <= 0 for value in games):
            raise DataValidationError(
                f"{context}: {algorithm}: trained_games must be positive, got {games}"
            )
        if len(set(games)) != len(games):
            duplicates = sorted({value for value in games if games.count(value) > 1})
            raise DataValidationError(
                f"{context}: {algorithm}: duplicate trained_games values {duplicates}"
            )
        for point in ordered:
            where = f"{context}: {algorithm} @ {point.trained_games} games"
            if point.n_runs < 1:
                raise DataValidationError(f"{where}: n_runs must be >= 1, got {point.n_runs}")
            if point.eval_games < 0:
                raise DataValidationError(
                    f"{where}: eval_games must be >= 0, got {point.eval_games}"
                )
            if not 0.0 <= point.win_rate_mean <= 1.0:
                raise DataValidationError(
                    f"{where}: win_rate_mean must be in [0, 1], got {point.win_rate_mean}"
                )
            if point.win_rate_ci_half < 0.0:
                raise DataValidationError(
                    f"{where}: win_rate_ci_half must be >= 0, got {point.win_rate_ci_half}"
                )
            if point.score_mean < 0.0:
                raise DataValidationError(
                    f"{where}: score_mean must be >= 0, got {point.score_mean}"
                )
            if point.score_ci_half < 0.0:
                raise DataValidationError(
                    f"{where}: score_ci_half must be >= 0, got {point.score_ci_half}"
                )
        if expect_runs:
            wrong = [
                (point.trained_games, point.n_runs)
                for point in ordered
                if point.n_runs != expect_runs
            ]
            if wrong:
                raise DataValidationError(
                    f"{context}: {algorithm}: expected n_runs={expect_runs} at every point, "
                    f"got (trained_games, n_runs)={wrong[:5]}"
                )
        if expect_games and ordered[-1].trained_games != expect_games:
            raise DataValidationError(
                f"{context}: {algorithm}: last learning-curve point is "
                f"{ordered[-1].trained_games} games, expected {expect_games}"
            )

    grids = {algorithm: tuple(point.trained_games for point in points[algorithm]) for algorithm in ALGORITHMS}
    reference = grids[ALGORITHMS[0]]
    for algorithm in ALGORITHMS[1:]:
        if grids[algorithm] != reference:
            raise DataValidationError(
                f"{context}: learning-curve grids differ between {ALGORITHMS[0]} and "
                f"{algorithm}: {len(reference)} vs {len(grids[algorithm])} points"
            )

    if expect_protocol:
        expected_grid = tuple(
            list(range(int(config.CURVE_EVAL_INTERVAL), int(config.TRAIN_GAMES), int(config.CURVE_EVAL_INTERVAL)))
            + [int(config.TRAIN_GAMES)]
        )
        if reference != expected_grid:
            raise DataValidationError(
                f"{context}: learning-curve grid does not match the paper protocol "
                f"(every {config.CURVE_EVAL_INTERVAL} games up to {config.TRAIN_GAMES}); "
                f"got {list(reference[:4])}...{list(reference[-2:])}"
            )
        for algorithm in ALGORITHMS:
            ordered = points[algorithm]
            for point in ordered[:-1]:
                if point.eval_games != int(config.CURVE_EVAL_GAMES):
                    raise DataValidationError(
                        f"{context}: {algorithm} @ {point.trained_games} games: "
                        f"eval_games={point.eval_games}, expected {config.CURVE_EVAL_GAMES}"
                    )
            final = ordered[-1]
            if final.eval_games != int(config.EVAL_GAMES):
                raise DataValidationError(
                    f"{context}: {algorithm} final point: eval_games={final.eval_games}, "
                    f"expected {config.EVAL_GAMES}"
                )


def load_curves_from_csv(path: str | Path) -> tuple[dict[str, list[CurvePoint]], dict[str, Any]]:
    """Parse a long-format learning-curve CSV into per-algorithm points."""
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = [str(name).strip() for name in (reader.fieldnames or [])]
            if not fieldnames:
                raise DataValidationError(f"{source}: learning-curves CSV has no header")
            missing = [name for name in CURVE_FIELDS if name not in fieldnames]
            if missing:
                raise DataValidationError(
                    f"{source}: learning-curves CSV is missing column(s): {', '.join(missing)} "
                    f"(found: {fieldnames})"
                )
            rows = [
                {str(key).strip(): value for key, value in row.items() if key is not None}
                for row in reader
                if any(str(value or "").strip() for value in row.values())
            ]
    except OSError as exc:
        raise DataValidationError(f"cannot read learning-curves CSV {source}: {exc}") from exc
    if not rows:
        raise DataValidationError(f"{source}: learning-curves CSV has no data rows")
    points = parse_curve_rows(rows, context=str(source))
    return points, {"source_csv": str(source)}


def _curves_from_summary(
    summary_path: Path, *, cross_check_path: Path | None
) -> CurveData:
    data = read_json_object(summary_path, context=str(summary_path))
    rows = data.get("learning_curves")
    if not isinstance(rows, list) or not rows:
        raise DataValidationError(
            f"{summary_path}: 'learning_curves' is missing or empty "
            f"(run main/reproduce.py or pass --source csv)"
        )
    points = parse_curve_rows(rows, context=f"{summary_path}:learning_curves")
    protocol = data.get("protocol") if isinstance(data.get("protocol"), Mapping) else {}
    alpha = _as_float(protocol.get("alpha", config.ALPHA), "protocol.alpha", str(summary_path))
    generated_at = data.get("generated_at")
    detail = "summary.json"
    if cross_check_path is not None and cross_check_path.exists():
        csv_points, _ = load_curves_from_csv(cross_check_path)
        validate_curve_points(csv_points, context=f"{cross_check_path} (cross-check)")
        _cross_check_curves(points, csv_points, summary_path=summary_path, curves_path=cross_check_path)
        detail = "summary.json (cross-checked against learning_curves.csv)"
    return CurveData(
        source="summary",
        points=points,
        alpha=alpha,
        protocol=dict(protocol),
        generated_at=str(generated_at) if generated_at is not None else None,
        summary_path=summary_path,
        curves_path=cross_check_path,
        source_detail=detail,
    )


def _cross_check_curves(
    summary_points: dict[str, list[CurvePoint]],
    csv_points: dict[str, list[CurvePoint]],
    *,
    summary_path: Path,
    curves_path: Path,
) -> None:
    """Verify that summary.json and learning_curves.csv carry identical numbers."""
    for algorithm in ALGORITHMS:
        left = sorted(summary_points.get(algorithm, []), key=lambda point: point.trained_games)
        right = sorted(csv_points.get(algorithm, []), key=lambda point: point.trained_games)
        if len(left) != len(right):
            raise DataValidationError(
                f"summary.json and learning_curves.csv disagree for {algorithm}: "
                f"{len(left)} vs {len(right)} points ({summary_path} vs {curves_path})"
            )
        for a, b in zip(left, right):
            if a.trained_games != b.trained_games:
                raise DataValidationError(
                    f"summary.json and learning_curves.csv disagree on trained_games for "
                    f"{algorithm}: {a.trained_games} vs {b.trained_games}"
                )
            for name in ("n_runs", "eval_games"):
                if getattr(a, name) != getattr(b, name):
                    raise DataValidationError(
                        f"summary.json and learning_curves.csv disagree on {name} for "
                        f"{algorithm} @ {a.trained_games} games: {getattr(a, name)} vs {getattr(b, name)}"
                    )
            for name in ("win_rate_mean", "win_rate_ci_half", "score_mean", "score_ci_half"):
                x, y = getattr(a, name), getattr(b, name)
                if not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9):
                    raise DataValidationError(
                        f"summary.json and learning_curves.csv disagree on {name} for "
                        f"{algorithm} @ {a.trained_games} games: {x!r} vs {y!r}"
                    )


def load_curves(
    *,
    summary_path: str | Path | None = DEFAULT_SUMMARY,
    curves_path: str | Path | None = DEFAULT_CURVES_CSV,
    source: str = "auto",
    cross_check: bool = True,
    expect_runs: int = 0,
    expect_games: int = 0,
    expect_protocol: bool = False,
) -> CurveData:
    """Load and validate the learning curves from summary.json and/or the CSV.

    Parameters
    ----------
    summary_path, curves_path:
        Locations of ``summary.json`` and ``learning_curves.csv``.
    source:
        ``"auto"`` (summary.json when present, otherwise the CSV),
        ``"summary"`` or ``"csv"``.
    cross_check:
        In summary mode, also verify the CSV (when present) equals the summary.
    expect_runs, expect_games, expect_protocol:
        Optional strict protocol checks (see :func:`validate_curve_points`).
    """
    summary = Path(summary_path) if summary_path is not None else None
    curves = Path(curves_path) if curves_path is not None else None
    mode = str(source).strip().lower()
    if mode not in ("auto", "summary", "csv"):
        raise ValueError(f"unknown source mode {source!r}; expected auto, summary or csv")

    if mode == "summary":
        if summary is None or not summary.exists():
            raise FileNotFoundError(f"summary file not found: {summary}")
        data = _curves_from_summary(summary, cross_check_path=curves if cross_check else None)
    elif mode == "csv":
        if curves is None or not curves.exists():
            raise FileNotFoundError(f"learning curves CSV not found: {curves}")
        points, protocol = load_curves_from_csv(curves)
        data = CurveData(
            source="csv",
            points=points,
            alpha=float(config.ALPHA),
            protocol=protocol,
            summary_path=summary,
            curves_path=curves,
            source_detail="learning_curves.csv",
        )
    else:
        if summary is not None and summary.exists():
            data = _curves_from_summary(summary, cross_check_path=curves if cross_check else None)
        elif curves is not None and curves.exists():
            points, protocol = load_curves_from_csv(curves)
            data = CurveData(
                source="csv",
                points=points,
                alpha=float(config.ALPHA),
                protocol=protocol,
                summary_path=summary,
                curves_path=curves,
                source_detail="learning_curves.csv (summary.json not found)",
            )
        else:
            raise FileNotFoundError(
                f"neither summary.json ({summary}) nor learning_curves.csv ({curves}) exists; "
                f"run main/reproduce.py first"
            )

    validate_curve_points(
        data.points,
        context=f"{data.source_detail}",
        expect_runs=expect_runs,
        expect_games=expect_games,
        expect_protocol=expect_protocol,
        alpha=data.alpha,
    )
    return data


# ---------------------------------------------------------------------------
# Paper reference helpers
# ---------------------------------------------------------------------------
def paper_stat(algorithm: str, metric: str) -> dict[str, float]:
    """Paper reference value as a ``mean_ci``-style dict for one metric."""
    reference = PAPER_REFERENCE[algorithm]
    if metric == "win_rate":
        return {"mean": float(reference["win_rate"]), "ci_half": float(reference["win_rate_ci"])}
    if metric == "total_score":
        return {"mean": float(reference["total_score"]), "ci_half": float(reference["score_ci"])}
    raise KeyError(f"unknown paper reference metric: {metric!r}")


# ---------------------------------------------------------------------------
# Matplotlib typography (imported lazily so data tests stay lightweight)
# ---------------------------------------------------------------------------
def apply_matplotlib_style() -> None:
    """Apply the shared publication-quality matplotlib rcParams.

    The caller is responsible for selecting a headless backend
    (``matplotlib.use("Agg")``) before importing ``pyplot``.
    """
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 10.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.5,
            "axes.labelpad": 6.0,
            "axes.linewidth": 0.8,
            "axes.edgecolor": SPINE_COLOR,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "xtick.color": TICK_COLOR,
            "ytick.color": TICK_COLOR,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": 8.8,
            "legend.title_fontsize": 8.4,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


__all__ = [
    "ALGORITHMS",
    "ALGORITHM_LABELS",
    "BAND_ALPHA",
    "COLORS",
    "CURVE_FIELDS",
    "CurveData",
    "CurvePoint",
    "DEFAULT_CURVES_CSV",
    "DEFAULT_FIGURE_DIR",
    "DEFAULT_REPORT_DIR",
    "DEFAULT_REPORT_FIGURE_DIR",
    "DEFAULT_REPORT_TEX",
    "DEFAULT_SUMMARY",
    "DataValidationError",
    "GRID_COLOR",
    "MARKERS",
    "MUTED_INK",
    "PAPER_REFERENCE",
    "PAPER_REF_COLOR",
    "PAPER_REF_DASH",
    "PROJECT_ROOT",
    "SPINE_COLOR",
    "TABLE_HEADER",
    "TICK_COLOR",
    "apply_matplotlib_style",
    "load_curves",
    "load_curves_from_csv",
    "paper_stat",
    "parse_curve_rows",
    "read_json_object",
    "validate_curve_points",
]
