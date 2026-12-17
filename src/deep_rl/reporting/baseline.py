"""Read-only loader, validator and cross-checker for the 2014 baseline data.

Data sources (never written, never re-trained by this package):

* ``outputs/logs/reproduce/training/learning_curves.csv`` — 3 algorithms × 20 points
  (25k..500k, 30-run means, 200 evaluation games per point, final point 1000);
* ``outputs/logs/reproduce/training/summary.json`` — final per-algorithm statistics
  (30-run mean ± 95% t-CI half-width, CPU time), ``table.rows`` and protocol;
* ``outputs/reports/reproduce/reproduce.tex`` — the frozen 2014 reproduction
  report whose Table II must agree with ``summary.json``.

The loader verifies all three against each other and records the result so the
comparison report can state exactly what was checked and quote file hashes.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.formatting import (  # noqa: E402
    baseline_pm_cell,
    baseline_plain_pm,
)
from src.deep_rl.reporting.io_utils import (  # noqa: E402
    file_record,
    read_csv_rows,
    read_json,
    sha256_file,
    write_json,
)
from src.deep_rl.reporting.paths import (  # noqa: E402
    BASELINE_CHECKPOINTS,
    BASELINE_CURVE_EVAL_GAMES,
    BASELINE_CURVE_INTERVAL,
    BASELINE_EVAL_GAMES,
    BASELINE_GAMES,
    BASELINE_LABELS,
    BASELINE_METHODS,
    BASELINE_RUNS,
    DEFAULT_AUDIT_HASHES,
    DEFAULT_BASELINE_LOG_DIR,
    DEFAULT_REPRODUCE_TEX,
    PROJECT_ROOT,
    relpath,
)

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

TABLE_HEADER_2014: tuple[str, ...] = (
    "Algorithm",
    "Winning rate",
    "Total score",
    "CPU time [s]",
)

METRIC_KEYS: tuple[tuple[str, str, str], ...] = (
    # (table column index, report kind, summary['algorithms'][algo] key)
    ("winning_rate", "rate", "win_rate"),
    ("average_total_score", "score", "total_score"),
    ("cpu_time_s", "cpu", "cpu_time_seconds"),
)

#: Fallback environment facts as stated in the 2014 reproduction report.
_BASELINE_ENV_FALLBACK: dict[str, Any] = {
    "software": "Python 3.11 + Numba 0.68",
    "python": "3.11",
    "numba": "0.68",
    "device": "CPU only",
    "cpu": "Intel Core i9-14900HX, 24 cores",
    "cpu_name": "Intel Core i9-14900HX",
    "cpu_cores": "24 核",
    "verified_from_tex": False,
    "paper_implementation": "Java (2014)",
}


class BaselineValidationError(ValueError):
    """Raised when the 2014 baseline files are inconsistent."""


@dataclass(frozen=True)
class BaselineCurvePoint:
    """One 30-run aggregate learning-curve point of one 2014 algorithm."""

    algorithm: str
    training_games: int
    eval_games: int
    n_runs: int
    winning_rate: float
    winning_rate_ci_half: float
    winning_rate_ci_low: float
    winning_rate_ci_high: float
    mean_total_score: float
    mean_total_score_ci_half: float
    mean_total_score_ci_low: float
    mean_total_score_ci_high: float

    @property
    def games_k(self) -> float:
        return self.training_games / 1000.0


@dataclass(frozen=True)
class BaselineFinalRow:
    """Final 500k result of one 2014 algorithm (30-run mean ± 95% CI half)."""

    algorithm: str
    label: str
    winning_rate: float
    winning_rate_ci_half: float
    mean_total_score: float
    mean_total_score_ci_half: float
    cpu_time_s: float
    cpu_time_ci_half: float
    n_runs: int

    def tex_cells(self) -> list[str]:
        """Cells exactly as shown in the 2014 reproduction Table II."""
        return [
            self.label,
            baseline_pm_cell(self.winning_rate, self.winning_rate_ci_half, "rate"),
            baseline_pm_cell(self.mean_total_score, self.mean_total_score_ci_half, "score"),
            baseline_pm_cell(self.cpu_time_s, self.cpu_time_ci_half, "cpu"),
        ]


@dataclass
class BaselineData:
    """Validated 2014 baseline data + cross-check evidence."""

    baseline_log_dir: Path
    summary_path: Path
    curves_path: Path
    reproduce_tex_path: Path
    protocol: dict[str, Any]
    curves: dict[str, list[BaselineCurvePoint]]
    final_rows: list[BaselineFinalRow]
    final_by_algorithm: dict[str, BaselineFinalRow]
    table_header: list[str]
    table_rows_raw: list[list[str]]
    environment: dict[str, Any]
    crosscheck: dict[str, Any]
    source_records: dict[str, dict[str, Any]]
    summary: dict[str, Any] = field(repr=False)

    @property
    def ok(self) -> bool:
        return bool(self.crosscheck.get("ok"))

    def algorithms(self) -> list[str]:
        return [algo for algo in BASELINE_METHODS if algo in self.curves]

    def final_row(self, algorithm: str) -> BaselineFinalRow:
        return self.final_by_algorithm[algorithm]


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _parse_plain_pm(text: str) -> tuple[float, float]:
    raw = str(text).strip()
    if "+/-" not in raw:
        raise ValueError(f"not a 'mean +/- half' cell: {raw!r}")
    left, right = raw.split("+/-", 1)
    return float(left.strip()), float(right.strip())


def _parse_tex_math_cell(cell: str) -> tuple[float, float]:
    """Parse ``$0.4757 \\pm 0.0065$`` / ``$20\\,394.8 \\pm 154.8$``."""
    raw = str(cell).strip()
    if raw.startswith("$") and raw.endswith("$"):
        raw = raw[1:-1]
    raw = raw.replace(r"\,", "").replace(" ", "")
    if r"\pm" not in raw:
        raise ValueError(f"not a 'mean \\pm half' LaTeX cell: {cell!r}")
    left, right = raw.split(r"\pm", 1)
    return float(left), float(right)


def _parse_reproduce_table_ii(tex: str) -> dict[str, Any]:
    """Extract the Table II header/rows from reproduce.tex (read-only)."""
    label_pos = tex.find(r"\label{tab:table-ii}")
    if label_pos < 0:
        raise ValueError("reproduce.tex: label tab:table-ii not found")
    table_start = tex.rfind(r"\begin{table}", 0, label_pos)
    table_end = tex.find(r"\end{table}", label_pos)
    if table_start < 0 or table_end < 0:
        raise ValueError("reproduce.tex: could not isolate the Table II table environment")
    block = tex[table_start:table_end]
    tab_start = block.find(r"\begin{tabular}")
    tab_end = block.find(r"\end{tabular}")
    if tab_start < 0 or tab_end < 0:
        raise ValueError("reproduce.tex: Table II tabular not found")
    tabular = block[tab_start:tab_end]
    rows: list[list[str]] = []
    for line in tabular.splitlines():
        stripped = line.strip()
        if "&" not in stripped or not stripped.endswith(r"\\"):
            continue
        body = stripped[: -len(r"\\")].strip()
        cells = [cell.strip() for cell in body.split("&")]
        rows.append(cells)
    if not rows:
        raise ValueError("reproduce.tex: Table II has no rows")
    return {"header": rows[0], "rows": rows[1:], "raw_block": block}


def _parse_baseline_environment(tex: str) -> dict[str, Any]:
    """Extract CPU / software details stated in reproduce.tex."""
    env = dict(_BASELINE_ENV_FALLBACK)
    pattern = re.compile(
        r"训练与评估由\s*Python\s*([0-9.]+)\s*与\s*Numba\s*([0-9.]+)\s*在\s*CPU（([^）]+)）上完成"
    )
    match = pattern.search(tex)
    if match:
        python_version, numba_version, cpu_raw = match.groups()
        cpu_name, _, cpu_cores = cpu_raw.partition("，")
        env.update(
            {
                "software": f"Python {python_version} + Numba {numba_version}",
                "python": python_version,
                "numba": numba_version,
                "device": "CPU only",
                "cpu": f"{cpu_name.strip()} ({cpu_cores.strip() or 'CPU'})",
                "cpu_name": cpu_name.strip(),
                "cpu_cores": cpu_cores.strip(),
                "verified_from_tex": True,
            }
        )
    else:
        # Be conservative: only keep the fallback if its tokens are at least present.
        tokens = ["Python 3.11", "Numba 0.68", "i9-14900HX"]
        env["verified_from_tex"] = all(token in tex for token in tokens)
    env["source"] = "outputs/reports/reproduce/reproduce.tex"
    return env


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def load_baseline(
    baseline_log_dir: str | Path = DEFAULT_BASELINE_LOG_DIR,
    reproduce_tex: str | Path = DEFAULT_REPRODUCE_TEX,
    *,
    project_root: str | Path = PROJECT_ROOT,
    audit_hashes_path: str | Path | None = DEFAULT_AUDIT_HASHES,
    strict: bool = True,
) -> BaselineData:
    """Load and validate all 2014 baseline sources (read-only)."""
    log_dir = Path(baseline_log_dir)
    tex_path = Path(reproduce_tex)
    summary_path = log_dir / "summary.json"
    curves_path = log_dir / "learning_curves.csv"
    errors: list[str] = []
    warnings: list[str] = []

    for path, label in (
        (summary_path, "summary.json"),
        (curves_path, "learning_curves.csv"),
        (tex_path, "reproduce.tex"),
    ):
        if not path.exists():
            errors.append(f"missing baseline file: {path} ({label})")
    if errors:
        raise BaselineValidationError("; ".join(errors))

    summary = read_json(summary_path)
    tex_text = tex_path.read_text(encoding="utf-8")
    fieldnames, csv_rows = read_csv_rows(curves_path)

    # -- summary.json protocol -------------------------------------------------
    protocol = dict(summary.get("protocol") or {})
    expected_protocol = {
        "runs": BASELINE_RUNS,
        "games": BASELINE_GAMES,
        "eval_games": BASELINE_EVAL_GAMES,
        "curve_eval_interval": BASELINE_CURVE_INTERVAL,
        "curve_eval_games": BASELINE_CURVE_EVAL_GAMES,
        "win_tile": 2048,
    }
    protocol_checks: list[dict[str, Any]] = []
    for key, expected in expected_protocol.items():
        actual = protocol.get(key)
        ok = actual == expected
        protocol_checks.append({"field": key, "expected": expected, "actual": actual, "ok": ok})
        if not ok:
            errors.append(f"summary.protocol.{key}: expected {expected!r}, got {actual!r}")
    alpha = protocol.get("alpha")
    alpha_ok = alpha is not None and abs(float(alpha) - 0.0025) <= 1e-12
    protocol_checks.append({"field": "alpha", "expected": 0.0025, "actual": alpha, "ok": alpha_ok})
    if not alpha_ok:
        warnings.append(f"summary.protocol.alpha={alpha!r} differs from the documented 0.0025")
    eps = protocol.get("epsilon")
    eps_ok = eps is not None and float(eps) == 0.0
    protocol_checks.append({"field": "epsilon", "expected": 0.0, "actual": eps, "ok": eps_ok})
    if not eps_ok:
        warnings.append(f"summary.protocol.epsilon={eps!r} differs from the documented 0.0")
    completed = summary.get("completed_runs") or {}
    for algo in BASELINE_METHODS:
        if int(completed.get(algo, -1)) != BASELINE_RUNS:
            errors.append(
                f"summary.completed_runs[{algo!r}]={completed.get(algo)!r} != {BASELINE_RUNS}"
            )

    # -- learning_curves.csv schema & values -----------------------------------
    if fieldnames != list(CURVE_FIELDS):
        errors.append(f"learning_curves.csv columns {fieldnames!r} != {list(CURVE_FIELDS)!r}")
    if len(csv_rows) != BASELINE_CHECKPOINTS * len(BASELINE_METHODS):
        errors.append(
            f"learning_curves.csv has {len(csv_rows)} rows, expected "
            f"{BASELINE_CHECKPOINTS * len(BASELINE_METHODS)}"
        )

    expected_grid = list(range(BASELINE_CURVE_INTERVAL, BASELINE_GAMES + 1, BASELINE_CURVE_INTERVAL))
    curves: dict[str, list[BaselineCurvePoint]] = {algo: [] for algo in BASELINE_METHODS}
    csv_keyed: dict[tuple[str, int], dict[str, Any]] = {}
    for index, raw in enumerate(csv_rows, start=2):
        try:
            algo = raw["algorithm"].strip()
            if algo not in curves:
                raise ValueError(f"unknown algorithm {algo!r}")
            trained = int(float(raw["trained_games"]))
            eval_games = int(float(raw["eval_games"]))
            n_runs = int(float(raw["n_runs"]))
            win_mean = float(raw["win_rate_mean"])
            win_std = float(raw["win_rate_std"])
            win_half = float(raw["win_rate_ci_half"])
            score_mean = float(raw["score_mean"])
            score_std = float(raw["score_std"])
            score_half = float(raw["score_ci_half"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"learning_curves.csv line {index}: {exc}")
            continue
        numeric = [win_mean, win_std, win_half, score_mean, score_std, score_half]
        if not all(math.isfinite(value) for value in numeric):
            errors.append(f"learning_curves.csv line {index}: non-finite numeric value")
            continue
        if not (0.0 <= win_mean <= 1.0) or win_half < 0 or score_half < 0:
            errors.append(f"learning_curves.csv line {index}: out-of-range value")
            continue
        point = BaselineCurvePoint(
            algorithm=algo,
            training_games=trained,
            eval_games=eval_games,
            n_runs=n_runs,
            winning_rate=win_mean,
            winning_rate_ci_half=win_half,
            winning_rate_ci_low=max(0.0, win_mean - win_half),
            winning_rate_ci_high=min(1.0, win_mean + win_half),
            mean_total_score=score_mean,
            mean_total_score_ci_half=score_half,
            mean_total_score_ci_low=max(0.0, score_mean - score_half),
            mean_total_score_ci_high=score_mean + score_half,
        )
        curves[algo].append(point)
        csv_keyed[(algo, trained)] = {
            "eval_games": eval_games,
            "n_runs": n_runs,
            "win_rate_mean": win_mean,
            "win_rate_std": win_std,
            "win_rate_ci_half": win_half,
            "score_mean": score_mean,
            "score_std": score_std,
            "score_ci_half": score_half,
        }

    for algo in BASELINE_METHODS:
        rows = sorted(curves[algo], key=lambda p: p.training_games)
        curves[algo] = rows
        games = [p.training_games for p in rows]
        if games != expected_grid:
            errors.append(
                f"{algo}: curve grid mismatch; expected {expected_grid[0]}..{expected_grid[-1]} "
                f"step {BASELINE_CURVE_INTERVAL}, got {games[:3]}...{games[-3:]}"
            )
        for point in rows:
            expected_eval = BASELINE_EVAL_GAMES if point.training_games == BASELINE_GAMES else BASELINE_CURVE_EVAL_GAMES
            if point.eval_games != expected_eval:
                errors.append(
                    f"{algo}@{point.training_games}: eval_games={point.eval_games}, expected {expected_eval}"
                )
            if point.n_runs != BASELINE_RUNS:
                errors.append(f"{algo}@{point.training_games}: n_runs={point.n_runs}, expected {BASELINE_RUNS}")

    # -- learning_curves.csv <-> summary.learning_curves ----------------------
    summary_curves = summary.get("learning_curves") or []
    summary_keyed: dict[tuple[str, int], dict[str, Any]] = {}
    for entry in summary_curves:
        try:
            key = (str(entry["algorithm"]), int(entry["trained_games"]))
        except (KeyError, TypeError, ValueError):
            errors.append(f"summary.learning_curves entry malformed: {entry!r}")
            continue
        summary_keyed[key] = entry

    curve_fields_to_compare = [
        "eval_games",
        "n_runs",
        "win_rate_mean",
        "win_rate_std",
        "win_rate_ci_half",
        "score_mean",
        "score_std",
        "score_ci_half",
    ]
    curves_max_diff = {key: 0.0 for key in curve_fields_to_compare}
    curves_mismatches: list[dict[str, Any]] = []
    for key, csv_entry in csv_keyed.items():
        entry = summary_keyed.get(key)
        if entry is None:
            curves_mismatches.append({"key": list(key), "field": "*", "reason": "missing in summary"})
            continue
        for field_name in curve_fields_to_compare:
            try:
                diff = abs(float(csv_entry[field_name]) - float(entry[field_name]))
            except (KeyError, TypeError, ValueError):
                curves_mismatches.append({"key": list(key), "field": field_name, "reason": "malformed"})
                continue
            curves_max_diff[field_name] = max(curves_max_diff[field_name], diff)
            if diff > 1e-9:
                curves_mismatches.append(
                    {"key": list(key), "field": field_name, "csv": csv_entry[field_name], "summary": entry[field_name], "abs_diff": diff}
                )
    for key in summary_keyed:
        if key not in csv_keyed:
            curves_mismatches.append({"key": list(key), "field": "*", "reason": "missing in CSV"})
    curves_ok = (
        not curves_mismatches
        and len(summary_keyed) == len(csv_keyed) == BASELINE_CHECKPOINTS * len(BASELINE_METHODS)
    )
    if not curves_ok:
        errors.append(f"learning_curves.csv vs summary.learning_curves: {len(curves_mismatches)} mismatches")

    # -- final rows from summary['algorithms'] --------------------------------
    algorithms = summary.get("algorithms") or {}
    final_rows: list[BaselineFinalRow] = []
    final_by_algorithm: dict[str, BaselineFinalRow] = {}
    metrics_checks: list[dict[str, Any]] = []
    for algo in BASELINE_METHODS:
        entry = algorithms.get(algo)
        if not isinstance(entry, dict):
            errors.append(f"summary.algorithms[{algo!r}] missing")
            continue
        label = str(entry.get("label") or BASELINE_LABELS[algo])
        stats: dict[str, dict[str, Any]] = {}
        for _name, kind, key in METRIC_KEYS:
            stat = entry.get(key)
            if not isinstance(stat, dict) or "mean" not in stat or "ci_half" not in stat:
                errors.append(f"summary.algorithms[{algo!r}].{key} missing mean/ci_half")
                stat = {"mean": float("nan"), "ci_half": float("nan")}
            stats[kind] = stat
            n = stat.get("n")
            if n is not None and int(n) != BASELINE_RUNS:
                errors.append(f"summary.algorithms[{algo!r}].{key}.n={n} != {BASELINE_RUNS}")
            if not (math.isfinite(float(stat["mean"])) and math.isfinite(float(stat["ci_half"]))):
                errors.append(f"summary.algorithms[{algo!r}].{key} non-finite")
        row = BaselineFinalRow(
            algorithm=algo,
            label=label,
            winning_rate=float(stats["rate"]["mean"]),
            winning_rate_ci_half=float(stats["rate"]["ci_half"]),
            mean_total_score=float(stats["score"]["mean"]),
            mean_total_score_ci_half=float(stats["score"]["ci_half"]),
            cpu_time_s=float(stats["cpu"]["mean"]),
            cpu_time_ci_half=float(stats["cpu"]["ci_half"]),
            n_runs=int(entry.get("n_runs", BASELINE_RUNS) or BASELINE_RUNS),
        )
        final_rows.append(row)
        final_by_algorithm[algo] = row

    # final curve point vs final statistics
    final_point_checks: list[dict[str, Any]] = []
    for algo in BASELINE_METHODS:
        row = final_by_algorithm.get(algo)
        final_points = [p for p in curves[algo] if p.training_games == BASELINE_GAMES]
        if row is None or not final_points:
            continue
        point = final_points[0]
        for field_name, left, right in (
            ("winning_rate", point.winning_rate, row.winning_rate),
            ("winning_rate_ci_half", point.winning_rate_ci_half, row.winning_rate_ci_half),
            ("mean_total_score", point.mean_total_score, row.mean_total_score),
            ("mean_total_score_ci_half", point.mean_total_score_ci_half, row.mean_total_score_ci_half),
        ):
            diff = abs(float(left) - float(right))
            ok = diff <= 1e-9
            final_point_checks.append(
                {"algorithm": algo, "field": field_name, "curve": left, "final": right, "abs_diff": diff, "ok": ok}
            )
            if not ok:
                errors.append(f"{algo}: final curve point {field_name} differs from summary.algorithms by {diff}")

    # -- summary.table vs algorithms ------------------------------------------
    table = summary.get("table") or {}
    table_header = [str(item) for item in (table.get("header") or [])]
    table_rows_raw = [[str(cell) for cell in row] for row in (table.get("rows") or [])]
    header_ok = table_header == list(TABLE_HEADER_2014)
    if not header_ok:
        warnings.append(f"summary.table.header={table_header!r} differs from 2014 reproduction header")
    table_cells: list[dict[str, Any]] = []
    if len(table_rows_raw) != len(BASELINE_METHODS):
        errors.append(f"summary.table.rows has {len(table_rows_raw)} rows, expected {len(BASELINE_METHODS)}")
    for idx, algo in enumerate(BASELINE_METHODS):
        row = final_by_algorithm.get(algo)
        if row is None or idx >= len(table_rows_raw):
            continue
        raw = table_rows_raw[idx]
        if len(raw) != 4:
            errors.append(f"summary.table.rows[{idx}] has {len(raw)} cells, expected 4")
            continue
        expected_label = row.label
        if raw[0].strip() != expected_label:
            errors.append(f"summary.table.rows[{idx}][0]={raw[0]!r} != {expected_label!r}")
        generated = [
            expected_label,
            baseline_plain_pm(row.winning_rate, row.winning_rate_ci_half, "rate"),
            baseline_plain_pm(row.mean_total_score, row.mean_total_score_ci_half, "score"),
            baseline_plain_pm(row.cpu_time_s, row.cpu_time_ci_half, "cpu"),
        ]
        for col, (metric_name, kind, _key) in enumerate(METRIC_KEYS, start=1):
            actual = raw[col].strip()
            expected = generated[col]
            decimals = 4 if kind == "rate" else 1
            rounding_tol = 0.5 * (10.0 ** (-decimals)) + 1e-9
            try:
                actual_mean, actual_half = _parse_plain_pm(actual)
                stat = algorithms[algo][_key]
                numeric_ok = (
                    abs(actual_mean - float(stat["mean"])) <= rounding_tol
                    and abs(actual_half - float(stat["ci_half"])) <= rounding_tol
                )
            except (ValueError, KeyError, TypeError):
                numeric_ok = False
                actual_mean = actual_half = None
            string_ok = _norm_ws(actual) == _norm_ws(expected)
            ok = string_ok and numeric_ok
            table_cells.append(
                {
                    "algorithm": algo,
                    "metric": metric_name,
                    "raw": actual,
                    "expected_from_algorithms": expected,
                    "string_match": string_ok,
                    "numeric_match": numeric_ok,
                    "ok": ok,
                }
            )
            if not ok:
                errors.append(
                    f"summary.table[{algo}][{metric_name}]={actual!r}, expected {expected!r}"
                )
    table_ok = bool(table_cells) and all(cell["ok"] for cell in table_cells) and header_ok

    # -- reproduce.tex Table II vs summary -----------------------------------
    tex_cells: list[dict[str, Any]] = []
    tex_header: list[str] = []
    try:
        parsed_tex = _parse_reproduce_table_ii(tex_text)
        tex_header = parsed_tex["header"]
        tex_rows = parsed_tex["rows"]
        header_ok_tex = [_norm_ws(cell) for cell in tex_header] == [_norm_ws(cell) for cell in TABLE_HEADER_2014]
        if not header_ok_tex:
            errors.append(f"reproduce.tex Table II header {tex_header!r} != {list(TABLE_HEADER_2014)!r}")
        if len(tex_rows) != len(BASELINE_METHODS):
            errors.append(f"reproduce.tex Table II has {len(tex_rows)} data rows, expected {len(BASELINE_METHODS)}")
        for idx, algo in enumerate(BASELINE_METHODS):
            row = final_by_algorithm.get(algo)
            if row is None or idx >= len(tex_rows):
                continue
            cells = tex_rows[idx]
            if len(cells) != 4:
                errors.append(f"reproduce.tex Table II row {idx} has {len(cells)} cells, expected 4")
                continue
            label_ok = _norm_ws(cells[0]) == _norm_ws(row.label)
            if not label_ok:
                errors.append(f"reproduce.tex Table II row {idx} label {cells[0]!r} != {row.label!r}")
            else:
                tex_cells.append(
                    {"algorithm": algo, "metric": "label", "tex": cells[0], "expected": row.label, "ok": True}
                )
            expected_cells = [
                baseline_pm_cell(row.winning_rate, row.winning_rate_ci_half, "rate"),
                baseline_pm_cell(row.mean_total_score, row.mean_total_score_ci_half, "score"),
                baseline_pm_cell(row.cpu_time_s, row.cpu_time_ci_half, "cpu"),
            ]
            for col, (metric_name, kind, _key) in enumerate(METRIC_KEYS, start=1):
                actual = cells[col].strip()
                expected = expected_cells[col - 1]
                string_ok = _norm_ws(actual) == _norm_ws(expected)
                try:
                    actual_mean, actual_half = _parse_tex_math_cell(actual)
                    expected_mean, expected_half = _parse_tex_math_cell(expected)
                    numeric_ok = abs(actual_mean - expected_mean) <= 1e-12 and abs(actual_half - expected_half) <= 1e-12
                except ValueError:
                    numeric_ok = False
                    actual_mean = actual_half = None
                ok = string_ok and numeric_ok
                tex_cells.append(
                    {
                        "algorithm": algo,
                        "metric": metric_name,
                        "tex": actual,
                        "expected_from_summary": expected,
                        "string_match": string_ok,
                        "numeric_match": numeric_ok,
                        "ok": ok,
                    }
                )
                if not ok:
                    errors.append(
                        f"reproduce.tex Table II [{algo}][{metric_name}]={actual!r}, expected {expected!r}"
                    )
        tex_ok = bool(tex_cells) and all(cell["ok"] for cell in tex_cells) and header_ok_tex and not any(
            "reproduce.tex Table II" in msg for msg in errors
        )
    except ValueError as exc:
        errors.append(str(exc))
        tex_ok = False
        header_ok_tex = False

    # -- environment facts from reproduce.tex ---------------------------------
    environment = _parse_baseline_environment(tex_text)
    environment["evaluation_seed_note"] = (
        "2014 复现以单个 RNG seed 顺序生成 1,000 局（未保存逐局 seed 列表），"
        "无法做 paired common-seed 比较"
    )
    if not environment.get("verified_from_tex"):
        warnings.append("baseline CPU / software facts could not be parsed verbatim from reproduce.tex")

    # -- source hashes / audit snapshot --------------------------------------
    root = Path(project_root)
    source_records = {
        "summary": file_record(summary_path, root=root),
        "learning_curves": file_record(curves_path, root=root),
        "reproduce_tex": file_record(tex_path, root=root),
    }
    audit_block: dict[str, Any] = {"available": False, "checked": 0, "unchanged": 0}
    if audit_hashes_path is not None and Path(audit_hashes_path).exists():
        try:
            audit = read_json(audit_hashes_path)
            if isinstance(audit, dict):
                checked = 0
                unchanged = 0
                mismatched: list[str] = []
                baseline_repro_dir = root / "outputs" / "reports" / "reproduce"
                for key, expected_hash in audit.items():
                    key_posix = str(key).replace("\\", "/")
                    if not key_posix.startswith("outputs/reports/reproduce/"):
                        continue
                    candidate = root / key_posix
                    if not candidate.exists():
                        continue
                    checked += 1
                    if sha256_file(candidate) == expected_hash:
                        unchanged += 1
                    else:
                        mismatched.append(key_posix)
                audit_block = {
                    "available": True,
                    "audit_file": relpath(audit_hashes_path, root),
                    "checked": checked,
                    "unchanged": unchanged,
                    "mismatched": mismatched,
                    "reproduce_tex_matches_audit": (
                        str(source_records["reproduce_tex"]["sha256"]) == audit.get("outputs/reports/reproduce/reproduce.tex")
                        if audit.get("outputs/reports/reproduce/reproduce.tex")
                        else None
                    ),
                    "ok": checked > 0 and checked == unchanged,
                }
                if checked and checked != unchanged:
                    warnings.append(
                        "reproduce directory files differ from the pre-task audit snapshot: "
                        + ", ".join(mismatched)
                    )
        except Exception as exc:  # noqa: BLE001 - audit is informational only
            warnings.append(f"could not read baseline audit hash snapshot: {exc}")

    # -- aggregate cross-check -------------------------------------------------
    checks: list[dict[str, Any]] = []
    for item in protocol_checks:
        checks.append({"name": f"protocol.{item['field']}", "ok": bool(item["ok"]), "detail": item})
    for key, diff in curves_max_diff.items():
        checks.append({"name": f"curves_csv_vs_summary.{key}", "ok": diff <= 1e-9, "detail": {"max_abs_diff": diff}})
    for item in final_point_checks:
        checks.append({"name": f"final_curve_vs_algorithms.{item['algorithm']}.{item['field']}", "ok": bool(item["ok"]), "detail": item})
    for item in table_cells:
        checks.append({"name": f"summary_table.{item['algorithm']}.{item['metric']}", "ok": bool(item["ok"]), "detail": item})
    for item in tex_cells:
        checks.append({"name": f"reproduce_tex.{item['algorithm']}.{item['metric']}", "ok": bool(item["ok"]), "detail": item})

    mismatches = [check for check in checks if not check["ok"]]
    checked_fields = len(checks)
    passed_fields = checked_fields - len(mismatches)
    critical_ok = (
        not errors
        and not mismatches
        and header_ok
        and bool(tex_ok)
        and table_ok
        and curves_ok
        and len(final_rows) == len(BASELINE_METHODS)
    )
    crosscheck: dict[str, Any] = {
        "ok": bool(critical_ok),
        "checks_total": checked_fields,
        "checks_passed": passed_fields,
        "mismatches": mismatches[:50],
        "errors": errors,
        "warnings": warnings,
        "protocol_checks": protocol_checks,
        "table_vs_algorithms": {
            "ok": bool(table_ok),
            "cells_checked": len(table_cells),
            "cells_passed": sum(1 for cell in table_cells if cell["ok"]),
            "cells": table_cells,
            "header_ok": header_ok,
            "raw_header": table_header,
        },
        "reproduce_tex_vs_summary": {
            "ok": bool(tex_ok),
            "cells_checked": len(tex_cells),
            "cells_passed": sum(1 for cell in tex_cells if cell["ok"]),
            "cells": tex_cells,
            "header": tex_header,
            "header_ok": bool(header_ok_tex),
        },
        "learning_curves_csv_vs_summary": {
            "ok": bool(curves_ok),
            "rows_compared": len(csv_keyed),
            "fields": curve_fields_to_compare,
            "max_abs_diff": curves_max_diff,
            "mismatches": curves_mismatches[:20],
        },
        "final_curve_point_vs_algorithms": {
            "ok": all(item["ok"] for item in final_point_checks) and bool(final_point_checks),
            "checks": final_point_checks,
        },
        "audit_hashes": audit_block,
        "source_hashes": source_records,
        "baseline_environment": environment,
    }

    data = BaselineData(
        baseline_log_dir=log_dir,
        summary_path=summary_path,
        curves_path=curves_path,
        reproduce_tex_path=tex_path,
        protocol=protocol,
        curves=curves,
        final_rows=final_rows,
        final_by_algorithm=final_by_algorithm,
        table_header=table_header,
        table_rows_raw=table_rows_raw,
        environment=environment,
        crosscheck=crosscheck,
        source_records=source_records,
        summary=summary,
    )
    if not critical_ok and strict:
        detail = "; ".join(errors[:6]) if errors else f"{len(mismatches)} cross-check mismatches"
        raise BaselineValidationError(
            f"2014 baseline validation failed ({detail}). See cross-check detail in the loader result."
        )
    return data


def write_baseline_crosscheck(data: BaselineData, path: str | Path) -> Path:
    """Persist the baseline cross-check evidence as JSON."""
    payload = {
        "generated_by": "src.deep_rl.reporting.baseline",
        "ok": data.ok,
        "baseline_log_dir": str(data.baseline_log_dir),
        "reproduce_tex": str(data.reproduce_tex_path),
        "source_hashes": data.source_records,
        "environment": data.environment,
        "protocol": data.protocol,
        **{key: value for key, value in data.crosscheck.items() if key != "source_hashes"},
    }
    return write_json(path, payload)


__all__ = [
    "CURVE_FIELDS",
    "TABLE_HEADER_2014",
    "BaselineValidationError",
    "BaselineCurvePoint",
    "BaselineFinalRow",
    "BaselineData",
    "load_baseline",
    "write_baseline_crosscheck",
]
