#!/usr/bin/env python3
"""Build the five-method comparison figures + full report.

The 2014 baseline is **never re-trained or modified**: this script only reads
``outputs/logs/reproduce/training/learning_curves.csv``,
``outputs/logs/reproduce/training/summary.json`` and
``outputs/reports/reproduce/reproduce.tex`` (the latter is cross-checked
against the summary), loads the two new methods' logs, validates/recomputes
their evaluation-game-level CIs, and writes:

* ``outputs/logs/deep-rl/report/merged_curves.csv`` + ``merged_final_table.csv``
  + ``baseline_crosscheck.json`` + ``comparison_manifest.json``;
* ``outputs/figures/deep-rl/winning_rate_vs_training_games.{png,pdf}`` and
  ``mean_total_score_vs_training_games.{png,pdf}`` (5 series each, fixed
  legend names/colours/line styles);
* ``outputs/reports/full/deep_rl_comparison.tex`` + ``.pdf`` (figures copied
  to ``outputs/reports/full/figures/``).

Examples
--------
::

    python main/compare_deep_rl.py --include-existing-2014
    python main/compare_deep_rl.py --include-existing-2014 --skip-pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.baseline import BaselineValidationError  # noqa: E402
from src.deep_rl.reporting.latex import LatexCompileError  # noqa: E402
from src.deep_rl.reporting.new_methods import NewMethodValidationError  # noqa: E402
from src.deep_rl.reporting.report_compare import run_compare  # noqa: E402
from src.deep_rl.reporting.selfcheck import ReportingSelfCheckError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render the five-method comparison figures/CSV and the full report. "
            "The 2014 baseline is read-only and never re-trained."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--include-existing-2014",
        action="store_true",
        help="include the frozen 2014 reproduction (3 methods) next to the two new methods",
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT), help="project root (default: repository root)")
    parser.add_argument("--log-root", default=None, help="deep-rl log root (default: <project-root>/outputs/logs/deep-rl)")
    parser.add_argument(
        "--baseline-log-dir",
        default=None,
        help="2014 baseline log directory (default: <project-root>/outputs/logs/reproduce/training)",
    )
    parser.add_argument(
        "--reproduce-tex",
        default=None,
        help="frozen 2014 report used for the Table II cross-check (default: <project-root>/outputs/reports/reproduce/reproduce.tex)",
    )
    parser.add_argument("--figure-dir", default=None, help="figure output directory (default: <project-root>/outputs/figures/deep-rl)")
    parser.add_argument("--report-dir", default=None, help="full report directory (default: <project-root>/outputs/reports/full)")
    parser.add_argument("--data-dir", default=None, help="derived CSV/JSON directory (default: <log-root>/report)")
    parser.add_argument("--skip-pdf", action="store_true", help="write the .tex report but do not invoke Tectonic")
    parser.add_argument(
        "--audit-final-only",
        action="store_true",
        help="recompute/compare only the final new-method checkpoint (default: audit all 51)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.project_root).resolve()
    log_root = Path(args.log_root) if args.log_root else root / "outputs" / "logs" / "deep-rl"
    baseline_dir = Path(args.baseline_log_dir) if args.baseline_log_dir else root / "outputs" / "logs" / "training"
    reproduce_tex = (
        Path(args.reproduce_tex) if args.reproduce_tex else root / "outputs" / "reports" / "reproduce" / "reproduce.tex"
    )
    figure_dir = Path(args.figure_dir) if args.figure_dir else root / "outputs" / "figures" / "deep-rl"
    report_dir = Path(args.report_dir) if args.report_dir else root / "outputs" / "reports" / "full"
    data_dir = Path(args.data_dir) if args.data_dir else log_root / "report"

    print("=" * 78)
    print("Deep RL comparison (2014 baseline + two new methods)")
    print(f"  include 2014 : {args.include_existing_2014} (read-only; baseline is never re-trained)")
    if args.include_existing_2014:
        print(f"  baseline logs: {baseline_dir}")
        print(f"  reproduce.tex: {reproduce_tex}")
    print(f"  deep-rl logs : {log_root}")
    print(f"  report dir   : {report_dir}")
    print(f"  figure dir   : {figure_dir}")
    print(f"  compile PDF  : {not args.skip_pdf}")
    print("=" * 78)
    try:
        result = run_compare(
            include_existing_2014=bool(args.include_existing_2014),
            log_root=log_root,
            baseline_log_dir=baseline_dir,
            reproduce_tex=reproduce_tex,
            figure_dir=figure_dir,
            report_dir=report_dir,
            data_dir=data_dir,
            project_root=root,
            compile_pdf=not args.skip_pdf,
            audit_all=not args.audit_final_only,
            quiet=args.quiet,
        )
    except (NewMethodValidationError, BaselineValidationError, LatexCompileError, ReportingSelfCheckError) as exc:
        print(f"\n[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    baseline = result.get("baseline")
    if baseline is not None:
        print("\n2014 baseline (30-run mean ± 95% CI half-width):")
        for row in baseline.final_rows:
            print(
                f"  {row.label:<14s} win={row.winning_rate:.4f} +/- {row.winning_rate_ci_half:.4f}  "
                f"score={row.mean_total_score:.1f} +/- {row.mean_total_score_ci_half:.1f}  "
                f"cpu={row.cpu_time_s:.1f} +/- {row.cpu_time_ci_half:.1f} s"
            )
    print("\nNew methods (1 training run; evaluation-game-level 95% CI):")
    for data in result["methods"]:
        fm = data.final_metrics
        print(
            f"  {data.label:<22s} win={fm['winning_rate']:.4f} [{fm['winning_rate_ci_low']:.4f}, {fm['winning_rate_ci_high']:.4f}]  "
            f"score={fm['mean_total_score']:.1f} [{fm['mean_total_score_ci_low']:.1f}, {fm['mean_total_score_ci_high']:.1f}]  "
            f"games={data.final_point.training_games}"
            f"{'†early-stop' if data.early_stopped else ''}  "
            f"cpu={data.timing.get('training_cpu_time_s')}s  wall={data.timing.get('training_wall_time_s')}s"
        )
    print(f"\nMerged CSV: {result['merged_csv']} ({result['manifest']['merged_curves_rows']} rows)")
    print(f"Report    : {result['tex_path']}" + (f"\nPDF       : {result['pdf_path']}" if result.get("pdf_path") else ""))
    print(f"Manifest  : {result['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
