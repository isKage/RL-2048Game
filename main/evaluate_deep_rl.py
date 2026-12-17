#!/usr/bin/env python3
"""Validate final Deep RL results and build the new-method report.

What this script does (read-only with respect to training logs and checkpoints):

1. loads ``outputs/logs/deep-rl/<method>/{training_progress.csv,
   evaluation_episodes.csv, run_summary.json, config_resolved.yaml}`` for the
   requested new method(s);
2. re-computes every checkpoint's evaluation metrics from the episode-level
   records (Wilson interval for winning rate; percentile bootstrap with 10,000
   resamples and fixed seed 20261216 for average total score) and compares them
   with the logged values, the final ``run_summary.final_metrics`` and the
   fixed protocol values;
3. writes the derived ``final_evaluation.json`` for each method and the
   flattened curve CSV / manifest under ``outputs/logs/deep-rl/report/``;
4. renders the standalone learning-curve figures
   ``outputs/figures/deep-rl/<method>_curve.{png,pdf}``;
5. renders ``outputs/reports/deep-rl/deep_rl.tex`` (figures copied to
   ``outputs/reports/deep-rl/figures/``) and compiles ``deep_rl.pdf`` with
   Tectonic;
6. runs output self-checks (numbers present in the .tex, figures/PDF exist,
   CSV row counts, validation flags).

Examples
--------
::

    python main/evaluate_deep_rl.py --all
    python main/evaluate_deep_rl.py --method fc_cnn_td_afterstate
    python main/evaluate_deep_rl.py --all --skip-pdf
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
from src.deep_rl.reporting.paths import METHODS  # noqa: E402
from src.deep_rl.reporting.report_deep import run_evaluate  # noqa: E402
from src.deep_rl.reporting.selfcheck import ReportingSelfCheckError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the two new Deep RL methods' final results, write final_evaluation.json, "
            "learning-curve figures and the deep_rl.tex/.pdf report."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--all",
        action="store_true",
        help="process both new methods (fc_cnn_td_afterstate, fc_cnn_double_dqn)",
    )
    group.add_argument(
        "--method",
        action="append",
        choices=list(METHODS),
        metavar="METHOD",
        help="process only this method (repeatable): " + ", ".join(METHODS),
    )
    parser.add_argument(
        "--project-root",
        default=str(PROJECT_ROOT),
        help="project root used to resolve relative paths / provenance (default: repository root)",
    )
    parser.add_argument("--log-root", default=None, help="root of the deep-rl logs (default: <project-root>/outputs/logs/deep-rl)")
    parser.add_argument("--figure-dir", default=None, help="output figure directory (default: <project-root>/outputs/figures/deep-rl)")
    parser.add_argument("--report-dir", default=None, help="report directory (default: <project-root>/outputs/reports/deep-rl)")
    parser.add_argument("--data-dir", default=None, help="derived data directory (default: <log-root>/report)")
    parser.add_argument("--skip-pdf", action="store_true", help="write the .tex report but do not invoke Tectonic")
    parser.add_argument(
        "--audit-final-only",
        action="store_true",
        help="recompute/compare only the final checkpoint (default: audit all 51 checkpoints)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    methods = list(METHODS) if args.all else list(dict.fromkeys(args.method or []))
    root = Path(args.project_root).resolve()
    log_root = Path(args.log_root) if args.log_root else root / "outputs" / "logs" / "deep-rl"
    figure_dir = Path(args.figure_dir) if args.figure_dir else root / "outputs" / "figures" / "deep-rl"
    report_dir = Path(args.report_dir) if args.report_dir else root / "outputs" / "reports" / "deep-rl"
    data_dir = Path(args.data_dir) if args.data_dir else log_root / "report"

    print("=" * 78)
    print("Deep RL evaluation / new-method report")
    print(f"  methods     : {', '.join(methods)}")
    print(f"  log root    : {log_root}")
    print(f"  report dir  : {report_dir}")
    print(f"  figure dir  : {figure_dir}")
    print(f"  compile PDF : {not args.skip_pdf}")
    print("=" * 78)
    try:
        result = run_evaluate(
            methods,
            log_root=log_root,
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

    print("\nFinal evaluation summary (evaluation-game-level 95% CI; n_train_runs=1):")
    for data in result["methods"]:
        fm = data.final_metrics
        print(
            f"  {data.label:<22s} win={fm['winning_rate']:.4f} [{fm['winning_rate_ci_low']:.4f}, {fm['winning_rate_ci_high']:.4f}]  "
            f"score={fm['mean_total_score']:.1f} [{fm['mean_total_score_ci_low']:.1f}, {fm['mean_total_score_ci_high']:.1f}]  "
            f"max_tile={fm['max_tile']}  games={data.final_point.training_games}"
            f"{' (early-stopped, planned ' + str(data.planned_training_games) + ')' if data.early_stopped else ''}  "
            f"cpu={data.timing.get('training_cpu_time_s')}s  wall={data.timing.get('training_wall_time_s')}s"
        )
    print(f"\nReport : {result['tex_path']}" + (f"\nPDF    : {result['pdf_path']}" if result.get("pdf_path") else ""))
    print(f"Data   : {result['curves_csv']}")
    print(f"Manifest: {result['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
