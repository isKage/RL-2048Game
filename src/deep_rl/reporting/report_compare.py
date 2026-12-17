"""Build the five-method comparison report and the two merged figures.

Runner: ``main/compare_deep_rl.py --include-existing-2014``.  The 2014 baseline
is read-only; the two new methods are read from their logs and re-validated.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.baseline import (  # noqa: E402
    BaselineData,
    load_baseline,
    write_baseline_crosscheck,
)
from src.deep_rl.reporting.formatting import (  # noqa: E402
    format_cpu_value,
    int_math,
    math_num,
    num_math,
    short_hash,
    signed_math,
    tex_escape,
)
from src.deep_rl.reporting.io_utils import (  # noqa: E402
    ensure_dir,
    now_iso,
    write_csv,
    write_json,
)
from src.deep_rl.reporting.latex import (  # noqa: E402
    compile_tex,
    copy_figure_pdfs,
    write_tex,
)
from src.deep_rl.reporting.new_methods import (  # noqa: E402
    MethodData,
    format_device_short,
    load_method_data,
)
from src.deep_rl.reporting.paths import (  # noqa: E402
    BASELINE_METHODS,
    DEFAULT_BASELINE_LOG_DIR,
    DEFAULT_FIGURE_DIR,
    DEFAULT_FULL_REPORT_DIR,
    DEFAULT_LOG_ROOT,
    DEFAULT_REPRODUCE_TEX,
    METHODS,
    PROJECT_ROOT as ROOT,
    SERIES_ORDER,
    SERIES_STYLE,
    relpath,
)
from src.deep_rl.reporting.plots import plot_merged_curves  # noqa: E402
from src.deep_rl.reporting.report_deep import (  # noqa: E402
    PREAMBLE,
    REFERENCES,
    REPORT_DATE,
    _baseline_curve_clause,
    _curve_discussion,
    _early_stop_paragraph,
    _first_reach,
    _hardware_sentence,
    _nearest,
    post_hoc_best_paragraph,
    _resume_disclosure_paragraph,
    _saturation_resume_sentence,
    _timing_paragraph,
    _x_k,
)
from src.deep_rl.reporting.selfcheck import (  # noqa: E402
    check,
    check_file,
    check_min_count,
    check_tex_contains,
    check_tex_includes,
    check_tex_no_unresolved_placeholders,
    finalize,
    summarize,
)
from src.deep_rl.reporting.tables import (  # noqa: E402
    five_method_results_table,
    hyperparameter_table,
    new_method_timing_table,
    post_hoc_best_table,
    protocol_comparison_table,
    training_budget_table,
)

MERGED_FIELDS: tuple[str, ...] = (
    "source",
    "method",
    "label",
    "training_games",
    "winning_rate",
    "winning_rate_ci_low",
    "winning_rate_ci_high",
    "winning_rate_ci_half",
    "mean_total_score",
    "score",
    "mean_total_score_ci_low",
    "mean_total_score_ci_high",
    "mean_total_score_ci_half",
    "n_train_runs",
    "planned_training_games",
    "early_stopped",
    "eval_games",
    "ci_scope",
    "ci_method",
    "checkpoint_note",
    "source_file",
)

FINAL_TABLE_FIELDS: tuple[str, ...] = (
    "source",
    "method",
    "label",
    "winning_rate",
    "winning_rate_ci_low",
    "winning_rate_ci_high",
    "winning_rate_ci_half",
    "mean_total_score",
    "mean_total_score_ci_low",
    "mean_total_score_ci_high",
    "mean_total_score_ci_half",
    "cpu_time_s",
    "cpu_time_ci_half",
    "n_train_runs",
    "planned_training_games",
    "early_stopped",
    "status",
    "eval_games",
    "ci_scope",
    "ci_method",
    "timing_note",
    "device",
)


# ---------------------------------------------------------------------------
# Merged CSV rows
# ---------------------------------------------------------------------------
def build_merged_rows(
    baseline: BaselineData | None, methods: Sequence[MethodData]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(merged_curve_rows, merged_final_rows)`` in fixed series order."""
    by_method = {data.method: data for data in methods}
    curve_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []
    root = methods[0].project_root if methods else ROOT

    if baseline is not None:
        for algo in BASELINE_METHODS:
            style = SERIES_STYLE[algo]
            for point in baseline.curves[algo]:
                curve_rows.append(
                    {
                        "source": "baseline_2014",
                        "method": algo,
                        "label": style["label"],
                        "training_games": point.training_games,
                        "winning_rate": point.winning_rate,
                        "winning_rate_ci_low": point.winning_rate_ci_low,
                        "winning_rate_ci_high": point.winning_rate_ci_high,
                        "winning_rate_ci_half": point.winning_rate_ci_half,
                        "mean_total_score": point.mean_total_score,
                        "score": point.mean_total_score,
                        "mean_total_score_ci_low": point.mean_total_score_ci_low,
                        "mean_total_score_ci_high": point.mean_total_score_ci_high,
                        "mean_total_score_ci_half": point.mean_total_score_ci_half,
                        "n_train_runs": point.n_runs,
                        "planned_training_games": 500000,
                        "early_stopped": False,
                        "eval_games": point.eval_games,
                        "ci_scope": (
                            "30-training-run mean ± 95% t-CI half-width "
                            "(evaluation games per run: 200 at intermediate points, 1,000 at 500k)"
                        ),
                        "ci_method": "t_{0.975,29} * s / sqrt(30) over 30 independent training runs",
                        "checkpoint_note": (
                            "final 500k point: 1,000 eval games/run"
                            if point.training_games == 500000
                            else "intermediate point: 200 eval games/run"
                        ),
                        "source_file": relpath(baseline.curves_path, root),
                    }
                )
            row = baseline.final_row(algo)
            final_rows.append(
                {
                    "source": "baseline_2014",
                    "method": algo,
                    "label": row.label,
                    "winning_rate": row.winning_rate,
                    "winning_rate_ci_low": max(0.0, row.winning_rate - row.winning_rate_ci_half),
                    "winning_rate_ci_high": min(1.0, row.winning_rate + row.winning_rate_ci_half),
                    "winning_rate_ci_half": row.winning_rate_ci_half,
                    "mean_total_score": row.mean_total_score,
                    "mean_total_score_ci_low": max(0.0, row.mean_total_score - row.mean_total_score_ci_half),
                    "mean_total_score_ci_high": row.mean_total_score + row.mean_total_score_ci_half,
                    "mean_total_score_ci_half": row.mean_total_score_ci_half,
                    "cpu_time_s": row.cpu_time_s,
                    "cpu_time_ci_half": row.cpu_time_ci_half,
                    "n_train_runs": row.n_runs,
                    "planned_training_games": 500000,
                    "early_stopped": False,
                    "status": "completed",
                    "eval_games": 1000,
                    "ci_scope": "30-training-run mean ± 95% t-CI half-width (training-run-level)",
                    "ci_method": "t_{0.975,29} * s / sqrt(30) over 30 independent training runs",
                    "timing_note": "pure training CPU time (Numba CPU); 30-run mean ± 95% CI half-width; evaluation excluded",
                    "device": "CPU only",
                }
            )

    for method in METHODS:
        data = by_method.get(method)
        if data is None:
            continue
        style = SERIES_STYLE[method]
        for point in data.points:
            win_low = point.winning_rate_ci_low
            win_high = point.winning_rate_ci_high
            score_low = point.mean_total_score_ci_low
            score_high = point.mean_total_score_ci_high
            curve_rows.append(
                {
                    "source": "deep_rl_new",
                    "method": method,
                    "label": style["label"],
                    "training_games": point.training_games,
                    "winning_rate": point.winning_rate,
                    "winning_rate_ci_low": win_low,
                    "winning_rate_ci_high": win_high,
                    "winning_rate_ci_half": (
                        (win_high - win_low) / 2.0
                        if win_low is not None and win_high is not None
                        else None
                    ),
                    "mean_total_score": point.mean_total_score,
                    "score": point.mean_total_score,
                    "mean_total_score_ci_low": score_low,
                    "mean_total_score_ci_high": score_high,
                    "mean_total_score_ci_half": (
                        (score_high - score_low) / 2.0
                        if score_low is not None and score_high is not None
                        else None
                    ),
                    "n_train_runs": 1,
                    "planned_training_games": int(data.planned_training_games),
                    "early_stopped": bool(data.early_stopped),
                    "eval_games": point.eval_games,
                    "ci_scope": "evaluation-game-level 95% CI over 1,000 evaluation games; one training run (not cross-run)",
                    "ci_method": (
                        "winning_rate: Wilson score interval; mean_total_score: percentile bootstrap, "
                        f"{data.ci_settings['bootstrap_resamples']} resamples, fixed seed "
                        f"{data.ci_settings['bootstrap_seed']}, confidence {data.ci_settings['confidence_level']}"
                    ),
                    "checkpoint_note": (
                        f"final checkpoint ({int(data.final_point.training_games)})"
                        if point.training_games == data.final_point.training_games
                        else "curve checkpoint"
                    ),
                    "source_file": relpath(data.log_dir / "training_progress.csv", root),
                }
            )
        fm = data.final_metrics
        t = data.timing
        final_rows.append(
            {
                "source": "deep_rl_new",
                "method": method,
                "label": data.label,
                "winning_rate": fm["winning_rate"],
                "winning_rate_ci_low": fm["winning_rate_ci_low"],
                "winning_rate_ci_high": fm["winning_rate_ci_high"],
                "winning_rate_ci_half": (fm["winning_rate_ci_high"] - fm["winning_rate_ci_low"]) / 2.0,
                "mean_total_score": fm["mean_total_score"],
                "mean_total_score_ci_low": fm["mean_total_score_ci_low"],
                "mean_total_score_ci_high": fm["mean_total_score_ci_high"],
                "mean_total_score_ci_half": (
                    fm["mean_total_score_ci_high"] - fm["mean_total_score_ci_low"]
                )
                / 2.0,
                "cpu_time_s": t.get("training_cpu_time_s"),
                "cpu_time_ci_half": None,
                "n_train_runs": 1,
                "planned_training_games": int(data.planned_training_games),
                "early_stopped": bool(data.early_stopped),
                "status": "early_stopped" if data.early_stopped else "completed",
                "eval_games": int(data.final_point.eval_games),
                "ci_scope": "evaluation-game-level 95% CI over 1,000 evaluation games; one training run",
                "ci_method": (
                    "winning_rate: Wilson score interval; mean_total_score: percentile bootstrap, "
                    f"{data.ci_settings['bootstrap_resamples']} resamples, fixed seed "
                    f"{data.ci_settings['bootstrap_seed']}, confidence {data.ci_settings['confidence_level']}"
                ),
                "timing_note": (
                    "single-run training process_time (no CI; excludes GPU kernel/CUDA time; evaluation excluded); "
                    f"training wall-clock {t.get('training_wall_time_s')}; "
                    f"total wall-clock {t.get('total_wall_time_s')}; evaluation wall-clock {t.get('evaluation_wall_time_s')}"
                ),
                "device": format_device_short(data.hardware, data.config),
            }
        )
    return curve_rows, final_rows


# ---------------------------------------------------------------------------
# Narrative helpers
# ---------------------------------------------------------------------------
def _compare_extent(new_values: Sequence[float], base_values: Sequence[float]) -> str:
    if not new_values or not base_values:
        return "（无法比较）"
    if all(value < min(base_values) for value in new_values):
        return "均低于 2014 三种方法的 30-run 均值范围"
    if all(value > max(base_values) for value in new_values):
        return "均高于 2014 三种方法的 30-run 均值范围"
    if all(min(base_values) <= value <= max(base_values) for value in new_values):
        return "均落在 2014 三种方法的 30-run 均值范围内"
    return "与 2014 三种方法的 30-run 均值互有高低"


def _ranking_paragraph(baseline: BaselineData | None, methods: Sequence[MethodData]) -> str:
    rows: list[dict[str, Any]] = []
    if baseline is not None:
        for algo in baseline.algorithms():
            row = baseline.final_row(algo)
            rows.append(
                {
                    "label": row.label,
                    "win": float(row.winning_rate),
                    "score": float(row.mean_total_score),
                    "kind": "baseline",
                }
            )
    for data in methods:
        fm = data.final_metrics
        rows.append(
            {
                "label": data.label,
                "win": float(fm["winning_rate"]),
                "score": float(fm["mean_total_score"]),
                "kind": "new",
            }
        )
    win_order = sorted(rows, key=lambda item: item["win"], reverse=True)
    score_order = sorted(rows, key=lambda item: item["score"], reverse=True)
    win_text = " $>$ ".join(
        f"{tex_escape(item['label'])}（${num_math(item['win'], 'rate')}$）" for item in win_order
    )
    score_text = " $>$ ".join(
        f"{tex_escape(item['label'])}（${num_math(item['score'], 'score')}$）" for item in score_order
    )
    return (
        "按最终指标的\\textbf{点估计}排序（仅作描述，不是显著性检验；各方法区间口径见表~\\ref{tab:five-methods}）："
        f"胜率由高到低为 {win_text}；平均总分由高到低为 {score_text}。"
        "两种新方法只有 1 次训练 run，2014 三种方法为 30-run 均值；"
        "排序差异不构成统计意义上的方法优劣结论。"
    )


def _new_vs_baseline_paragraph(
    baseline: BaselineData | None, methods: Sequence[MethodData]
) -> str:
    if baseline is None:
        return "本次运行未包含 2014 基线（未指定 --include-existing-2014），无法进行新旧数值对照。"
    base_rows = [baseline.final_row(algo) for algo in baseline.algorithms()]
    base_wins = [float(row.winning_rate) for row in base_rows]
    base_scores = [float(row.mean_total_score) for row in base_rows]
    best_win = max(base_rows, key=lambda row: row.winning_rate)
    best_score = max(base_rows, key=lambda row: row.mean_total_score)
    td_after = baseline.final_row("td-afterstate") if "td-afterstate" in baseline.final_by_algorithm else None

    sentences: list[str] = []
    for data in methods:
        fm = data.final_metrics
        win = float(fm["winning_rate"])
        score = float(fm["mean_total_score"])
        n_above_w = sum(1 for value in base_wins if win > value)
        n_below_w = len(base_wins) - n_above_w
        n_above_s = sum(1 for value in base_scores if score > value)
        n_below_s = len(base_scores) - n_above_s
        label = tex_escape(data.label)
        item = (
            f"{label} 的最终胜率点估计为 ${num_math(win, 'rate')}$，"
            f"高于 {n_above_w} 个、低于 {n_below_w} 个 2014 基线方法的 30-run 均值；"
            f"平均总分为 ${num_math(score, 'score')}$，高于 {n_above_s} 个、低于 {n_below_s} 个基线均值。"
        )
        if td_after is not None:
            item += (
                f"与同属 TD-afterstate 思路的 2014 TD-Afterstate 相比，胜率差 "
                f"{signed_math(win - td_after.winning_rate, 'rate')}、平均总分差 "
                f"{signed_math(score - td_after.mean_total_score, 'score')}。"
            )
        item += (
            f"与 2014 胜率最高的 {tex_escape(best_win.label)}（"
            f"${num_math(best_win.winning_rate, 'rate')}$）相比，胜率差 "
            f"{signed_math(win - best_win.winning_rate, 'rate')}；"
            f"与 2014 平均总分最高的 {tex_escape(best_score.label)}（"
            f"${num_math(best_score.mean_total_score, 'score')}$）相比，平均总分差 "
            f"{signed_math(score - best_score.mean_total_score, 'score')}。"
        )
        sentences.append(item)

    new_wins = [float(data.final_metrics["winning_rate"]) for data in methods]
    new_scores = [float(data.final_metrics["mean_total_score"]) for data in methods]
    aggregate = (
        f"就点估计而言，本次两种新方法的最终胜率{_compare_extent(new_wins, base_wins)}，"
        f"平均总分{_compare_extent(new_scores, base_scores)}。"
    )
    caveat = (
        "以上仅为描述性数值对照，不是显著性检验：2014 的区间是 30-run 均值 $\\pm$ 95\\% CI 半宽，"
        "新方法的区间是 1 run 的 evaluation-game-level 95\\% CI（不含训练 run 方差）；"
        "二者评估 seed 未逐局配对，网络容量、优化器、探索/数据管线、训练预算与硬件/软件栈也不同。"
        "因此，即使新方法的点估计高于 2014 均值，也只如实报告该数值事实，不据此声称新方法优于 2014 方法，"
        "不声称“2048 专项最优”；反过来，若新方法不及 2014，本报告同样如实呈现，不通过替换 checkpoint、"
        "挑选 seed 或事后调参修饰结果。"
    )
    early_bits = [
        f"{tex_escape(d.label)} 只实际训练 ${int_math(d.final_point.training_games)}$ 局"
        f"（planned ${int_math(int(d.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop）"
        for d in methods
        if d.early_stopped
    ]
    if early_bits:
        caveat += (
            " 另需注意：" + "；".join(early_bits) + "，不是 500,000 局结果；"
            "其与 2014 或与 500,000 局方法之间的数值对照不能视为等训练预算对照。"
        )
    return "\n\n".join(sentences) + "\n\n" + aggregate + "\n\n" + caveat


def _cpu_ratio_text(new_cpu: float | None, ref_cpu: float, ref_name: str) -> str:
    if new_cpu is None or ref_cpu <= 0:
        return ""
    return f"与 2014 {ref_name} 的 30-run 均值 ${num_math(ref_cpu, 'cpu')}$ s 相比，比值为 ${new_cpu / ref_cpu:.2f}$"


def _time_comparison_paragraph(
    baseline: BaselineData | None, methods: Sequence[MethodData]
) -> str:
    if baseline is None:
        return "本次未包含 2014 基线，无法对照 CPU 时间。"
    base_rows = {algo: baseline.final_row(algo) for algo in baseline.algorithms()}
    base_parts = [
        f"{tex_escape(row.label)} ${num_math(row.cpu_time_s, 'cpu')} \\pm {num_math(row.cpu_time_ci_half, 'cpu')}$ s"
        for row in base_rows.values()
    ]
    text = (
        "2014 三种方法的纯训练 CPU 时间（30-run 均值 $\\pm$ 95\\% CI 半宽，读自 summary.json 并与 "
        "reproduce.tex 一致）为："
        + "，".join(base_parts)
        + "。"
    )
    parts: list[str] = []
    for data in methods:
        t = data.timing
        cpu = t.get("training_cpu_time_s")
        wall = t.get("training_wall_time_s")
        label = tex_escape(data.label)
        piece = (
            f"{label} 的训练 CPU process time 为 {format_cpu_value(cpu)} s（单 run，无 CI），"
            f"训练 wall-clock 为 {format_cpu_value(wall)} s"
        )
        if cpu is not None:
            if "td-afterstate" in base_rows:
                piece += "；" + _cpu_ratio_text(cpu, base_rows["td-afterstate"].cpu_time_s, "TD-Afterstate")
            if "td-state" in base_rows:
                piece += "；" + _cpu_ratio_text(cpu, base_rows["td-state"].cpu_time_s, "TD-State")
        if cpu is not None and wall is not None and wall > 0:
            piece += f"；wall-clock 为 CPU process time 的 ${wall / cpu:.2f}$ 倍" if cpu > 0 else ""
        parts.append(piece + "。")
    text += " ".join(parts)
    text += (
        "这些数值/比值只描述本次运行在各自实现与硬件下的资源开销：2014 为 CPU 上 NumPy/Numba 的 n-tuple 学习，"
        "新方法为 PyTorch GPU 深度学习；GPU kernel / CUDA 时间不计入 process\\_time，CPU 核数/频率、内存与软件栈均不同，"
        "且新方法只有 1 次 run、旧方法为 30-run 均值。因此 CPU time 与 wall-clock 都不能用来严格比较算法效率或声称相同算力预算。"
    )
    early_time_bits = [
        f"{tex_escape(d.label)} 只训练到 ${int_math(int(d.final_point.training_games))}$ 局"
        f"（planned ${int_math(int(d.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop）"
        for d in methods
        if d.early_stopped
    ]
    if early_time_bits:
        text += (
            " 另需注意：" + "；".join(early_time_bits)
            + "，其 CPU/wall 时间是该 early-stop run 的实际消耗，不能与 500,000 局 run 按相同训练预算直接比较。"
        )
    return text


def _threshold_paragraph(
    baseline: BaselineData | None, methods: Sequence[MethodData]
) -> str:
    parts: list[str] = []
    if baseline is not None:
        base_clauses = [_baseline_curve_clause(baseline, algo) for algo in baseline.algorithms()]
        parts.append(
            "2014 基线（30-run 均值曲线，中间点 200 局/run、末点 1,000 局/run）："
            + "；".join(base_clauses)
            + "。"
        )
    new_clauses: list[str] = []
    stop_notes: list[str] = []
    for data in methods:
        reaches: list[str] = []
        actual_games = int(data.final_point.training_games)
        for threshold in (0.5, 0.9):
            reached = _first_reach(data.points, "winning_rate", threshold)
            if reached is None:
                reaches.append(f"胜率在 ${int_math(actual_games)}$ 局内未达到 ${threshold}$")
            else:
                reaches.append(f"胜率首次达到 ${threshold}$ 位于 {_x_k(reached)}")
        new_clauses.append(f"{tex_escape(data.label)}：" + "，".join(reaches))
        if data.early_stopped:
            stop_notes.append(
                f"{tex_escape(data.label)} 曲线止于 ${int_math(actual_games)}$ 局"
                f"（planned ${int_math(int(data.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop）"
            )
    tail = ("；" + "，".join(stop_notes)) if stop_notes else ""
    parts.append("新方法（单 run 曲线，每点 1,000 局" + tail + "）：" + "；".join(new_clauses) + "。")
    return " ".join(parts)


def _evolution_paragraph(
    baseline: BaselineData | None, methods: Sequence[MethodData]
) -> str:
    items: list[str] = []
    if baseline is not None:
        for algo in baseline.algorithms():
            point = _nearest(baseline.curves[algo], 250_000)
            final = baseline.final_row(algo)
            items.append(
                f"{tex_escape(final.label)}（250$\\to$500k）胜率 ${num_math(point.winning_rate, 'rate')} \\to {num_math(final.winning_rate, 'rate')}$、"
                f"总分 ${num_math(point.mean_total_score, 'score')} \\to {num_math(final.mean_total_score, 'score')}$"
            )
    for data in methods:
        actual_games = int(data.final_point.training_games)
        start_target = 250_000 if actual_games >= 500_000 else max(0, actual_games - 50_000)
        point = _nearest(data.points, start_target)
        fm = data.final_metrics
        if point.winning_rate is None or point.mean_total_score is None:
            continue
        start_k = f"{point.training_games / 1000.0:g}"
        end_k = f"{actual_games / 1000.0:g}"
        items.append(
            f"{tex_escape(data.label)}（{start_k}$\\to${end_k}k）胜率 ${num_math(point.winning_rate, 'rate')} \\to {num_math(fm['winning_rate'], 'rate')}$、"
            f"总分 ${num_math(point.mean_total_score, 'score')} \\to {num_math(fm['mean_total_score'], 'score')}$"
        )
    return (
        "从各自参照 checkpoint 到各自最终点（胜率、平均总分；括号内为训练局数区间，单位 $\\times1000$）："
        + "；".join(items)
        + "。"
    )


def _peak_paragraph(methods: Sequence[MethodData]) -> str:
    clauses: list[str] = []
    for data in methods:
        win_points = [p for p in data.points if p.winning_rate is not None]
        if not win_points:
            continue
        best = max(win_points, key=lambda p: float(p.winning_rate))  # type: ignore[arg-type]
        final_win = float(data.final_metrics["winning_rate"])
        if int(best.training_games) == int(data.final_point.training_games):
            clauses.append(
                f"{tex_escape(data.label)} 的最终点即 {len(data.points)} 个 checkpoint 中的最高胜率点"
                f"（{math_num(final_win, 'rate')}）"
                + (
                    f"（该点为 early-stop 的 ${int_math(data.final_point.training_games)}$ 局 checkpoint，"
                    f"planned ${int_math(int(data.planned_training_games))}$）"
                    if data.early_stopped
                    else ""
                )
            )
        else:
            clauses.append(
                f"{tex_escape(data.label)} 的中途最高胜率为 {math_num(best.winning_rate, 'rate')}"
                f"（{_x_k(best.training_games)}），高于最终点的 {math_num(final_win, 'rate')}；"
                "按协议最终结果仍取 final checkpoint，未按中途最高点挑选"
            )
    if not clauses:
        return ""
    return "新方法曲线峰值与最终模型：" + "；".join(clauses) + "。"


def _baseline_provenance_paragraph(baseline: BaselineData | None) -> str:
    if baseline is None:
        return ""
    cc = baseline.crosscheck
    sr = baseline.source_records
    env = baseline.environment
    curves_cc = cc["learning_curves_csv_vs_summary"]
    tex_cc = cc["reproduce_tex_vs_summary"]
    table_cc = cc["table_vs_algorithms"]
    max_curve_diff = max(curves_cc.get("max_abs_diff", {}).values(), default=0.0)
    diff_text = "0" if max_curve_diff == 0.0 else f"{max_curve_diff:.2e}"
    audit = cc.get("audit_hashes", {})
    if audit.get("available"):
        if audit.get("ok"):
            audit_text = (
                f"任务开始前的审计快照 \\path{{{audit.get('audit_file', '')}}} 中，"
                f"\\texttt{{outputs/reports/reproduce/}} 目录下 {audit.get('checked')} 个文件的当前 SHA-256 "
                f"全部与快照一致（{audit.get('unchanged')}/{audit.get('checked')}）；reproduce.tex 未被改动。"
            )
        else:
            audit_text = (
                f"任务开始前的审计快照显示 reproduce 目录 {audit.get('unchanged')}/{audit.get('checked')} 个文件一致，"
                f"不一致项：{', '.join(audit.get('mismatched', [])) or '无'}（如实记录）。"
            )
    else:
        audit_text = "未找到或未能读取任务开始前的审计哈希快照，未做该项比对（基线文件当前 SHA-256 仍记录于本报告与 manifest）。"
    bullets = [
        f"\\item \\path{{{sr['learning_curves']['path']}}}（SHA-256 前 16 位 \\texttt{{{short_hash(sr['learning_curves']['sha256'], 16)}}}）："
        "2014 三种方法 × 20 个点的 30-run 聚合学习曲线；读自文件，未重新计算或插值。",
        f"\\item \\path{{{sr['summary']['path']}}}（SHA-256 前 16 位 \\texttt{{{short_hash(sr['summary']['sha256'], 16)}}}）："
        "30-run 最终指标（均值、95\\% CI 半宽、CPU time）、\\texttt{table.rows} 与 protocol。",
        f"\\item \\path{{{sr['reproduce_tex']['path']}}}（SHA-256 前 16 位 \\texttt{{{short_hash(sr['reproduce_tex']['sha256'], 16)}}}）："
        "已冻结的 2014 复现报告；其 Table II 作为只读交叉校验对象。",
    ]
    crosscheck_text = (
        f"\\textbf{{基线一致性校验（全部通过：{cc['checks_passed']}/{cc['checks_total']} 项）}}："
        f"reproduce.tex 的 Table II 中标签与数值共 {tex_cc['cells_passed']}/{tex_cc['cells_checked']} 个单元格与按 "
        "summary.json 的 algorithms 统计重新格式化的结果逐字符/数值一致；"
        f"summary.json 的 table.rows 与 algorithms 统计 {table_cc['cells_passed']}/{table_cc['cells_checked']} 个数值单元格一致"
        "（0.4757 / 20394.8 / 191.1 等原始舍入与格式均保留）；"
        f"learning\\_curves.csv 与 summary.learning\\_curves 对比 {curves_cc.get('rows_compared')} 行 × 8 个字段，最大绝对差为 {diff_text}；"
        "500k 末点与 algorithms 的均值/CI 半宽一致；protocol（30 runs、500,000 games、1,000 eval games、25k/200 曲线采样、"
        "alpha=0.0025、epsilon=0）一致。"
        f" {audit_text}"
    )
    return (
        "\\textbf{2014 基线来源与未重训声明。}2014 基线唯一来源是项目已保存的复现数据；"
        "本脚本只以只读方式打开这些文件，未运行任何 2014 训练或评估命令，未修改、未移动、未重写基线日志、checkpoint、图或报告。"
        "所有 2014 数值（表格、曲线、CPU time）都直接读自以下文件：\n"
        "\\begin{itemize}\n"
        + "\n".join(bullets)
        + "\n\\end{itemize}\n"
        + crosscheck_text
    )


def _hardware_compare_paragraph(
    baseline: BaselineData | None, methods: Sequence[MethodData]
) -> str:
    parts: list[str] = []
    if baseline is not None:
        env = baseline.environment
        cpu = tex_escape(env.get("cpu", "Intel Core i9-14900HX (24 cores)"))
        sw = tex_escape(env.get("software", "Python 3.11 + Numba 0.68"))
        parts.append(
            f"2014 复现：CPU-only，CPU 为 {cpu}，{sw}（原始论文为 2014 年 Java 实现；见 reproduce.tex）。"
        )
    for data in methods:
        parts.append(f"{tex_escape(data.label)}：{_hardware_sentence(data)}")
    parts.append(
        "两组实验的硬件、软件栈与实现语言均不同；本报告不假设相同硬件、相同算力预算或相同运行环境，"
        "也不将 wall-clock 或 CPU process time 直接当作算法效率比较。"
    )
    return " ".join(parts)


def _comparison_limitations(
    baseline: BaselineData | None, methods: Sequence[MethodData]
) -> str:
    items: list[str] = []
    has_early = any(d.early_stopped for d in methods)
    point_desc = "、".join(
        f"{tex_escape(d.label)} {len(d.points)} 个点（0–{int_math(int(d.points[-1].training_games))} 局）"
        for d in methods
    )
    actual_desc = "；".join(
        f"{tex_escape(d.label)} ${int_math(int(d.final_point.training_games))}$ 局"
        + (
            f"（planned ${int_math(int(d.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop，非 500,000 局结果）"
            if d.early_stopped
            else ""
        )
        for d in methods
    )
    plan_budget = (
        "计划训练预算 500,000 games（FC-CNN+Double DQN 经用户授权在 250,000 局提前停止）"
        if has_early
        else "训练预算 500,000 games"
    )
    resume_limitation = ""
    for data in methods:
        try:
            rc = int(data.run_summary.get("resume_count") or 0)
        except (TypeError, ValueError):
            rc = 0
        if rc > 0:
            resume_limitation = (
                f" {tex_escape(data.label)} 的 {rc} 次中断恢复（\\texttt{{resume\\_count}}={rc}）是同一 run 内从已保存 "
                "checkpoint 的续跑，不增加训练 run 数（\\texttt{n\\_train\\_runs} 仍为 1），也未修改 seed、超参数或训练预算；"
                "恢复记录与时间线见第~\\ref{sec:protocol-compare} 节与 \\texttt{resume\\_history}。"
            )
    items.append(
        "\\item \\textbf{2014 基线未重训且未被修改。}三种 2014 方法的数值来自已保存的 30-run 复现结果与学习曲线，"
        "本次任务没有重跑、重训或调参任何 2014 方法；其原始文件哈希、Table II 交叉校验与审计快照比对见第~\\ref{sec:data} 节。"
    )
    items.append(
        "\\item \\textbf{新方法单 run，不能给方法层面的统计结论。}两种新方法各只有 1 次训练 run；"
        "其 95\\% CI 是 evaluation-game-level 区间，只反映 1,000 局评估抽样，不含训练随机性。"
        "没有多 seed、没有跨 run SD/CI、没有消融或超参数搜索；排序与差值只是本次观测的描述。"
        + resume_limitation
    )
    if has_early:
        early_d = [d for d in methods if d.early_stopped]
        d0 = early_d[0]
        items.append(
            "\\item \\textbf{FC-CNN+Double DQN 的 early stop：不是 500,000 局结果。}"
            f"{tex_escape(d0.label)} 计划训练 ${int_math(int(d0.planned_training_games))}$ 局，"
            f"但只实际训练到 ${int_math(int(d0.final_point.training_games))}$ 局（${100.0 * d0.final_point.training_games / d0.planned_training_games:.1f}\\%$）"
            "后由用户授权提前停止（\\texttt{early\\_stop.authorized\\_by}="
            + tex_escape(str((d0.early_stop or {}).get("authorized_by", "user")))
            + "）。停止时固定配置仍未学会稳定合成 2048（见第~\\ref{sec:vs-2014} 节），属固定超参数下的负结果；"
            "训练期间未调参、未按评估分数挑选 checkpoint（\\texttt{hyperparameters\\_changed}=false、"
            "\\texttt{checkpoint\\_selected\\_by\\_score}=false），最终模型即 250,000 局 checkpoint。"
            "该结果\\textbf{不能表述为 500,000 局结果}，也不能外推为 Double DQN 或该架构在其他设置下的上限；"
            "与 TD-afterstate（500,000 局）及 2014 基线的比较须考虑训练局数不同。"
        )
    items.append(
        "\\item \\textbf{统计口径与评估协议不同，不能混用。}2014 复现为 30-run 均值 $\\pm$ 95\\% CI 半宽"
        "（$t_{0.975,29}s/\\sqrt{30}$），中间曲线点每次 200 局/run、末点 1,000 局/run；"
        f"新方法为单 run 的 evaluation-game-level Wilson/bootstrap 95\\% CI，每点 1,000 局（{point_desc}）。"
        "此外，2014 的评估由单个 RNG seed 顺序驱动（未保存逐局 seed 列表），新方法使用 base$+i$ 的 1,000 个逐局 seed；"
        "新旧评估不能逐局配对，本报告不做任何配对检验或显著性声明。"
    )
    items.append(
        "\\item \\textbf{参数跨任务来源与协议差异。}FC-CNN/Global Embedding 结构来自 [2]，TD-afterstate 与 Adam/batch1K/初始化等来自 [3]，"
        "Double DQN 目标来自 [4]，RMSprop/replay/target/$\\varepsilon$ 等稳定化设置来自 [5] 的 DQN Atari 配置并适配 2048"
        "（$\\gamma=1.0$、无 reward clipping、评估 $\\varepsilon=0$，无 PER/dueling/n-step）。"
        "这些不是 2048 专项最优参数，未做调参。为保持 2014 初始状态分布，disable restart、S-jump/jump-start 与对称增强；"
        f"{plan_budget} 远小于 [2] 的 $5\\times10^8$ actions，不能声称复现 [2] 的协议或高分结果。"
    )
    items.append(
        "\\item \\textbf{硬件、软件与模型容量不同。}2014 为 CPU-only 的 NumPy/Numba n-tuple 学习（17-tuple，860,625 权重）；"
        "新方法为 PyTorch GPU 网络（约 2.9M 参数），GPU kernel 时间不计入 process\\_time。"
        "CPU 时间、wall-clock 与训练吞吐都受实现、硬件与软件栈影响，不能作为算法效率的严格对照；"
        "本报告不制造“相同硬件/相同算力”的假象。"
    )
    items.append(
        "\\item \\textbf{不声称 2048 专项最优。}两种新方法的实际数值已如实报告：若高于 2014 点估计，仅作数值事实陈述；"
        "若低于或仅落在 2014 三种方法范围内，同样如实说明。所有方法均为 1-ply greedy、无 Expectimax/MCTS 搜索、无步数上限，"
        "目标沿用 2014 的未折扣累计分数协议（$\\gamma=1.0$、原始 merge reward、达到 2048 后继续），"
        "不等同于追求“最快达到 2048”或任何单一指标最优；最终结果取各自停止时的 final checkpoint（"
        + actual_desc
        + "），未按中途峰值择优。第~\\ref{sec:posthoc-compare} 节的 post-hoc best 仅是事后从持久化 50k 倍数 "
        "checkpoint 中按评估分数选出的参考（best.pt），不替代 final、未用于调参，也不进入任何正式表格、正式图或结论。"
    )
    return "\\begin{enumerate}\n" + "\n".join(items) + "\n\\end{enumerate}"


# ---------------------------------------------------------------------------
# LaTeX assembly
# ---------------------------------------------------------------------------
def build_comparison_tex(
    baseline: BaselineData | None,
    methods: Sequence[MethodData],
    *,
    generated_at: str = "",
    include_baseline: bool = True,
) -> str:
    """Return the full LaTeX source of the five-method comparison report."""
    methods = list(methods)
    if not methods:
        raise ValueError("build_comparison_tex requires at least one new method")
    has_baseline = baseline is not None and include_baseline
    timing_items_compare = "\n".join(
        f"\\item \\textbf{{{tex_escape(d.label)}}}：{_timing_paragraph(d)}" for d in methods
    )
    hardware_timing_items = "\n".join(
        f"\\item \\textbf{{{tex_escape(d.label)}}}：{_hardware_sentence(d)} {_timing_paragraph(d)}"
        for d in methods
    )
    validation_check_count = sum(len(d.validation.checks) for d in methods)
    baseline_check_text = (
        f"2014 基线只读交叉校验（{baseline.crosscheck['checks_passed']}/{baseline.crosscheck['checks_total']} 项通过）"
        if has_baseline and baseline is not None
        else "（本次未包含 2014 基线）"
    )
    early_any = any(d.early_stopped for d in methods)
    total_ckpts = sum(len(d.points) for d in methods)
    early_d = [d for d in methods if d.early_stopped]
    actual_games_desc = "；".join(
        f"{tex_escape(d.label)} ${int_math(int(d.final_point.training_games))}$ 局"
        + (
            f"（planned ${int_math(int(d.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop）"
            if d.early_stopped
            else ""
        )
        for d in methods
    )
    actual_games_caption = "；".join(
        f"{tex_escape(d.label)} ${int_math(int(d.final_point.training_games))}$ 局"
        + (
            f"（planned ${int_math(int(d.planned_training_games))}$；early stop，user-authorized；非 500,000 局结果）"
            if d.early_stopped
            else ""
        )
        for d in methods
    )
    points_desc = "；".join(
        f"{tex_escape(d.label)} {len(d.points)} 个（0–{int_math(int(d.points[-1].training_games))} 局"
        + ("，early stop" if d.early_stopped else "")
        + "）"
        for d in methods
    )
    early_text = "；".join(
        f"{tex_escape(d.label)} 经用户授权在 ${int_math(int(d.final_point.training_games))}$ 局提前停止"
        f"（planned ${int_math(int(d.planned_training_games))}$；$^{{\\dagger}}$ early-stopped, user-authorized；"
        "非 500,000 局结果，未调参、未按评估分数挑选 checkpoint）"
        for d in early_d
    )
    early_paragraphs_compare = "\n\n".join(
        _early_stop_paragraph(d) for d in early_d
    )
    resume_disclosure_compare = _resume_disclosure_paragraph(methods)
    resume_bits_compare: list[str] = []
    for data in methods:
        try:
            rc = int(data.run_summary.get("resume_count") or 0)
        except (TypeError, ValueError):
            rc = 0
        if rc > 0:
            resume_bits_compare.append(
                f"{tex_escape(data.label)} 在同一 run 内发生 ${rc}$ 次中断恢复"
                f"（\\texttt{{resume\\_count}}={rc}；未改 seed/超参数/预算，不构成新的训练 run）"
            )
    resume_note_compare = (
        (" " + "；".join(resume_bits_compare) + "；详见第~\\ref{sec:protocol-compare} 节。")
        if resume_bits_compare
        else ""
    )

    # tables
    five_caption = (
        "五种方法的最终结果（2014 三种方法为已保存的 30-run 复现结果，每 run 500,000 局；"
        "新方法各为 1 次训练 run 的 final checkpoint，训练局数："
        + actual_games_caption
        + "）。"
        "前三行：30-run 均值 $\\pm$ 95\\% CI 半宽；后两行：1 run 的 evaluation-game-level 95\\% CI（方括号为 [low, high]）。"
    )
    five_notes = (
        "\\textbf{格式与统计口径（不可混用）：}前三行由 \\texttt{summary.json} 的 \\texttt{algorithms} / \\texttt{table.rows} "
        "生成，数值与 \\texttt{reproduce.tex} Table II 逐单元格核对一致，保留原有均值 $\\pm$ 区间格式；"
        "其中“$\\pm$”后为 30 次独立训练 run 均值的 95\\% CI 半宽（$t_{0.975,29}s/\\sqrt{30}$），CPU time 原样为 30-run 均值 $\\pm$ 95\\% CI 半宽。"
        "后两行为新方法单次训练 run 的最终评估：胜率用 Wilson 区间、平均总分用 10,000 次 percentile bootstrap（固定 seed 20261216），"
        "均为 evaluation-game-level 95\\% CI，仅刻画 1,000 局评估抽样，不含训练 run 方差；CPU time 为单 run 的 process\\_time（无 CI，GPU kernel 时间不计入）。"
        "训练 games：2014 每 run 500\\,000 局（30 runs）；新方法 "
        + actual_games_desc
        + "；evaluation games=1\\,000；新方法 training runs=1（旧方法 30 runs）；"
        "CI over 1,000 evaluation games; one training run。"
        "两种区间的方差来源、评估样本方案与训练次数不同，不能混为同一统计量，也不能据此做显著性判断。"
        + (
            " $^{\\dagger}$ " + early_text + "。"
            if early_any
            else ""
        )
        + resume_note_compare
    )
    five_table = five_method_results_table(
        baseline if has_baseline else None,
        methods,
        caption=five_caption,
        label="tab:five-methods",
        notes=five_notes,
    )

    protocol_caption = (
        "2014 复现与新方法的协议、统计口径、计时与硬件/软件对照。该表是解读表~\\ref{tab:five-methods} 与两张合并图的前提。"
    )
    protocol_notes = (
        "2014 列所有细节读自 \\texttt{summary.json} 的 \\texttt{protocol}、\\texttt{learning\\_curves.csv} 与 "
        "\\texttt{reproduce.tex}；新方法列读自各自 \\texttt{run\\_summary.json}、\\texttt{config\\_resolved.yaml} 与验证结果。"
        "“区间口径”是两种方法结果不可直接比较的核心原因；评估 seed 机制不同使新旧评估不能逐局配对，所有跨方法数值对照仅为描述性。"
    )
    protocol_table = protocol_comparison_table(
        baseline if has_baseline else None,
        methods,
        caption=protocol_caption,
        label="tab:protocol",
        notes=protocol_notes,
    )

    budget_notes = (
        "planned games 为配置中的计划预算；actual games 为各方法 \\texttt{training\\_progress.csv} 末行的 "
        "\\texttt{training\\_games}。2014 列为已保存的 30-run 复现结果（每 run 500,000 局，未重训）。"
        + ((" $^{\\dagger}$ " + early_text + "。") if early_any else " 两新方法均完成 500,000 局。")
        + " 训练预算不含 evaluation games。"
    )
    budget_table = training_budget_table(
        methods,
        baseline=baseline if has_baseline else None,
        caption="训练预算与完成情况（planned vs actual training games；2014 为 30-run 复现基线）。",
        label="tab:budget-full",
        notes=budget_notes,
    )
    post_hoc_paragraph_compare = post_hoc_best_paragraph(methods, repro_label="sec:reproduce-full")
    if any((d.best_checkpoint or {}).get("available") for d in methods):
        post_hoc_notes_compare = (
            "$^{\\ast}$ post-hoc best 行为非正式参考（\\textbf{仅参考}，未用于调参、未用于选择 final、"
            "未用于任何正式表格/图或结论）；formal final 行为正式结果，用于表~\\ref{tab:five-methods}、合并图与全部正式比较。"
            "best 仅从持久化的 50k 倍数 checkpoint（0, 50k, 100k, …）中按“1,000 局评估 winning\\_rate 最高 → "
            "mean\\_total\\_score 最高 → training\\_games 较小”事后选出，candidates 与逐候选重算见 "
            "\\texttt{best\\_checkpoint\\_*.json} 及第~\\ref{sec:reproduce-full} 节；best 的 CI 为同一套 1,000 局评估的 "
            "evaluation-game-level 95\\% CI，因事后在同一评估上选择而偏乐观，不能作为无偏性能估计。"
            "$^{\\dagger}$ 表示 early-stopped（planned 500,000，用户授权；DDQN 实际 250,000 局，非 500,000 局结果）。"
        )
        post_hoc_table_compare = post_hoc_best_table(
            methods,
            caption="Formal final（正式结果）与 post-hoc best checkpoint（非正式参考；仅参考，未用于调参）对照。",
            label="tab:posthoc-full",
            notes=post_hoc_notes_compare,
        )
        post_hoc_block_compare = (
            "\\subsection{Post-hoc best checkpoint 参考（非正式结果）}\\label{sec:posthoc-compare}\n\n"
            + post_hoc_paragraph_compare
            + "\n\n"
            + post_hoc_table_compare
        )
    else:
        post_hoc_block_compare = (
            "\\subsection{Post-hoc best checkpoint 参考（非正式结果）}\\label{sec:posthoc-compare}\n\n"
            + post_hoc_paragraph_compare
        )

    timing_table = new_method_timing_table(
        methods,
        caption="两种新方法的计时与设备（单 run；CPU process time 不含 GPU kernel 时间，wall-clock 另计）。",
        label="tab:new-timing-full",
        notes=(
            "数值自动取自各方法 \\texttt{run\\_summary.json} 的 \\texttt{timing}（缺失时回退到 training\\_progress.csv 末行）。"
            "单 run 点值无 CI；2014 三种方法的 CPU time（30-run 均值 $\\pm$ 95\\% CI 半宽）见正文与表~\\ref{tab:five-methods}。"
            "训练 wall-clock、总 wall-clock、评估 wall-clock 的口径按 run\\_summary 原样报告；总 wall 可能含评估与运行开销。"
        ),
    )

    hyper_table = hyperparameter_table(
        methods,
        caption="两种新方法的固定超参数与来源（数值自动读取自 \\texttt{config\\_resolved.yaml}；训练前固定，未调参）。",
        label="tab:hyper-full",
        position="H",
        notes=(
            "FC-CNN 结构来自 [2]；TD-afterstate 与 Adam/batch1K/初始化等来自 [3]；Double DQN 目标来自 [4]；"
            "RMSprop/replay/target/$\\varepsilon$ 等稳定化设置来自 [5] 的 DQN Atari 配置并显式适配 2048"
            "（$\\gamma=1.0$、无 reward clipping、评估 $\\varepsilon=0$，无 PER/dueling/n-step）。"
            "两方法均关闭 restart、S-jump/jump-start 与对称增强以保持 2014 初始状态分布；"
            + (
                "计划训练预算 500,000 games（FC-CNN+Double DQN 经用户授权在 250,000 局提前停止）"
                if early_any
                else "训练预算 500,000 games"
            )
            + " 远小于 [2] 的 $5\\times10^8$ actions。"
            "这些不是 2048 专项最优参数，本文不声称逐字复现 [2] 的训练协议或其高分结果。"
        ),
    )

    fig_win_caption = (
        "五种方法的胜率随训练局数（$\\times1000$）变化。2014 复现三种方法（实线，图例 Q-Learning、TD-State、TD-Afterstate）："
        "30-run 均值，阴影带为 95\\% CI 半宽；中间点为每次 200 局/run、末点 500k 为 1,000 局/run 的 30-run 均值。"
        "新方法（虚线/点划线，图例 FC-CNN+TD-Afterstate、FC-CNN+Double DQN）：单 run，"
        + points_desc
        + "，每点 1,000 局"
        + ("；FC-CNN+Double DQN 曲线止于 250k（early stop）" if early_any else "")
        + "；"
        "阴影带为 evaluation-game-level 95\\% Wilson CI。两张合并图共用同一图例名称、颜色、线型与标记；"
        "两种阴影的统计口径不同，不可混用（见第~\\ref{sec:protocol-compare} 节）。"
    )
    fig_score_caption = (
        "五种方法的平均总分（Average total score）随训练局数（$\\times1000$）变化。2014 复现三种方法（实线）："
        "30-run 均值，阴影带为 95\\% CI 半宽；中间点 200 局/run、末点 1,000 局/run。新方法（虚线/点划线）：单 run，"
        + points_desc
        + "，每点 1,000 局"
        + ("；FC-CNN+Double DQN 曲线止于 250k（early stop）" if early_any else "")
        + "；"
        "阴影带为 evaluation-game-level 95\\% bootstrap CI（每点 1,000 局，10,000 次重采样，固定 seed 20261216）。"
        "图例名称、颜色、线型与胜率图完全一致。"
    )
    fig_win = "\n".join(
        [
            r"\begin{figure}[htbp]",
            r"  \centering",
            r"  \includegraphics[width=0.96\textwidth]{figures/winning_rate_vs_training_games.pdf}",
            rf"  \caption{{{fig_win_caption}}}",
            r"  \label{fig:merged-win}",
            r"\end{figure}",
        ]
    )
    fig_score = "\n".join(
        [
            r"\begin{figure}[htbp]",
            r"  \centering",
            r"  \includegraphics[width=0.96\textwidth]{figures/mean_total_score_vs_training_games.pdf}",
            rf"  \caption{{{fig_score_caption}}}",
            r"  \label{fig:merged-score}",
            r"\end{figure}",
        ]
    )

    baseline_section = ""
    if has_baseline:
        baseline_section = _baseline_provenance_paragraph(baseline)
    else:
        baseline_section = (
            "\\textbf{本次运行未包含 2014 基线。}未指定 \\texttt{--include-existing-2014}，"
            "因此本文件只含两种新方法，不是完整的五方法对比报告；要生成完整报告请运行 "
            "\\path{main/compare_deep_rl.py --include-existing-2014}。"
        )

    baseline_compare_sections = ""
    if has_baseline:
        baseline_compare_sections = rf"""
\section{{五种方法的结果对比}}\label{{sec:comparison}}

\subsection{{最终结果总览}}

{five_table}

{_ranking_paragraph(baseline, methods)}

\subsection{{新方法与 2014 复现的数值对照}}\label{{sec:vs-2014}}

{_new_vs_baseline_paragraph(baseline, methods)}

{early_paragraphs_compare}

\subsection{{CPU time、wall-clock 与设备的关系}}\label{{sec:time-compare}}

{_time_comparison_paragraph(baseline, methods)}

\begin{{itemize}}
{timing_items_compare}
\end{{itemize}}

\subsection{{五种方法学习曲线对比}}\label{{sec:curves-compare}}

{fig_win}

{fig_score}

{_threshold_paragraph(baseline, methods)}

{_evolution_paragraph(baseline, methods)}

{_peak_paragraph(methods)}

需要再次说明：2014 曲线的中间点每次仅 200 局/run，末点 500k 为 1,000 局/run；新方法每个 checkpoint 都评估 1,000 局。
曲线采样密度（25k vs 约 10k）、评估局数与 run 数（30-run 均值 vs 单 run）均不同，
因此曲线的高低、拐点与交叉只能作描述性观察，不能把某一点的差距当作统计显著；胜率与总分的高低排序也可能不一致。

{post_hoc_block_compare}

\subsection{{讨论：与 2014 复现的关系、适配披露与局限}}\label{{sec:discussion-compare}}

新方法的固定超参数、跨任务参数来源与适配已在第~2 节与表~\ref{{tab:hyper-full}} 中披露；下面集中说明与 2014 复现的对照关系与主要局限。

{_comparison_limitations(baseline, methods)}
"""
    else:
        baseline_compare_sections = rf"""
\section{{两种新方法的结果（未含 2014 基线）}}\label{{sec:comparison}}

{five_table}

{_ranking_paragraph(None, methods)}

{fig_win}

{fig_score}

{_threshold_paragraph(None, methods)}

{_evolution_paragraph(None, methods)}

{_peak_paragraph(methods)}

{early_paragraphs_compare}

{post_hoc_block_compare}

\subsection{{参数来源、适配披露与局限}}

{_comparison_limitations(None, methods)}
"""

    title = (
        "\\title{\\vspace{-2.4em}\\textbf{2048 Deep RL 扩展：五种方法结果对比报告}\\\\"
        "\\large 2014 n-tuple 复现基线（Q-Learning / TD-State / TD-Afterstate）与\\\\"
        "\\large FC-CNN+TD-Afterstate / FC-CNN+Double DQN}"
    )

    # data-source paragraph for new methods
    method_names_tex = "、".join(f"\\path{{{d.method}}}" for d in methods)
    source_items: list[str] = []
    for data in methods:
        fm = data.final_metrics
        source_items.append(
            f"\\item \\textbf{{{tex_escape(data.label)}}}（\\path{{{data.method}}}）："
            f"\\path{{training_progress.csv}}（{len(data.points)} 个 checkpoint，0–"
            f"{int_math(int(data.final_point.training_games))} 局"
            + ("；early stop" if data.early_stopped else "")
            + f"）、\\path{{evaluation_episodes.csv}}（{len(data.points)}$\\times$1,000 局）、"
            f"\\path{{run_summary.json}}、\\path{{config_resolved.yaml}}；"
            f"最终胜率 ${num_math(fm['winning_rate'], 'rate')}$、平均总分 ${num_math(fm['mean_total_score'], 'score')}$"
            "（由逐局评估记录重算，与训练日志及 final\\_metrics 校验一致）。"
        )

    seed_base = methods[0].eval_seed_hash.get("base")
    seed_base_sentence = (
        f"本次新方法 base 为 ${seed_base}$。"
        if seed_base is not None
        else ""
    )
    intro_budget_compare = (
        "两种新方法各只训练 1 次；训练局数："
        + actual_games_desc
        + "。"
        + (early_text + "。" if early_any else "")
    )
    expected_merged_rows = total_ckpts + (
        len(baseline.algorithms()) * 20 if has_baseline and baseline is not None else 0
    )
    body = rf"""
{PREAMBLE}
{title}
\author{{RL-2048Game 项目组}}
\date{{{REPORT_DATE}}}

\begin{{document}}
\maketitle
\vspace{{-2.2em}}

\section{{范围与数据来源}}\label{{sec:data}}

本报告把已完成的 2014 复现结果与在相同游戏协议下新增的两种 Deep RL 方法放在一起比较，共五种方法：
\textbf{{Q-Learning}}、\textbf{{TD-State}}、\textbf{{TD-Afterstate}}（2014 复现的三种 n-tuple TD 方法）、
\textbf{{FC-CNN+TD-Afterstate}} 与 \textbf{{FC-CNN+Double DQN}}（本任务新增的两种 FC-CNN Global Embedding 方法）。\textbf{{2014 三种方法全部直接读自已保存的数据，未重训、未修改；}}{intro_budget_compare} 取各自 final checkpoint 在固定 1,000 个 evaluation seed 上的 greedy 评估。本报告的全部表格、曲线与正文数字由 \path{{main/compare_deep_rl.py --include-existing-2014}} 自动从原始 CSV/JSON 生成，无手写数值；新方法的完整分析见 \path{{outputs/reports/deep-rl/deep_rl.pdf}}。

{baseline_section}

\textbf{{新方法数据来源（只读训练日志）。}}两种新方法为 {method_names_tex}，其原始日志位于 \texttt{{outputs/logs/deep-rl/<method>/}}；本报告读取并在出现任何数值不一致时失败退出（内置自检见第~\ref{{sec:reproduce-full}} 节）：
\begin{{itemize}}
{chr(10).join(source_items)}
\end{{itemize}}
新方法的 evaluation-game-level 95\% CI 全部由 \texttt{{evaluation\_episodes.csv}} 的逐局记录重算（胜率 Wilson；平均总分 10,000 次 percentile bootstrap，固定 seed 20261216），与 \texttt{{training\_progress.csv}} 的 {total_ckpts} 个 checkpoint（{points_desc}）及 \texttt{{run\_summary.final\_metrics}} 对比通过；逐方法校验摘要见 \path{{outputs/logs/deep-rl/report/evaluation_manifest.json}}，合并校验见 \path{{outputs/logs/deep-rl/report/comparison_manifest.json}}。

\section{{协议、统计口径与硬件差异}}\label{{sec:protocol-compare}}

\subsection{{对照表}}

{protocol_table}

{budget_table}

{resume_disclosure_compare}

\subsection{{为什么两种区间不能混用}}

2014 复现与 2014 论文相同，每种方法重复 \textbf{{30 次独立训练}}、每次 500,000 局；Table II 的每个数值是 30 次 run 的均值，“$\pm$”后是 30-run 均值的 95\% CI 半宽（$t_{{0.975,29}}s/\sqrt{{30}}$，其中 $s$ 为 30 个 run 统计量的样本标准差）。这是\textbf{{跨训练 run}} 的区间，刻画的是训练随机性（初始化、样本顺序、评估 seed 等）导致的 run 间波动。其学习曲线每 25,000 局取一点（共 20 点），中间点每次只评估 200 局/run，末点 500,000 局时每 run 评估 1,000 局。

本任务要求两种新方法各只有 \textbf{{1 次训练 run}}（$n_{{\mathrm{{train\_runs}}}}=1$），因此不能、也没有报告跨训练 run 的标准差/CI。但为刻画最终 1,000 局评估的抽样不确定性，本报告仍给出固定 final checkpoint 的 \textbf{{evaluation-game-level 95\% CI}}：胜率用 Wilson score 区间，平均总分用以 1,000 局 episode score 为样本的 percentile bootstrap（10,000 次重采样、固定 seed 20261216）。它只回答“如果换一批 1,000 局评估，均值会波动多少”，\textbf{{不包含}}训练 run 之间的差异，因而通常比 30-run 区间窄得多；不能把新方法的区间与 2014 的 30-run 区间当成同一统计量，也不能直接相减或用“区间是否重叠”来宣称新方法优于/劣于 2014 方法。

评估 seed 方面：2014 复现的评估以单个 RNG seed 顺序生成 1,000 局（学习曲线中间点为 200 局），未保存逐局 seed 列表；新方法使用固定的 1,000 个 seed（base$+i$，base 见 run\_summary；两新方法共用），并在 \texttt{{evaluation\_episodes.csv}} 中逐局记录。{seed_base_sentence}即使 base 数值与 2014 单流评估 seed 相同，评估随机流也不一致，因此新旧评估\textbf{{不是}} paired common-seed 评估；本报告的所有新旧对照都是\textbf{{描述性}}的，不做显著性检验。两种新方法之间使用同一组评估 seed，但同样只有各 1 次训练 run，其差异也不能外推为方法层面的统计结论。

\subsection{{硬件、软件与实现差异}}

{_hardware_compare_paragraph(baseline if has_baseline else None, methods)}

\subsection{{新方法计时明细}}

{timing_table}

\begin{{itemize}}
{hardware_timing_items}
\end{{itemize}}

\subsection{{新方法固定超参数与跨任务适配}}

两种新方法的固定超参数、固定值来源与跨任务适配逐项列于附录~\ref{{app:hyper}} 的表~\ref{{tab:hyper-full}}；正文不重复列出。

{baseline_compare_sections}

\section{{复现命令与文件路径}}\label{{sec:reproduce-full}}

以下命令在项目根目录、\texttt{{rl}} 环境（Python 3.11；\path{{D:/ProgramData/miniconda3/envs/rl/python.exe}}）下运行：
\begin{{verbatim}}
# 1) 校验新方法最终结果并生成 new-method 报告与学习曲线
python main/evaluate_deep_rl.py --all
# 2) 读取 2014 已有数据（只读、不重训）并生成五方法合并图、合并 CSV 与报告
python main/compare_deep_rl.py --include-existing-2014
# 3) 在 outputs/reports/full 下重新编译本文（tectonic 0.17.0 / XeTeX / Fandol）
cd outputs/reports/full
tectonic -X compile deep_rl_comparison.tex --keep-logs
\end{{verbatim}}

\textbf{{可重复性与自检。}}两个脚本均可重复运行：新方法日志只读，bootstrap 固定 seed 20261216 与 10,000 次重采样，绘图使用确定性数据与固定样式；每次运行重新校验日志、重算 CI、核对 2014 的 Table II/曲线/协议并重写报告，数值不会漂移。脚本内置自检包括：新方法 {total_ckpts} 个 checkpoint（{points_desc}）的逐局重算（{validation_check_count} 项结构化检查）、
{baseline_check_text}、
合并 CSV 行数（{expected_merged_rows} 行）、
报告数值是否确实出现在 .tex 中、图文件与 PDF 是否存在等。详细记录见 \path{{outputs/logs/deep-rl/report/comparison_manifest.json}} 与 \path{{outputs/logs/deep-rl/report/baseline_crosscheck.json}}。报告代码另带合成数据自测：\texttt{{python -m src.deep\_rl.reporting.selftest}}（在系统临时目录运行，不触碰正式 outputs）。

\textbf{{本报告生成/读取的文件。}}
\begin{{itemize}}
  \item 只读基线：\path{{outputs/logs/reproduce/training/learning_curves.csv}}、\path{{outputs/logs/reproduce/training/summary.json}}、\path{{outputs/reports/reproduce/reproduce.tex}}（及其 figures；未修改）。
  \item 只读新方法日志：\path{{outputs/logs/deep-rl/}} 下各方法目录中的 \path{{training_progress.csv}}、\path{{evaluation_episodes.csv}}、\path{{run_summary.json}}、\path{{config_resolved.yaml}}；以及 \path{{outputs/checkpoints/deep-rl/}} 下各方法目录中的 \path{{final.pt}}。
  \item 合并数据与校验：\path{{outputs/logs/deep-rl/report/}} 下的 \path{{merged_curves.csv}}、\path{{merged_final_table.csv}}、\path{{baseline_crosscheck.json}}、\path{{comparison_manifest.json}}、\path{{evaluation_manifest.json}}。
  \item 合并图：\path{{outputs/figures/deep-rl/}} 下的 \path{{winning_rate_vs_training_games}}（\texttt{{.png}} / \texttt{{.pdf}}）与 \path{{mean_total_score_vs_training_games}}（\texttt{{.png}} / \texttt{{.pdf}}）；报告内嵌矢量副本在 \path{{outputs/reports/full/figures/}}。
  \item 报告：\path{{outputs/reports/full/deep_rl_comparison.tex}}、\path{{outputs/reports/full/deep_rl_comparison.pdf}}（及 Tectonic 日志 \path{{deep_rl_comparison.log}}）。
  \item 新方法单独报告：\path{{outputs/reports/deep-rl/deep_rl.pdf}} 与各方法目录中的 \path{{final_evaluation.json}}。
\end{{itemize}}

\clearpage
\appendix
\section{{新方法固定超参数与来源}}\label{{app:hyper}}

{hyper_table}

{REFERENCES}

\end{{document}}
"""
    return body


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_compare(
    methods: Sequence[str] = METHODS,
    *,
    include_existing_2014: bool = True,
    log_root: str | Path = DEFAULT_LOG_ROOT,
    baseline_log_dir: str | Path = DEFAULT_BASELINE_LOG_DIR,
    reproduce_tex: str | Path = DEFAULT_REPRODUCE_TEX,
    figure_dir: str | Path = DEFAULT_FIGURE_DIR,
    report_dir: str | Path = DEFAULT_FULL_REPORT_DIR,
    data_dir: str | Path | None = None,
    project_root: str | Path = ROOT,
    compile_pdf: bool = True,
    audit_all: bool = True,
    generated_at: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run the complete five-method comparison/report pipeline."""
    methods = [m for m in METHODS if m in set(methods)]
    if not methods:
        raise ValueError("no new methods selected")
    root = Path(project_root)
    log_root = Path(log_root)
    figure_dir = Path(figure_dir)
    report_dir = Path(report_dir)
    data_dir = Path(data_dir) if data_dir is not None else log_root / "report"
    generated_at = generated_at or now_iso()
    for directory in (log_root, figure_dir, report_dir, report_dir / "figures", data_dir):
        ensure_dir(directory)

    baseline: BaselineData | None = None
    if include_existing_2014:
        baseline = load_baseline(
            baseline_log_dir,
            reproduce_tex,
            project_root=root,
            strict=True,
        )
        if not quiet:
            cc = baseline.crosscheck
            print(
                f"[compare] baseline 2014 validated: {cc['checks_passed']}/{cc['checks_total']} checks; "
                f"reproduce.tex Table II {cc['reproduce_tex_vs_summary']['cells_passed']}/"
                f"{cc['reproduce_tex_vs_summary']['cells_checked']} cells"
            )
        write_baseline_crosscheck(baseline, data_dir / "baseline_crosscheck.json")

    loaded: list[MethodData] = []
    for method in methods:
        data = load_method_data(method, log_root=log_root, project_root=root, audit_all=audit_all)
        loaded.append(data)
        if not quiet:
            fm = data.final_metrics
            print(
                f"[compare] {method}: win={fm['winning_rate']:.4f} "
                f"[{fm['winning_rate_ci_low']:.4f}, {fm['winning_rate_ci_high']:.4f}]; "
                f"score={fm['mean_total_score']:.1f} "
                f"[{fm['mean_total_score_ci_low']:.1f}, {fm['mean_total_score_ci_high']:.1f}]"
            )

    # -- merged data ---------------------------------------------------------
    curve_rows, final_rows = build_merged_rows(baseline, loaded)
    merged_csv = write_csv(data_dir / "merged_curves.csv", MERGED_FIELDS, curve_rows)
    final_csv = write_csv(data_dir / "merged_final_table.csv", FINAL_TABLE_FIELDS, final_rows)

    # -- merged figures ------------------------------------------------------
    figure_paths = plot_merged_curves(baseline, loaded, figure_dir)
    figure_pdfs = [figure_paths[metric]["pdf"] for metric in ("winning_rate", "mean_total_score")]
    copied_pdfs = copy_figure_pdfs(figure_pdfs, report_dir)

    # -- TeX + PDF -----------------------------------------------------------
    tex_source = build_comparison_tex(
        baseline, loaded, generated_at=generated_at, include_baseline=include_existing_2014
    )
    tex_path = report_dir / "deep_rl_comparison.tex"
    write_tex(tex_path, tex_source)
    compile_info: dict[str, Any] | None = None
    pdf_path = report_dir / "deep_rl_comparison.pdf"
    if compile_pdf:
        compile_info = compile_tex(tex_path)
        if not quiet:
            print(
                f"[compare] compiled {relpath(pdf_path, root)} ({pdf_path.stat().st_size} bytes)"
            )

    # -- self-checks ---------------------------------------------------------
    checks: list[dict[str, Any]] = []
    expected_rows = sum(len(d.points) for d in loaded) + (
        len(baseline.algorithms()) * 20 if baseline is not None else 0
    )
    check_file(checks, merged_csv, min_bytes=2000)
    check_file(checks, final_csv, min_bytes=300)
    check_min_count(checks, "merged_curves.rows", len(curve_rows), expected_rows)
    check(checks, "merged_curves.row_count_exact", len(curve_rows) == expected_rows, {"rows": len(curve_rows), "expected": expected_rows})
    check(checks, "merged_final.rows", len(final_rows) == len(loaded) + (len(baseline.algorithms()) if baseline is not None else 0), len(final_rows))
    if baseline is not None:
        check(checks, "baseline.crosscheck_ok", baseline.ok, {"passed": baseline.crosscheck["checks_passed"], "total": baseline.crosscheck["checks_total"]})
        for algo in baseline.algorithms():
            row = baseline.final_row(algo)
            check_tex_contains(
                checks,
                tex_source,
                [
                    (f"baseline.{algo}.win", num_math(row.winning_rate, "rate")),
                    (f"baseline.{algo}.win_half", num_math(row.winning_rate_ci_half, "rate")),
                    (f"baseline.{algo}.score", num_math(row.mean_total_score, "score")),
                    (f"baseline.{algo}.cpu", num_math(row.cpu_time_s, "cpu")),
                ],
            )
    for data in loaded:
        fm = data.final_metrics
        check_tex_contains(
            checks,
            tex_source,
            [
                (f"{data.method}.win", num_math(fm["winning_rate"], "rate")),
                (f"{data.method}.score", num_math(fm["mean_total_score"], "score")),
                (f"{data.method}.win_low", num_math(fm["winning_rate_ci_low"], "rate")),
                (f"{data.method}.win_high", num_math(fm["winning_rate_ci_high"], "rate")),
                (f"{data.method}.score_low", num_math(fm["mean_total_score_ci_low"], "score")),
                (f"{data.method}.score_high", num_math(fm["mean_total_score_ci_high"], "score")),
            ],
        )
        check(checks, f"{data.method}.validation_ok", data.validation.ok, {"checks": len(data.validation.checks)})
        check(checks, f"{data.method}.curve_audit_ok", bool(data.curve_audit.get("ok")), data.curve_audit.get("checkpoints_checked"))
        best_ref = data.best_checkpoint or {}
        if best_ref.get("available"):
            best = best_ref.get("best_post_hoc") or {}
            check(
                checks,
                f"{data.method}.post_hoc_best_reference_ok",
                bool(best_ref.get("ok")),
                {
                    "best_training_games": best.get("training_games"),
                    "selection_verified": (best_ref.get("selection") or {}).get("verified"),
                },
            )
            check_tex_contains(
                checks,
                tex_source,
                [
                    (f"{data.method}.post_hoc_disclosure", "Post-hoc best"),
                    (f"{data.method}.post_hoc_only_label", "仅参考"),
                    (f"{data.method}.post_hoc_best_games", int_math(int(best.get("training_games", 0)))),
                    (f"{data.method}.formal_final_role", "formal final"),
                ],
            )
        if data.early_stopped:
            check_tex_contains(
                checks,
                tex_source,
                [
                    (f"{data.method}.early_stop_disclosure", "early-stopped"),
                    (f"{data.method}.actual_training_games", int_math(int(data.final_point.training_games))),
                ],
            )
        try:
            resume_n = int(data.run_summary.get("resume_count") or 0)
        except (TypeError, ValueError):
            resume_n = 0
        if resume_n > 0:
            check_tex_contains(
                checks,
                tex_source,
                [
                    (f"{data.method}.resume_disclosure", "中断恢复"),
                    (f"{data.method}.resume_count", f"resume\\_count}}={resume_n}"),
                ],
            )
    for metric, paths in figure_paths.items():
        check_file(checks, paths["pdf"], min_bytes=2000)
        check_file(checks, paths["png"], min_bytes=2000)
    for path in copied_pdfs:
        check_file(checks, path, min_bytes=2000)
    check_tex_includes(checks, tex_source, report_dir)
    check_tex_no_unresolved_placeholders(checks, tex_source)
    if compile_pdf:
        check_file(checks, pdf_path, min_bytes=10_000)
    selfcheck_result = summarize(checks)
    finalize(checks, "main/compare_deep_rl.py")

    # -- manifest ------------------------------------------------------------
    outputs: dict[str, Any] = {
        "report_tex": relpath(tex_path, root),
        "report_pdf": relpath(pdf_path, root) if compile_pdf else None,
        "report_figures": [relpath(p, root) for p in copied_pdfs],
        "merged_curves_csv": relpath(merged_csv, root),
        "merged_final_table_csv": relpath(final_csv, root),
        "figures": {
            metric: {"pdf": relpath(paths["pdf"], root), "png": relpath(paths["png"], root)}
            for metric, paths in figure_paths.items()
        },
        "baseline_crosscheck_json": relpath(data_dir / "baseline_crosscheck.json", root) if baseline is not None else None,
        "comparison_manifest": relpath(data_dir / "comparison_manifest.json", root),
    }
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": generated_at,
        "generated_by": "main/compare_deep_rl.py",
        "command": "python main/compare_deep_rl.py --include-existing-2014" if include_existing_2014 else "python main/compare_deep_rl.py",
        "include_existing_2014": include_existing_2014,
        "methods": methods,
        "project_root": str(root),
        "log_root": relpath(log_root, root) if _under(log_root, root) else str(log_root),
        "baseline_log_dir": relpath(Path(baseline_log_dir), root) if _under(Path(baseline_log_dir), root) else str(baseline_log_dir),
        "reproduce_tex": relpath(Path(reproduce_tex), root) if _under(Path(reproduce_tex), root) else str(reproduce_tex),
        "figure_dir": relpath(figure_dir, root) if _under(figure_dir, root) else str(figure_dir),
        "report_dir": relpath(report_dir, root) if _under(report_dir, root) else str(report_dir),
        "merged_curves_rows": len(curve_rows),
        "merged_final_rows": len(final_rows),
        "training_budget": [
            {
                "method": data.method,
                "label": data.label,
                "planned_training_games": int(data.planned_training_games),
                "actual_training_games": int(data.final_point.training_games),
                "early_stopped": bool(data.early_stopped),
                "status": data.run_status,
                "early_stop": data.early_stop,
                "resume_count": data.run_summary.get("resume_count"),
            }
            for data in loaded
        ],
        "resume": [
            {
                "method": data.method,
                "resume_count": data.run_summary.get("resume_count"),
                "resume_history": data.run_summary.get("resume_history"),
                "same_run": True,
                "n_train_runs": 1,
            }
            for data in loaded
        ],
        "post_hoc_best_reference": [
            {
                "method": data.method,
                "label": data.label,
                "available": bool((data.best_checkpoint or {}).get("available")),
                "is_formal_result": False,
                "note": "POST-HOC, REFERENCE ONLY, NOT a formal result; not used for tuning; formal result uses final.pt.",
                "source_file": (data.best_checkpoint or {}).get("source_file"),
                "criterion": (data.best_checkpoint or {}).get("criterion"),
                "best_post_hoc": (data.best_checkpoint or {}).get("best_post_hoc"),
                "selection": (data.best_checkpoint or {}).get("selection"),
                "candidates": (data.best_checkpoint or {}).get("candidates"),
                "best_checkpoint_file": (data.best_checkpoint or {}).get("best_checkpoint_file"),
                "ok": (data.best_checkpoint or {}).get("ok"),
            }
            for data in loaded
        ],
        "series": [
            {"key": key, "label": SERIES_STYLE[key]["label"], "kind": SERIES_STYLE[key]["kind"]}
            for key in SERIES_ORDER
            if (key in BASELINE_METHODS and baseline is not None) or key in {d.method for d in loaded}
        ],
        "baseline": (
            {
                "ok": baseline.ok,
                "source_hashes": baseline.source_records,
                "environment": baseline.environment,
                "protocol": baseline.protocol,
                "crosscheck": baseline.crosscheck,
            }
            if baseline is not None
            else None
        ),
        "new_methods": [
            {
                "method": data.method,
                "label": data.label,
                "planned_training_games": int(data.planned_training_games),
                "actual_training_games": int(data.final_point.training_games),
                "early_stopped": bool(data.early_stopped),
                "status": data.run_status,
                "early_stop": data.early_stop,
                "resume_count": data.run_summary.get("resume_count"),
                "resume_history": data.run_summary.get("resume_history"),
                "best_checkpoint": data.best_checkpoint,
                "final_metrics": {
                    "winning_rate": data.final_metrics["winning_rate"],
                    "winning_rate_ci_low": data.final_metrics["winning_rate_ci_low"],
                    "winning_rate_ci_high": data.final_metrics["winning_rate_ci_high"],
                    "mean_total_score": data.final_metrics["mean_total_score"],
                    "mean_total_score_ci_low": data.final_metrics["mean_total_score_ci_low"],
                    "mean_total_score_ci_high": data.final_metrics["mean_total_score_ci_high"],
                },
                "timing": data.timing,
                "hardware_summary": data.hardware.get("text"),
                "eval_seed_hash": data.eval_seed_hash,
                "config_source": data.config_source,
                "provenance": data.provenance,
                "validation": data.validation.to_dict(),
                "curve_audit": data.curve_audit,
                "summary_comparison": data.summary_comparison,
            }
            for data in loaded
        ],
        "outputs": outputs,
        "self_check": selfcheck_result,
        "compile": compile_info,
    }
    manifest_path = data_dir / "comparison_manifest.json"
    write_json(manifest_path, manifest)
    if not quiet:
        print(f"[compare] self-check: {selfcheck_result['passed']}/{selfcheck_result['total']} passed")
        print(f"[compare] wrote {relpath(merged_csv, root)} ({len(curve_rows)} rows)")
        print(f"[compare] report: {relpath(tex_path, root)}" + (f" + {relpath(pdf_path, root)}" if compile_pdf else ""))
    return {
        "methods": loaded,
        "baseline": baseline,
        "figure_paths": figure_paths,
        "merged_csv": merged_csv,
        "final_csv": final_csv,
        "tex_path": tex_path,
        "pdf_path": pdf_path if compile_pdf else None,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "self_check": selfcheck_result,
    }


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


__all__ = ["MERGED_FIELDS", "FINAL_TABLE_FIELDS", "build_merged_rows", "build_comparison_tex", "run_compare"]
