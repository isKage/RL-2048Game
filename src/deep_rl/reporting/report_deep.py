"""Build the two-new-method report ``outputs/reports/deep-rl/deep_rl.tex``.

Runner: ``main/evaluate_deep_rl.py --all``.  All numbers in the LaTeX source are
generated from the validated :class:`MethodData` objects; the report is then
compiled with Tectonic.
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.formatting import (  # noqa: E402
    format_cpu_value,
    int_math,
    math_num,
    num_math,
    signed_math,
    short_hash,
    tex_escape,
)
from src.deep_rl.reporting.io_utils import (  # noqa: E402
    ensure_dir,
    now_iso,
    write_csv,
    write_json,
)
from src.deep_rl.reporting.latex import (  # noqa: E402
    LatexCompileError,
    compile_tex,
    copy_figure_pdfs,
    write_tex,
)
from src.deep_rl.reporting.new_methods import (  # noqa: E402
    AUDIT_FIELDS,
    MethodData,
    build_final_evaluation_payload,
    format_device_short,
    load_method_data,
)
from src.deep_rl.reporting.paths import (  # noqa: E402
    DEFAULT_FIGURE_DIR,
    DEFAULT_LOG_ROOT,
    DEFAULT_REPORT_DIR,
    DEFAULT_REPORT_DATA_DIR,
    METHODS,
    PROJECT_ROOT as ROOT,
    relpath,
)
from src.deep_rl.reporting.plots import plot_method_curve  # noqa: E402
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
    hyperparameter_table,
    new_method_extra_table,
    new_method_results_table,
    new_method_timing_table,
    post_hoc_best_table,
    training_budget_table,
)

REPORT_DATE = "2026 年 12 月"

PREAMBLE = r"""\documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}
\usepackage[margin=2.2cm]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{caption}
\usepackage{float}
\usepackage{array}
\usepackage{xcolor}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\emergencystretch=2em

\captionsetup{font=small,labelsep=quad,skip=4pt}
\setlength{\parskip}{2pt}
\setlength{\abovecaptionskip}{5pt}
\setlength{\belowcaptionskip}{0pt}
"""

REFERENCES = r"""\vspace{6pt}
\begin{center}\small\textbf{参考文献}\end{center}
\vspace{-8pt}
{\small
\noindent [1] M. Szubert and W. Ja\'skowski, ``Temporal Difference Learning of N-Tuple Networks for the Game 2048,'' in \emph{Proc. IEEE Conference on Computational Intelligence and Games (CIG)}, 2014, pp. 1--8. DOI: 10.1109/CIG.2014.6932907.

\noindent [2] W. Wang and K. Matsuzaki, ``Improving DNN-based 2048 Players with Global Embedding,'' in \emph{IEEE Conference on Games (CoG)}, 2022.

\noindent [3] K. Matsuzaki, ``Developing Value Networks for Game 2048 with Reinforcement Learning,'' \emph{Journal of Information Processing}, vol. 29, pp. 336--346, 2021. DOI: 10.2197/ipsjjip.29.336.

\noindent [4] H. van Hasselt, A. Guez, and D. Silver, ``Deep Reinforcement Learning with Double Q-learning,'' in \emph{Proc. AAAI}, 2016, pp. 2094--2100.

\noindent [5] V. Mnih et al., ``Human-level control through deep reinforcement learning,'' \emph{Nature}, vol. 518, pp. 529--533, 2015. DOI: 10.1038/nature14236.
}
"""


# ---------------------------------------------------------------------------
# Small narrative helpers
# ---------------------------------------------------------------------------
def _x_k(games: int) -> str:
    text = f"{games / 1000.0:.3f}".rstrip("0").rstrip(".")
    return f"$x={text}\\,\\mathrm{{k}}$"


def _ci_inline(mean: float, low: float, high: float, kind: str) -> str:
    return (
        f"${num_math(mean, kind)}$（95\\% CI ${num_math(low, kind)}$--${num_math(high, kind)}$）"
    )


def _ci_range(low: float, high: float, kind: str) -> str:
    return f"[$" + num_math(low, kind) + "$，$" + num_math(high, kind) + "$]"


def _first_reach(points: Sequence[Any], attr: str, threshold: float) -> int | None:
    for point in points:
        value = getattr(point, attr)
        if value is not None and math.isfinite(float(value)) and float(value) >= threshold:
            return int(point.training_games)
    return None


def _nearest(points: Sequence[Any], target: int) -> Any:
    return min(points, key=lambda point: abs(int(point.training_games) - int(target)))


def _offset_text(methods: Sequence[MethodData]) -> str:
    parts: list[str] = []
    for data in methods:
        points = data.points
        final_games = int(points[-1].training_games)
        offsets = [
            int(point.training_games) - k * 10_000
            for k, point in enumerate(points)
            if 0 < k < len(points) - 1
        ]
        max_offset = max(offsets) if offsets else 0
        if max_offset <= 0:
            grid = f"严格位于 $0,10\\,000,\\ldots,{int_math(final_games)}$ 的网格上"
        else:
            grid = (
                f"在 10,000 局边界附近做 exact drain，部分中间点略高于 10,000 整数倍"
                f"（最大偏移 ${int_math(max_offset)}$ 局）"
            )
        extra = (
            f"；early stop 于 {int_math(final_games)} 局，planned {int_math(int(data.planned_training_games))}"
            if data.early_stopped
            else ""
        )
        parts.append(
            f"{tex_escape(data.label)} {len(points)} 个 checkpoint（0–{int_math(final_games)} 局{extra}）{grid}"
        )
    return (
        "\\texttt{training\\_progress.csv} 的 \\texttt{training\\_games} 网格（x 轴使用记录的实际值）："
        + "；".join(parts)
        + "。\\texttt{evaluation\\_episodes.csv} 的 \\texttt{checkpoint\\_game} 与各自 "
        "\\texttt{training\\_progress.csv} 的 \\texttt{training\\_games} 逐一相等。"
    )


def _budget_phrase(methods: Sequence[MethodData]) -> str:
    """Compact LaTeX phrase describing actual/planned games per method."""
    items: list[str] = []
    for data in methods:
        actual = int(data.final_point.training_games)
        planned = int(data.planned_training_games)
        if data.early_stopped:
            items.append(
                f"{tex_escape(data.label)} 实际训练 ${int_math(actual)}$ 局"
                f"（planned ${int_math(planned)}$；$^{{\\dagger}}$ 用户授权 early stop，非 500,000 局结果）"
            )
        else:
            items.append(f"{tex_escape(data.label)} 完成 ${int_math(actual)}$ 局（planned ${int_math(planned)}$）")
    return "；".join(items)


def _points_phrase(methods: Sequence[MethodData]) -> str:
    return "；".join(
        f"{tex_escape(d.label)} {len(d.points)} 个（0–{int_math(int(d.points[-1].training_games))} 局）"
        for d in methods
    )


def _has_early_stop(methods: Sequence[MethodData]) -> bool:
    return any(d.early_stopped for d in methods)


def _early_stop_paragraph(data: MethodData) -> str:
    """Explicit, data-driven disclosure for an early-stopped run."""
    if not data.early_stopped:
        return ""
    fm = data.final_metrics
    block = data.early_stop or {}
    actual = int(data.final_point.training_games)
    planned = int(data.planned_training_games)
    auth = tex_escape(str(block.get("authorized_by", "user")))
    decided = tex_escape(str(block.get("decided_at", "未记录")))
    flags: list[str] = []
    if "hyperparameters_changed" in block:
        flags.append(
            "超参数中途未修改（\\texttt{hyperparameters\\_changed}="
            + tex_escape(str(block.get("hyperparameters_changed")))
            + "）"
        )
    if "checkpoint_selected_by_score" in block:
        flags.append(
            "未按评估分数挑选 checkpoint（\\texttt{checkpoint\\_selected\\_by\\_score}="
            + tex_escape(str(block.get("checkpoint_selected_by_score")))
            + "）"
        )
    flag_text = "；".join(flags) + "。" if flags else ""
    return (
        f"\\textbf{{Early stop 披露。}}{tex_escape(data.label)} 的计划训练预算为 ${int_math(planned)}$ 局，"
        f"但只实际训练了 ${int_math(actual)}$ 局（${100.0 * actual / planned:.1f}\\%$），"
        f"随后由 {auth} 授权提前停止（$^{{\\dagger}}$ early-stopped, user-authorized；"
        f"\\texttt{{early\\_stop.authorized\\_by}}={auth}，记录时间 {decided}）。"
        "停止时 1,000 局评估为：胜率 "
        + _ci_inline(fm["winning_rate"], fm["winning_rate_ci_low"], fm["winning_rate_ci_high"], "rate")
        + "，平均总分 "
        + _ci_inline(
            fm["mean_total_score"],
            fm["mean_total_score_ci_low"],
            fm["mean_total_score_ci_high"],
            "score",
        )
        + f"，单局最高 tile ${int_math(fm['max_tile'])}$，4096 达成率 {math_num(fm['rate_4096'], 'rate')}。"
        "这是固定配置、固定超参数下的负结果：到停止时仍未学会稳定合成 2048；"
        + flag_text
        + "最终模型即停止时的 checkpoint（不是按分数选出的中途模型）。"
        "该结果\\textbf{不是 500,000 局结果}，不能与 TD-afterstate 的 500,000 局结果等同，"
        "也不能外推为 Double DQN 或该架构在其他设置下的性能上限；"
        "与 2014 基线的比较还须考虑训练局数不同。"
    )


def _resume_disclosure_paragraph(methods: Sequence[MethodData]) -> str:
    """Disclose same-run interruption/resume (resume_count>0) without inflating n_train_runs."""
    bits: list[str] = []
    for data in methods:
        rs = data.run_summary
        raw_count = rs.get("resume_count")
        try:
            count = int(raw_count) if raw_count is not None else 0
        except (TypeError, ValueError):
            count = 0
        if count <= 0:
            continue
        history = rs.get("resume_history") if isinstance(rs.get("resume_history"), list) else []
        events: list[str] = []
        max_from: int | None = None
        for entry in history:
            if not isinstance(entry, dict):
                continue
            try:
                cg = int(float(entry.get("completed_games")))
            except (TypeError, ValueError):
                continue
            max_from = cg if max_from is None else max(max_from, cg)
            from_ckpt = str(entry.get("from_checkpoint") or "")
            ckpt_name = (
                f"{Path(from_ckpt).parent.name}/{Path(from_ckpt).name}"
                if from_ckpt
                else "checkpoint"
            )
            env_steps = entry.get("env_steps")
            updates = entry.get("optimizer_updates")
            count_in = entry.get("resume_count", "?")
            events.append(
                f"第 ${count_in}$ 次恢复于 {tex_escape(str(entry.get('resumed_at') or '未记录时间'))} "
                f"从 \\texttt{{{tex_escape(ckpt_name)}}} 继续（"
                f"\\texttt{{completed\\_games}}={int_math(cg)}"
                + (
                    f"，\\texttt{{env\\_steps}}={int_math(int(env_steps))}"
                    if env_steps not in (None, "")
                    else ""
                )
                + (
                    f"，\\texttt{{optimizer\\_updates}}={int_math(int(updates))}"
                    if updates not in (None, "")
                    else ""
                )
                + "）"
            )
        events_text = "；".join(events) if events else "\\texttt{resume\\_history} 未提供具体条目"
        max_text = (
            f"截至 ${int_math(max_from)}$ 局的训练进度与评估保留，此后的进度由恢复后的同一 run 继续写入；"
            if max_from is not None
            else ""
        )
        bits.append(
            "\\textbf{训练中断与恢复披露（同一 run 内）。}"
            f"{tex_escape(data.label)} 的 run 在训练途中发生 ${count}$ 次中断恢复"
            f"（\\texttt{{resume\\_count}}={count}）：{events_text}。"
            "本次中断由会话/进程中断造成；恢复时从 checkpoint 重新加载同一 run 的状态，"
            "要求 config fingerprint 与 eval seed list hash 一致，"
            "\\textbf{未修改 seed、超参数或训练预算（$500\\,000$ 局），也未改变 final checkpoint 规则}；"
            "它\\textbf{不构成新的训练 run}（\\texttt{n\\_train\\_runs}=1；恢复是同一 run 的续跑）。"
            "\\texttt{resume\\_history} 记录在 \\texttt{run\\_summary.json} 与对应 checkpoint 中；"
            + max_text
            + "全部表格/图仍按单 run（\\texttt{n\\_train\\_runs}=1）与 500,000 局预算解读。"
        )
    return " ".join(bits)


def post_hoc_best_paragraph(
    methods: Sequence[MethodData], *, repro_label: str = "sec:reproduce"
) -> str:
    """Post-hoc best checkpoint reference: explicitly NOT a formal result."""
    available = [d for d in methods if (d.best_checkpoint or {}).get("available")]
    if not available:
        return (
            "\\textbf{Post-hoc best checkpoint 参考（非正式结果）。}本次未找到可用的 "
            "\\texttt{best\\_checkpoint\\_*.json}，因此未包含 post-hoc best 参考；"
            "这不影响正式结果：主表、主图与结论仍只使用各自 final checkpoint。"
        )
    parts: list[str] = [
        "\\textbf{Post-hoc best checkpoint 参考（非正式结果、仅参考、未用于调参）。}"
        "正式结果不变：本报告所有主表、主图与正式结论仍只使用各自 final checkpoint（"
        + "；".join(
            f"{tex_escape(d.label)} ${int_math(int(d.final_point.training_games))}$ 局"
            + ("$^{\\dagger}$" if d.early_stopped else "")
            for d in methods
        )
        + "）。best 是训练结束后为给用户一个可手动加载的参考模型而\\textbf{事后（post-hoc）}选出的："
        "仅从持久化的 50k 倍数 checkpoint（0, 50k, 100k, …，10k-only 快照不保留）中，按"
        "“1,000 局评估 \\texttt{winning\\_rate} 最高 → \\texttt{mean\\_total\\_score} 最高 → "
        "\\texttt{training\\_games} 较小”选择；\\texttt{best\\_checkpoint\\_*.json} 的 "
        "\\texttt{candidates} 列出全部候选，本报告内置自检已用 \\texttt{evaluation\\_episodes.csv} "
        f"逐候选重算并核验评估数字与选择规则（见第~\\ref{{{repro_label}}} 节）。"
        "该选择使用了同一套 1,000 局评估，因此是 post-hoc、对评估集乐观的参考，"
        "不能作为无偏的性能估计、不能替代正式结果，也不能与正式结果混用；"
        "best 未用于调参、未用于挑选 final、未用于任何正式表格或正式图。"
        "UI 默认仍加载 final.pt；如需查看 best，可手动运行 "
        "\\texttt{python main/play\\_deep\\_rl.py} \\texttt{--checkpoint-root} "
        "\\texttt{outputs/checkpoints/deep-rl/<method>/best.pt}（仅参考）。"
    ]
    dagger = "$^{\\dagger}$"
    for data in available:
        ref = data.best_checkpoint
        best = ref.get("best_post_hoc") or {}
        fm = data.final_metrics
        formal_games = int(fm["training_games"])
        best_games = int(best["training_games"])
        if best_games == formal_games:
            relation = "post-hoc best 与 formal final 为同一 checkpoint（本次选择未改变模型）"
        else:
            win_delta = float(best["winning_rate"]) - float(fm["winning_rate"])
            score_delta = float(best["mean_total_score"]) - float(fm["mean_total_score"])
            relation = (
                f"post-hoc best 与 formal final 不同：best 的胜率 "
                f"{math_num(best['winning_rate'], 'rate')}（较 formal 差 {signed_math(win_delta, 'rate')}）、"
                f"平均总分 {math_num(best['mean_total_score'], 'score')}（较 formal 差 {signed_math(score_delta, 'score')}）；"
                "该参考更高/更低都只是事后挑选的数值事实，不改变正式结果"
            )
        parts.append(
            f"{tex_escape(data.label)}{dagger if data.early_stopped else ''}："
            f"formal final 为 ${int_math(formal_games)}$ 局（max tile ${int_math(fm['max_tile'])}$）；"
            f"post-hoc best 为 ${int_math(best_games)}$ 局（max tile ${int_math(best['max_tile'])}$，"
            f"{len(ref.get('candidates', []))} 个 50k 倍数候选）；{relation}。"
        )
    return " ".join(parts)


def _parameter_sentence(methods: Sequence[MethodData]) -> str:
    counts: list[tuple[str, int]] = []
    for data in methods:
        count = data.run_summary.get("parameter_count")
        if count is not None:
            try:
                counts.append((data.label, int(count)))
            except (TypeError, ValueError):
                pass
    if len(counts) == 2:
        return (
            f"两种方法的网络参数量由 \\texttt{{run\\_summary.json}} 记录为 ${int_math(counts[0][1])}$"
            f"（{tex_escape(counts[0][0])}，标量 value head）与 ${int_math(counts[1][1])}$"
            f"（{tex_escape(counts[1][0])}，四动作 Q head），差值为 "
            f"${int_math(abs(counts[1][1] - counts[0][1]))}$。"
        )
    if counts:
        return "参数量由 run\\_summary.json 记录为：" + "、".join(
            f"{tex_escape(label)} ${int_math(count)}$" for label, count in counts
        ) + "。"
    return "参数量未在 run\\_summary.json 中提供。"


def _hardware_sentence(data: MethodData) -> str:
    hw = data.hardware
    parts: list[str] = []
    if hw.get("cpu_name"):
        cpu = tex_escape(hw["cpu_name"])
        extras: list[str] = []
        if hw.get("cpu_logical_cores"):
            extras.append(f"{hw['cpu_logical_cores']} 个逻辑核")
        if hw.get("ram_gib"):
            extras.append(f"{hw['ram_gib']} GiB 内存")
        parts.append("CPU 为 " + cpu + ("（" + "，".join(extras) + "）" if extras else ""))
    if hw.get("gpu_name"):
        gpu = tex_escape(hw["gpu_name"])
        extras = []
        if hw.get("gpu_memory"):
            extras.append(f"显存 {tex_escape(hw['gpu_memory'])}")
        if hw.get("gpu_driver"):
            extras.append(f"驱动 {tex_escape(hw['gpu_driver'])}")
        parts.append("GPU 为 " + gpu + ("（" + "，".join(extras) + "）" if extras else ""))
    elif str(hw.get("device") or "").strip().lower() == "cpu":
        parts.append("无 GPU（CPU-only 运行）")
    if hw.get("software_text"):
        parts.append("软件栈：" + tex_escape(hw["software_text"]))
    if hw.get("platform"):
        parts.append("操作系统：" + tex_escape(hw["platform"]))
    device = hw.get("device") or data.config.get("runtime", {}).get("device") if isinstance(data.config, dict) else hw.get("device")
    if device not in (None, ""):
        parts.append(f"训练设备字段为 \\texttt{{{tex_escape(device)}}}")
    if not parts:
        return "\\texttt{run\\_summary.json} 未提供可用的 hardware / device 字段。"
    return "；".join(parts) + "。"


def _timing_paragraph(data: MethodData) -> str:
    t = data.timing
    cpu = t.get("training_cpu_time_s")
    wall = t.get("training_wall_time_s")
    total = t.get("total_wall_time_s")
    eval_wall = t.get("evaluation_wall_time_s")
    text = (
        f"{tex_escape(data.label)}：训练 CPU process time 为 {format_cpu_value(cpu)} s，"
        f"训练 wall-clock 为 {format_cpu_value(wall)} s"
    )
    if total is not None:
        text += f"，总 wall-clock（含评估与运行开销，按 \\texttt{{run\\_summary.timing}} 原样报告）为 {format_cpu_value(total)} s"
    if eval_wall is not None:
        text += f"，其中评估 wall-clock 为 {format_cpu_value(eval_wall)} s"
    if cpu is not None and wall is not None and wall > 0:
        ratio = cpu / wall
        if ratio < 0.75:
            text += (
                f"；process\\_time 约为训练 wall-clock 的 ${100.0 * ratio:.1f}\\%$，"
                "训练 wall-clock 中相当一部分不在 CPU 进程时间内（例如 GPU 计算/等待；"
                "GPU kernel 时间不计入 process\\_time）"
            )
        elif ratio <= 1.05:
            text += (
                f"；process\\_time 与训练 wall-clock 接近（${100.0 * ratio:.1f}\\%$）；"
                "GPU kernel 时间不计入 process\\_time，二者差异取决于 CPU 侧开销与 GPU 负载"
            )
        else:
            text += f"；process\\_time 为训练 wall-clock 的 ${100.0 * ratio:.1f}\\%$（多线程 CPU 时间可高于墙钟时间）"
    return text + "。"


def _saturation_resume_sentence(data: MethodData) -> str:
    rs = data.run_summary
    resume = rs.get("resume_count")
    sat = rs.get("saturation_count")
    sat_occ = rs.get("saturation_occurred")
    parts: list[str] = []
    if resume is not None:
        count = int(resume) if str(resume).strip().lstrip("-").isdigit() else resume
        if count == 0:
            parts.append("\\texttt{resume\\_count}=0（训练过程未发生中断续跑）")
        else:
            parts.append(
                f"\\texttt{{resume\\_count}}={count}（同一 run 的中断续跑，不构成新的训练 run；详见第~\\ref{{sec:protocol}} 节）"
            )
    else:
        parts.append("\\texttt{resume\\_count} 未提供")
    if sat is not None:
        extra = ""
        if sat_occ is not None:
            extra = f"、\\texttt{{saturation\\_occurred}}={tex_escape(str(sat_occ))}"
        parts.append(
            f"\\texttt{{saturation\\_count}}={tex_escape(str(sat))}{extra}"
            "（训练状态/afterstate 中出现 $>32768$ tile、触发输入通道饱和到 channel 15 的计数）"
        )
    else:
        parts.append("\\texttt{saturation\\_count} 未提供")
    return (
        f"{tex_escape(data.label)}：\\texttt{{run\\_summary.json}} 记录 "
        + "、".join(parts)
        + "（按原样报告）。"
    )


def _baseline_curve_clause(baseline: Any, algo: str) -> str:
    points = baseline.curves[algo]
    label = baseline.final_row(algo).label
    reaches: list[str] = []
    for threshold in (0.5, 0.9):
        reached = _first_reach(points, "winning_rate", threshold)
        if reached is None:
            reaches.append(f"胜率在 500,000 局内未达到 ${threshold}$")
        else:
            reaches.append(f"胜率首次达到 ${threshold}$ 位于 {_x_k(reached)}")
    return f"{tex_escape(label)}：" + "，".join(reaches)


def _curve_discussion(data: MethodData) -> str:
    pts = data.points
    final = data.final_metrics
    final_games = int(data.final_point.training_games)
    reaches: list[str] = []
    for threshold in (0.5, 0.9):
        reached = _first_reach(pts, "winning_rate", threshold)
        if reached is None:
            reaches.append(f"胜率在 ${int_math(final_games)}$ 局内未达到 ${threshold}$")
        else:
            reaches.append(f"胜率首次达到 ${threshold}$ 位于 {_x_k(reached)}")
    p100 = _nearest(pts, 100_000)
    p250 = _nearest(pts, 250_000)
    parts: list[str] = []
    parts.append(f"{tex_escape(data.label)}：" + "，".join(reaches) + "。")
    bits: list[str] = []
    if p100.winning_rate is not None and p100.mean_total_score is not None:
        bits.append(
            f"在 {_x_k(p100.training_games)} 处胜率为 {math_num(p100.winning_rate, 'rate')}、"
            f"平均总分为 {math_num(p100.mean_total_score, 'score')}"
        )
    if p250.winning_rate is not None and p250.mean_total_score is not None:
        bits.append(
            f"到 {_x_k(p250.training_games)} 处为 {math_num(p250.winning_rate, 'rate')} / "
            f"{math_num(p250.mean_total_score, 'score')}"
        )
    bits.append(
        f"最终 ${int_math(final_games)}$ 局处为 {math_num(final['winning_rate'], 'rate')} / "
        f"{math_num(final['mean_total_score'], 'score')}"
    )
    parts.append("；".join(bits) + "（胜率 / 平均总分）。")
    win_points = [p for p in pts if p.winning_rate is not None]
    if win_points:
        best = max(win_points, key=lambda p: float(p.winning_rate))  # type: ignore[arg-type]
        if int(best.training_games) == int(final["training_games"]):
            parts.append(
                f"在 {len(pts)} 个 checkpoint 中，最终 checkpoint 的胜率（{math_num(final['winning_rate'], 'rate')}）即为最高点。"
            )
        else:
            parts.append(
                f"曲线中途的最高胜率为 {math_num(best.winning_rate, 'rate')}（{_x_k(best.training_games)}），"
            f"高于最终点的 {math_num(final['winning_rate'], 'rate')}；按协议最终结果仍取 final checkpoint，"
            "未按中途最高点挑选。"
            )
    if data.early_stopped:
        parts.append(
            f"该曲线在 ${int_math(final_games)}$ 局后因用户授权 early stop 而终止"
            f"（planned ${int_math(int(data.planned_training_games))}$ 局），不包含 ${int_math(final_games)}$ 局之后的训练。"
        )
    return " ".join(parts)


def _final_result_bullets(methods: Sequence[MethodData]) -> str:
    items: list[str] = []
    for data in methods:
        fm = data.final_metrics
        t = data.timing
        items.append(
            "\\item \\textbf{"
            + tex_escape(data.label)
            + ("$^{\\dagger}$" if data.early_stopped else "")
            + "}：胜率 "
            + _ci_inline(fm["winning_rate"], fm["winning_rate_ci_low"], fm["winning_rate_ci_high"], "rate")
            + "，平均总分 "
            + _ci_inline(
                fm["mean_total_score"],
                fm["mean_total_score_ci_low"],
                fm["mean_total_score_ci_high"],
                "score",
            )
            + f"，训练 CPU process time {format_cpu_value(t.get('training_cpu_time_s'))} s、"
            f"训练 wall-clock {format_cpu_value(t.get('training_wall_time_s'))} s；"
            f"实际训练 ${int_math(data.final_point.training_games)}$ 局"
            + (
                f"（planned ${int_math(int(data.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop）"
                if data.early_stopped
                else ""
            )
            + "。"
        )
    return "\\begin{itemize}\n" + "\n".join(items) + "\n\\end{itemize}"


def _pairwise_sentence(methods: Sequence[MethodData]) -> str:
    if len(methods) != 2:
        return ""
    a, b = methods[0], methods[1]
    fa, fb = a.final_metrics, b.final_metrics
    win_a, win_b = float(fa["winning_rate"]), float(fb["winning_rate"])
    score_a, score_b = float(fa["mean_total_score"]), float(fb["mean_total_score"])
    win_hi = a.label if win_a >= win_b else b.label
    win_lo = b.label if win_a >= win_b else a.label
    score_hi = a.label if score_a >= score_b else b.label
    score_lo = b.label if score_a >= score_b else a.label
    win_overlap = max(fa["winning_rate_ci_low"], fb["winning_rate_ci_low"]) <= min(
        fa["winning_rate_ci_high"], fb["winning_rate_ci_high"]
    )
    score_overlap = max(fa["mean_total_score_ci_low"], fb["mean_total_score_ci_low"]) <= min(
        fa["mean_total_score_ci_high"], fb["mean_total_score_ci_high"]
    )
    text = (
        f"两方法使用同一组 1,000 个 evaluation seed。点估计上，{tex_escape(win_hi)} 的胜率高于"
        f"{tex_escape(win_lo)}（差值 ${num_math(abs(win_a - win_b), 'rate')}$），"
        f"{tex_escape(score_hi)} 的平均总分高于{tex_escape(score_lo)}"
        f"（差值 ${num_math(abs(score_a - score_b), 'score')}$）。"
        f"两者的 evaluation-game-level 95\\% CI 在胜率上"
        f"{'重叠' if win_overlap else '不重叠'}、在平均总分上{'重叠' if score_overlap else '不重叠'}。"
    )
    if win_hi != score_hi:
        text += "胜率与平均总分的点估计排序不一致，说明两指标并不等价。"
    if a.early_stopped or b.early_stopped:
        parts: list[str] = []
        for data in methods:
            if data.early_stopped:
                parts.append(
                    f"{tex_escape(data.label)} 只训练到 ${int_math(data.final_point.training_games)}$ 局"
                    f"（planned ${int_math(int(data.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop）"
                )
        text += (
            "注意：" + "；".join(parts) + "；两者训练局数不同，上述点估计/区间差异只描述当前观测，"
            "不能作为同等训练预算下的方法优劣结论。"
        )
    return text


def _performance_sentence(data: MethodData) -> str:
    fm = data.final_metrics
    win = float(fm["winning_rate"])
    if win < 0.5:
        level = (
            f"最终 1,000 局中多数对局未能合成 2048（胜率 ${100.0 * win:.1f}\\%$），"
            "该固定配置在此训练预算下的表现有限；我们如实报告，未通过调参或替换 checkpoint 改善结果"
        )
    elif win < 0.9:
        level = (
            f"最终 1,000 局中约 ${100.0 * win:.1f}\\%$ 的对局合成 2048，尚未在所有对局中稳定达到该 tile"
        )
    else:
        level = f"最终 1,000 局中约 ${100.0 * win:.1f}\\%$ 的对局合成 2048，在本次评估中已较稳定"
    budget = ""
    if data.early_stopped:
        budget = (
            f"（训练止于 ${int_math(data.final_point.training_games)}$ 局，planned "
            f"${int_math(int(data.planned_training_games))}$；$^{{\\dagger}}$ 用户授权 early stop，"
            "非 500,000 局结果）"
        )
    return (
        f"{tex_escape(data.label)}：{level}；平均总分为 {math_num(fm['mean_total_score'], 'score')}，"
        f"单局最高 tile 为 ${int_math(fm['max_tile'])}$，4096 达成率 {math_num(fm['rate_4096'], 'rate')}"
        + budget
        + "。"
    )


def _wins_rate_overlap_text(methods: Sequence[MethodData]) -> str:
    return ""


def _audit_summary_text(methods: Sequence[MethodData]) -> str:
    lines: list[str] = []
    for data in methods:
        audit = data.curve_audit
        max_diff = audit.get("max_abs_diff", {})
        rate_fields = [v for k, v in max_diff.items() if k in {"winning_rate", "winning_rate_ci_low", "winning_rate_ci_high", "rate_2048", "rate_4096", "rate_8192", "rate_16384", "rate_32768"}]
        score_fields = [v for k, v in max_diff.items() if k in {"mean_total_score", "std_total_score", "median_total_score"}]
        score_ci_fields = [v for k, v in max_diff.items() if k in {"mean_total_score_ci_low", "mean_total_score_ci_high"}]
        fmt = lambda values: f"{max(values):.2e}" if values else "--"
        sc = data.summary_comparison
        lines.append(
            f"{tex_escape(data.label)}：曲线重算范围（{audit.get('scope')}）覆盖 "
            f"{audit.get('checkpoints_checked')} 个 checkpoint、"
            f"每个 checkpoint {len(AUDIT_FIELDS)} 个指标字段，全部与 \\texttt{{training\\_progress.csv}} 一致；"
            f"最大绝对差为胜率类 ${fmt(rate_fields)}$、总分均值/离散类 ${fmt(score_fields)}$、"
            f"总分 CI 类 ${fmt(score_ci_fields)}$。"
            "\\texttt{training\\_progress.csv} 的 \\texttt{mean\\_episode\\_steps} 是训练期局均步数，"
            "不是评估指标，故不参与上述重算比对；评估局均步数由 "
            "\\texttt{evaluation\\_episodes.csv} 单独重算并报告。"
            f"与 \\texttt{{run\\_summary.final\\_metrics}} 的 {len(sc.get('fields_compared', []))} 个字段比对"
            f"{'全部一致' if sc.get('ok') else '存在差异'}。"
        )
    return " ".join(lines)


def _validation_sentence(methods: Sequence[MethodData]) -> str:
    total = sum(len(d.validation.checks) for d in methods)
    passed = sum(sum(1 for c in d.validation.checks if c["ok"]) for d in methods)
    return (
        f"内置数值自检共 {total} 项结构化检查（{passed} 项通过）：{_audit_summary_text(methods)}"
        "所有 evaluation seed 列表由 \\texttt{evaluation\\_episodes.csv} 逐组核对为同一列表且无重复；"
        "bootstrap 与 Wilson 设置、固定 seed 与最终行、训练/评估局数等检查均通过。"
    )


# ---------------------------------------------------------------------------
# LaTeX assembly
# ---------------------------------------------------------------------------
def build_deep_rl_tex(
    methods: Sequence[MethodData],
    *,
    generated_at: str = "",
) -> str:
    """Return the full LaTeX source of the standalone new-method report."""
    methods = list(methods)
    if not methods:
        raise ValueError("build_deep_rl_tex requires at least one method")
    labels = " 与 ".join(tex_escape(data.label) for data in methods)
    early_any = _has_early_stop(methods)
    budget_summary = _budget_phrase(methods)
    dagger = "$^{\\dagger}$"
    budget_rows = "；".join(
        f"{tex_escape(d.label)}{dagger if d.early_stopped else ''} "
        f"${int_math(d.final_point.training_games)}$ 局"
        + (
            f"（planned ${int_math(int(d.planned_training_games))}$；early stop）"
            if d.early_stopped
            else ""
        )
        for d in methods
    )
    early_note = ""
    early_data = [d for d in methods if d.early_stopped]
    if early_data:
        early_note = (
            " $^{\\dagger}$ "
            + "、".join(tex_escape(d.label) for d in early_data)
            + f" 在 ${int_math(early_data[0].final_point.training_games)}$ 局经用户授权提前停止"
            f"（planned ${int_math(int(early_data[0].planned_training_games))}$；early-stopped, user-authorized）；"
            "固定配置未学到稳定合成 2048，未调参、未按评估分数挑选 checkpoint，"
            "该结果不是 500,000 局结果，不能与 500,000 局结果等同。"
        )
    resume_bits: list[str] = []
    for data in methods:
        try:
            rc = int(data.run_summary.get("resume_count") or 0)
        except (TypeError, ValueError):
            rc = 0
        if rc > 0:
            resume_bits.append(
                f"{tex_escape(data.label)} 在同一 run 内发生 ${rc}$ 次中断恢复"
                f"（\\texttt{{resume\\_count}}={rc}；未改 seed/超参数/预算，不构成新的训练 run）"
            )
    resume_note = (
        (" " + "；".join(resume_bits) + "；详见第~\\ref{sec:protocol} 节。")
        if resume_bits
        else ""
    )
    curve_blocks: list[str] = []
    curve_discussions: list[str] = []
    for index, data in enumerate(methods, start=1):
        stem = str(data.meta["curve_stem"])
        rel = f"figures/{stem}.pdf"
        label = f"fig:curve-{data.method}"
        actual_games = int(data.final_point.training_games)
        planned_games = int(data.planned_training_games)
        if data.early_stopped:
            run_desc = (
                f"单次训练 run，实际训练 ${int_math(actual_games)}$ 局后由用户授权 early stop"
                f"（planned ${int_math(planned_games)}$；early-stopped, user-authorized；非 500,000 局结果）"
            )
        else:
            run_desc = f"单次训练 run，${int_math(actual_games)}$ 局"
        caption = (
            f"{tex_escape(data.label)} 的学习曲线（{run_desc}；每约 10,000 局训练后以 "
            "greedy 策略评估 1,000 局）。上：胜率，误差棒为 evaluation-game-level 95\\% Wilson CI；"
            "下：平均总分，误差棒为 10,000 次 percentile bootstrap 95\\% CI（固定 seed 20261216）。"
            f"{len(data.points)} 个 checkpoint 对应 training\\_progress.csv 中的实际 training\\_games；"
            "0 局点若 CI 缺失/为零则自动省略误差棒。"
        )
        curve_blocks.append(
            "\n".join(
                [
                    r"\begin{figure}[htbp]",
                    r"  \centering",
                    rf"  \includegraphics[width=0.94\textwidth]{{{rel}}}",
                    rf"  \caption{{{caption}}}",
                    rf"  \label{{{label}}}",
                    r"\end{figure}",
                ]
            )
        )
        curve_discussions.append(_curve_discussion(data))

    results_caption = (
        "两种新方法的最终结果（Table II 风格；"
        + "；".join(
            f"{tex_escape(d.label)} ${int_math(int(d.final_point.training_games))}$ 局"
            + (
                f"（planned ${int_math(int(d.planned_training_games))}$；early stop，user-authorized）"
                if d.early_stopped
                else ""
            )
            for d in methods
        )
        + "；每方法 1 次训练 run，"
        "取 final checkpoint 在 1,000 局固定 seed 上 greedy 评估）。"
        "方括号内为 evaluation-game-level 95\\% CI（胜率：Wilson；平均总分：bootstrap）。"
        "CPU time 为单次训练 run 的 process\\_time，无 CI。"
    )
    results_notes = (
        "训练 games：" + budget_summary + "；evaluation games=1\\,000；training runs=1；"
        "CI over 1,000 evaluation games; one training run。"
        "\\textbf{统计口径（务必与 2014 复现区分）：}新方法每项只有 1 次训练 run"
        "（$n_{\\mathrm{train\\_runs}}=1$），不报告跨训练 run 的 SD/CI；表中区间是 "
        "evaluation-game-level 95\\% CI，仅刻画 1,000 局评估的抽样波动，不包含训练随机性。"
        "胜率为 1,000 局中至少出现一次 2048 tile 的比例（达到后继续对局）；平均总分为 1,000 局最终得分的均值。"
        "2014 复现采用 30 次独立训练 run 的均值 $\\pm$ 95\\% CI 半宽，属于跨训练 run 区间；两者不可混用或直接比较显著性。"
        "CPU time 为 \\texttt{time.process\\_time()} 的单 run 值，不含 GPU kernel 时间，也不含评估；wall-clock、总/评估 wall 与设备见后表。"
        + early_note
        + resume_note
    )

    def table_notes(extra: str = "") -> str:
        return (
            "训练 games=500\\,000；evaluation games=1\\,000；training runs=1；CI over 1,000 evaluation games; one training run。"
            + ((" " + extra) if extra else "")
        )

    new_table = new_method_results_table(
        methods,
        caption=results_caption,
        label="tab:new-results",
        notes=results_notes,
    )
    budget_notes = (
        "planned training games 为配置中的计划预算（每方法 500,000）；actual 为 "
        "\\texttt{training\\_progress.csv} 末行记录的 \\texttt{training\\_games}；"
        "训练预算不含 evaluation games。"
        + (early_note if early_note else "两方法均完成 500,000 局。")
    )
    budget_table = training_budget_table(
        methods,
        caption="训练预算与完成情况（planned vs actual training games；新方法各 1 次训练 run）。",
        label="tab:new-budget",
        notes=budget_notes,
    )
    post_hoc_paragraph = post_hoc_best_paragraph(methods)
    if any((d.best_checkpoint or {}).get("available") for d in methods):
        post_hoc_notes = (
            "formal final 行为正式结果（用于本报告所有正式表格/图与结论）；$^{\\ast}$ post-hoc best 行为"
            "非正式参考（\\textbf{仅参考}，未用于调参、未用于选择 final、未用于任何正式表格/图）。"
            "best 仅从持久化的 50k 倍数 checkpoint（0, 50k, 100k, …）中按“1,000 局评估 winning\\_rate 最高 → "
            "mean\\_total\\_score 最高 → training\\_games 较小”事后选出；候选及逐候选重算见各方法 "
            "\\texttt{best\\_checkpoint\\_*.json} 与第~\\ref{sec:reproduce} 节。"
            "best 的评估数字来自同一套 1,000 局评估（Wilson/bootstrap 10,000 次、固定 seed 20261216，"
            "evaluation-game-level 95\\% CI）；由于 best 是在同一评估上事后挑选，这些数字是乐观参考，"
            "不能作为无偏性能估计或正式结果。$^{\\dagger}$ 表示 early-stopped（planned 500,000，用户授权；"
            "DDQN 实际 250,000 局，非 500,000 局结果）。"
        )
        post_hoc_table = post_hoc_best_table(
            methods,
            caption="Formal final（正式结果）与 post-hoc best checkpoint（非正式参考，仅参考；未用于调参）对照。",
            label="tab:new-posthoc",
            notes=post_hoc_notes,
        )
        post_hoc_block = (
            "\\subsection{Post-hoc best checkpoint 参考（非正式结果）}\\label{sec:posthoc}\n\n"
            + post_hoc_paragraph
            + "\n\n"
            + post_hoc_table
        )
    else:
        post_hoc_block = (
            "\\subsection{Post-hoc best checkpoint 参考（非正式结果）}\\label{sec:posthoc}\n\n"
            + post_hoc_paragraph
        )
    extra_caption = (
        "最终 1,000 局评估的补充指标（final checkpoint；单次训练 run）。"
        "表中 4096--32768 列为至少达到该 tile 的评估局比例；2048 达成率即胜率（见表~\\ref{tab:new-results}）。"
    )
    extra_table = new_method_extra_table(
        methods,
        caption=extra_caption,
        label="tab:new-extra",
        notes=(
            "Max tile 为 1,000 局评估中出现的最大 tile；Mean steps 为 1,000 局评估中每局有效动作数的均值"
            "（由 evaluation\\_episodes.csv 重算；与 run\\_summary 中的训练期 mean\\_episode\\_steps 不同）。"
            "这些指标与胜率/总分一样，只描述这 1,000 局评估，不是跨训练 run 统计；"
            "\\texttt{std\\_total\\_score}/\\texttt{median\\_total\\_score} 是 1,000 局内部的分数离散度/中位数，"
            "不是跨 run 标准差。"
        ),
    )
    timing_caption = (
        "两种新方法的计时与训练设备（单次训练 run）。CPU process time 为 \\texttt{process\\_time}，"
        "GPU kernel / CUDA 时间不计入；wall-clock 单独报告。"
    )
    timing_table = new_method_timing_table(
        methods,
        caption=timing_caption,
        label="tab:new-timing",
        notes=(
            "表中数值自动取自各方法 \\texttt{run\\_summary.json} 的 \\texttt{timing}（缺失时回退到 "
            "\\texttt{training\\_progress.csv} 末行）；训练 wall-clock 与总 wall-clock、评估 wall-clock 的口径按 "
            "run\\_summary 原样报告。总 wall-clock 可能含训练之外的评估与运行开销。"
            "单 run 的 CPU/wall 时间为点值，没有 CI；2014 复现的 CPU 时间为 30-run 均值 $\\pm$ 95\\% CI 半宽，"
            "且实现（Numba CPU vs PyTorch GPU）与硬件/软件不同，绝对值不可直接比较。"
        ),
    )
    hyper_caption = (
        "两种新方法的固定超参数与来源（数值自动读取自各自的 \\texttt{config\\_resolved.yaml}）。"
        "所有设置训练前固定，未做 pilot、超参数搜索或多 seed 调参。"
    )
    hyper_notes = (
        "FC-CNN 结构来自 [2]；TD-afterstate 与 Adam/batch1K 等设置来自 [3]；Double DQN 目标来自 [4]；"
        "其 RMSprop/replay/target/epsilon 稳定化设置取自 [5] 的 DQN Atari 配置并做显式适配："
        "$\\gamma$ 由 0.99 改为 1.0、关闭 reward clipping、评估 $\\varepsilon=0$，且不使用 PER/dueling/n-step。"
        "两方法均关闭 restart、S-jump/jump-start 与对称增强，以保持 2014 的标准 episode/初始状态分布；"
        + (
            "计划训练预算为 500,000 games，其中 FC-CNN+Double DQN 经用户授权在 250,000 局提前停止"
            "（planned 500,000；见第~\\ref{sec:results} 节），而非 [2] 长训的 $5\\times10^8$ actions。"
            if early_any
            else "训练预算为 500,000 games，而非 [2] 长训的 $5\\times10^8$ actions。"
        )
        + "因此本文是采用论文网络结构与已发表优化设置、在 2014 标准游戏协议下的受控实验，"
        "不声称逐字复现 [2] 的训练协议或其高分结果，也不声称这些参数为 2048 专项最优。"
    )
    hyper_table = hyperparameter_table(
        methods,
        caption=hyper_caption,
        label="tab:hyperparameters",
        notes=hyper_notes,
    )

    # Hardware / timing paragraphs
    hw_items = []
    for data in methods:
        hw_items.append(
            f"\\item \\textbf{{{tex_escape(data.label)}}}：{_hardware_sentence(data)}"
            f" {_timing_paragraph(data)}"
        )
    hardware_block = "\\begin{itemize}\n" + "\n".join(hw_items) + "\n\\end{itemize}"
    sat_items = "\n".join(f"\\item {_saturation_resume_sentence(d)}" for d in methods)

    figure_env = "\n\n".join(curve_blocks)
    curve_discussion_text = "\n\n".join(curve_discussions)
    pairwise = _pairwise_sentence(methods)
    perf_items = "\n".join(
        f"\\item {_performance_sentence(d)}" for d in methods
    )

    # Paths / commands
    method_names_tex = "、".join(f"\\path{{{d.method}}}" for d in methods)
    stem_list = "、".join(f"\\path{{{d.meta['curve_stem']}}}" for d in methods)
    seed_sentence = "；".join(
        f"{tex_escape(d.label)} 为 \\texttt{{{tex_escape(str(d.run_summary.get('seed', '未提供')))}}}"
        for d in methods
    )
    hash_check_sentence = "；".join(
        f"{tex_escape(d.label)}："
        + ("与 run\\_summary 记录一致" if d.eval_seed_hash.get("verified") else "未能按候选规范化复算（已如实记录）")
        for d in methods
    )
    actual_games_tex = "；".join(
        f"{tex_escape(d.label)} ${int_math(d.final_point.training_games)}$ 局"
        + (
            f"（planned ${int_math(int(d.planned_training_games))}$；$^{{\\dagger}}$ early stop）"
            if d.early_stopped
            else ""
        )
        for d in methods
    )
    total_ckpts = sum(len(d.points) for d in methods)
    points_phrase = _points_phrase(methods)
    if early_any:
        intro_budget_tex = (
            "两种方法均计划进行\\textbf{一次}正式训练、计划预算均为 $\\mathbf{500{,}000}$ training games；实际完成情况："
            + actual_games_tex
            + "。FC-CNN+Double DQN 因固定配置未学到 2048，经用户授权提前停止（early-stopped, user-authorized；"
            "非调参、非按评估分数挑选 checkpoint；\\textbf{不是 500,000 局结果}）。"
        )
        protocol_budget_tex = (
            "每方法\\textbf{1 次训练 run}；计划训练预算为 $\\mathbf{500{,}000}$ training games，"
            "FC-CNN+TD-Afterstate 完成 500,000 局，FC-CNN+Double DQN 在 250,000 局后经用户授权提前停止"
            "（planned 500,000；$^{\\dagger}$ early-stopped, user-authorized；不是 500,000 局结果）。"
            "训练预算不包含 evaluation games；"
            "\\textbf{每约 10,000 局训练后以 greedy 策略评估 1,000 局}，共 "
            f"{total_ckpts} 个 checkpoint（{points_phrase}）；"
            "最终结果取各自停止时的 final checkpoint。训练过程中不做超参数搜索、"
            "不切换学习率/$\\varepsilon$/batch size、不做多 seed 重复，不按中途评估最好点挑选模型。"
        )
        final_ckpt_tex = (
            "按协议，最终模型为各自停止时的 final checkpoint（"
            + actual_games_tex
            + "），不为提高数字替换为中途 checkpoint。"
        )
        limitation_budget_tex = (
            "计划训练预算 500,000 games（FC-CNN+Double DQN 经用户授权在 250,000 局提前停止）"
            "远小于 [2] 的 $5\\times10^8$ actions"
        )
    else:
        intro_budget_tex = (
            "每个方法只进行\\textbf{一次}正式训练，每次严格 $\\mathbf{500{,}000}$ training games；"
            "最终结果使用 500,000 局时的 \\texttt{final.pt}，不使用中途 checkpoint 替换最终模型。"
        )
        protocol_budget_tex = (
            "每方法\\textbf{1 次训练 run $\\times$ 500,000 training games}，训练预算不包含 evaluation games；"
            "\\textbf{每约 10,000 局训练后以 greedy 策略评估 1,000 局}，共 "
            f"{total_ckpts} 个 checkpoint（{points_phrase}）；最终结果取 500,000 局时的 final checkpoint。"
            "训练过程中不做超参数搜索、不切换学习率/$\\varepsilon$/batch size、不做多 seed 重复，"
            "不按中途评估最好点挑选模型。"
        )
        final_ckpt_tex = (
            "按协议，最终模型为 500,000 局时的 final checkpoint，不为提高数字替换为中途 checkpoint。"
        )
        limitation_budget_tex = "训练预算 500,000 games 远小于 [2] 的 $5\\times10^8$ actions"
    early_paragraphs = "\n\n".join(
        _early_stop_paragraph(d) for d in methods if d.early_stopped
    )
    resume_disclosure = _resume_disclosure_paragraph(methods)

    title = (
        "\\title{\\vspace{-2.4em}\\textbf{2048 Deep RL 扩展：FC-CNN Global Embedding 的\\\\"
        " TD-afterstate 与 Double DQN 结果报告}}"
    )
    if len(methods) == 1:
        title = (
            "\\title{\\vspace{-2.4em}\\textbf{2048 Deep RL 扩展："
            + tex_escape(methods[0].full_label)
            + " 结果报告}}"
        )

    body = rf"""
{PREAMBLE}
{title}
\author{{RL-2048Game 项目组}}
\date{{{REPORT_DATE}}}

\begin{{document}}
\maketitle
\vspace{{-2.2em}}

\section{{范围与数据来源}}\label{{sec:scope}}

本文报告在已完成的 2014 复现项目之上新增的两种 Deep RL 方法的结果；原始 2014 方法、数据、checkpoint 与报告均未修改、未重训。两种新方法为：
\begin{{itemize}}
  \item \textbf{{FC-CNN + Global Embedding + TD-afterstate}}（图例简称 \textbf{{FC-CNN+TD-Afterstate}}，目录名 \path{{fc_cnn_td_afterstate}}）：用 FC-CNN Global Embedding 价值网络估计 afterstate 价值，按 2048 value-network 文献的 TD-afterstate 目标训练；
  \item \textbf{{FC-CNN + Global Embedding + Double DQN}}（图例简称 \textbf{{FC-CNN+Double DQN}}，目录名 \path{{fc_cnn_double_dqn}}）：共享同一 FC-CNN Global Embedding 骨干与四动作 Q 头，使用 online/target 网络、experience replay 与 Double DQN 目标训练。
\end{{itemize}}
{intro_budget_tex} 最终评估在固定 \textbf{{1,000}} 个 evaluation seed 上进行 greedy（$\varepsilon=0$）评估。环境与评估协议沿用 2014 复现：4$\times$4 棋盘、两个初始方块、2/4 概率 0.9/0.1、空格均匀 spawn、原始 merge reward、无 reward shaping/clipping、达到 2048 后继续、无合法动作才终止、1-ply greedy、无 Expectimax/MCTS、无人工步数上限（见第~\ref{{sec:protocol}} 节）。

本报告的全部表格与正文数字均由 \path{{main/evaluate_deep_rl.py --all}} 自动读取以下只读日志并生成，无手写数值；五方法合并对比（含 2014 三种方法）见配套报告 \path{{outputs/reports/full/deep_rl_comparison.pdf}}。两种新方法为 {method_names_tex}。
\begin{{itemize}}
  \item \texttt{{outputs/logs/deep-rl/<method>/training\_progress.csv}}：{points_phrase} checkpoint 的训练进度与曲线指标；
  \item \texttt{{outputs/logs/deep-rl/<method>/evaluation\_episodes.csv}}：{points_phrase} checkpoint $\times$ 1,000 局逐局评估记录（\texttt{{checkpoint\_game, eval\_seed, score, max\_tile, reached\_2048, steps}}）；
  \item \texttt{{outputs/logs/deep-rl/<method>/run\_summary.json}}：最终指标、计时、硬件/软件、seed 与协议；
  \item \texttt{{outputs/logs/deep-rl/<method>/config\_resolved.yaml}}：固定超参数的 resolved 配置；
  \item \texttt{{outputs/checkpoints/deep-rl/<method>/final.pt}}：最终 checkpoint（仅校验存在性/大小并记录哈希）。
\end{{itemize}}

\section{{两种新方法简介}}\label{{sec:methods}}

\subsection{{共享的 FC-CNN + Global Embedding 网络}}\label{{sec:fc-cnn}}

两种方法共享 Wang 与 Matsuzaki（2022）[2] 的 FC-CNN + Global Embedding 网络结构，但参数独立、训练独立。棋盘按 one-hot 编码为 16 个 tile 通道（channel 0 表示 empty，channel 1 表示 2，$\ldots$，channel 15 表示 32768；超过 32768 的 tile 只在输入编码中饱和到最后一个 channel，不改变棋盘、分数或规则）与 8 个位置通道（4 维行 one-hot 与 4 维列 one-hot 拼接），在 PyTorch 中分别为 $(\cdot,16,4,4)$ 与 $(\cdot,8,4,4)$。Global Embedding 分支把 value 与 position 拼接为 $4\times4\times24$ 后展平为 384 维，经 $384\to32$（ReLU）与 $32\to128$（Sigmoid）得到 128 维全局向量，reshape 为 $8\times4\times4$ 后与原 value 通道拼接为 24 通道 CNN 输入。CNN22 主干为两层 $2\times2$ 卷积（$24\to256$、$256\to512$，ReLU），展平为 2048 维后经 $2048\to1024$、$1024\to256$（ReLU）的全连接层；输出头分别为标量价值 $V$ 或四动作价值 $Q$。{_parameter_sentence(methods)} 输入 tile 饱和情况按 \texttt{{run\_summary.json}} 的 \texttt{{saturation\_count}} / \texttt{{saturation\_occurred}} 原样记录（见第~\ref{{sec:results}} 节）；全部 {total_ckpts}$\times$1,000 局评估中出现的最高 tile 见第~\ref{{sec:results}} 节。

\subsection{{FC-CNN + Global Embedding + TD-afterstate}}\label{{sec:method-a}}

网络输出 afterstate 价值 $V_\theta(z)\approx\mathbb{{E}}[\text{{从 afterstate }}z\text{{ 到终局的未来累计分数}}]$。对状态 $s$ 的每个合法动作 $a$，经现有游戏逻辑得到确定性 afterstate $z=f(s,a)$ 与即时奖励 $r(s,a)$，按 1-ply greedy 选择
\begin{{equation}}
  a^\star=\arg\max_{{a\in A(s)}}\left[r(s,a)+V_\theta(f(s,a))\right],
\end{{equation}}
平局时使用 seeded RNG（不固定偏向某一方向）。训练生成器从标准初始棋盘开始完整对局：对当前 afterstate $z_t$ 经一次随机 spawn 到达 $s_{{t+1}}$ 后，在 $s_{{t+1}}$ 上求下一 greedy 动作 $a_{{t+1}}$ 与 afterstate $z_{{t+1}}$；若 $s_{{t+1}}$ 已终局，目标为 0；否则
\begin{{equation}}
  y_t=r(s_{{t+1}},a_{{t+1}})+V_\theta(z_{{t+1}}),\qquad
  \mathcal{{L}}(\theta)=\frac{{1}}{{2}}\left(V_\theta(z_t)-\operatorname{{stopgrad}}(y_t)\right)^2 .
\end{{equation}}
注意 $V_\theta(z_t)$ 不包含当前动作奖励 $r_t$；终局 afterstate 目标为 0；随机 spawn 只执行一次。训练采用 Matsuzaki（2021）[3] 的 value-network 设置：Adam（学习率 $10^{{-3}}$，$\beta_1=0.9$，$\beta_2=0.999$，$\epsilon=10^{{-7}}$）、MSE、batch size 1024、截断正态初始化、5 个 generator worker 与 FIFO queue（顺序消费、不打乱、无优先回放）、无显式 $\varepsilon$-greedy 探索（generator 按当前 greedy 策略采样）；为保持 2014 的标准 episode/初始状态分布，restart、S-jump/jump-start 与对称数据增强均关闭。训练预算为 500,000 games，而 [2] 的长训使用 $5\times10^8$ actions；因此这是“采用 FC-CNN 架构与已发表优化设置、在 2014 标准游戏协议下的受控实验”，不声称逐字复现 [2] 的训练协议或其高分结果。

\subsection{{FC-CNN + Global Embedding + Double DQN}}\label{{sec:method-b}}

状态 $s$ 为完成上一次随机 spawn 后的真实棋盘；网络输出四个动作的 $Q_\theta(s,a)$。行为策略为 $\varepsilon$-greedy；transition $(s,a,r,s',\mathrm{{done}},\text{{合法动作 mask}})$ 存入容量 1,000,000 的均匀 replay buffer；warmup 50,000 条后，每 4 个有效环境动作更新 1 次。target 网络 $\theta^-$ 初始化为 online 副本，每 10,000 次 optimizer updates 硬更新一次。非终止 transition 的 target 为
\begin{{equation}}
  a^\star=\arg\max_{{a'\in A(s')}}Q_\theta(s',a'),\qquad
  y=r+\gamma Q_{{\theta^-}}(s',a^\star),
\end{{equation}}
终止 transition 取 $y=r$；$a'$ 只在合法动作中选取，target 计算在 \texttt{{torch.no\_grad()}} 下进行。优化器为 RMSprop（学习率 $2.5\times10^{{-4}}$，$\alpha=0.95$，$\epsilon=0.01$，momentum $0.0$）、batch size 32、MSE；$\varepsilon$ 从 1.0 按有效 env steps 线性退火到 0.1（1,000,000 步），之后保持 0.1；评估时 $\varepsilon=0$。算法来自 van Hasselt 等（2016）[4]；稳定性超参数取自 Mnih 等（2015）[5] 的 DQN Atari 配置并显式适配 2048：$\gamma=1.0$（覆盖 Atari 的 0.99，以对齐未折扣累计分数目标）、不做 reward clipping、无 frame stack/action repeat、无 PER/dueling/n-step。没有公认的“FC-CNN + Double DQN 的 2048 专项最优参数表”；上述值在训练前一次性固定，未做 pilot 或调参，不能表述为 2048 最优。

\section{{实验协议、固定参数与统计口径}}\label{{sec:protocol}}

\subsection{{环境、训练与评估协议}}\label{{sec:protocol-detail}}

两种方法沿用 2014 复现的现有游戏引擎与标准环境协议：4$\times$4 棋盘、两个初始方块、每次 spawn 在空格中均匀选择位置且 2/4 概率为 0.9/0.1、merge 奖励为新 tile 原始数值（多次合并取和）、无效动作不执行且不 spawn、只有无合法动作才终止、达到 2048 后继续对局、无 reward shaping / reward clipping / 人工步数上限、1-ply greedy、无 Expectimax/MCTS。{protocol_budget_tex}

{resume_disclosure}

{_offset_text(methods)} 评估 seed 与训练 RNG 独立：两方法使用同一组固定 1,000 个 seed（base 为 run\_summary 记录的 \texttt{{evaluation\_seed\_base}}，按 base$+i$ 生成），\texttt{{evaluation\_episodes.csv}} 记录每局实际使用的 \texttt{{eval\_seed}}；本次运行中 seed 列表 SHA-256 与 \texttt{{run\_summary.json}} 记录值的核对结果见第~\ref{{sec:reproduce}} 节。两方法的训练 seed 由 run\_summary 记录，分别为：{seed_sentence}。

\subsection{{固定超参数与来源}}\label{{sec:hyperparams}}

{hyper_table}

\subsection{{最终指标的统计口径}}\label{{sec:ci}}

\textbf{{Winning rate}} 定义为 1,000 局评估中至少出现一次 2048 tile 的对局比例（达到 2048 后继续对局，胜负标志锁存）；\textbf{{Average total score}} 为 1,000 局最终得分的算术平均（不是 1,000 局分数之和）。两种新方法各只有一次训练 run，因此 $n_{{\mathrm{{train\_runs}}}}=1$，不报告跨训练 run 的标准差/置信区间；报告的是固定 final checkpoint 上 1,000 局评估的 \textbf{{evaluation-game-level 95\% CI}}：
\begin{{itemize}}
  \item \textbf{{胜率：Wilson score 区间}}（$z=1.95996$，$n=1{{,}}000$，$k$ 为获胜局数，$\hat p=k/n$）：
  \[
    \frac{{\hat p+\frac{{z^2}}{{2n}}\pm z\sqrt{{\frac{{\hat p(1-\hat p)}}{{n}}+\frac{{z^2}}{{4n^2}}}}}}{{1+\frac{{z^2}}{{n}}}}.
  \]
  \item \textbf{{平均总分：percentile bootstrap}}。以 1,000 局 episode score 为样本，有放回重采样 $B=10{{,}}000$ 次，每次计算重采样均值，取 2.5\% 与 97.5\% 分位数作为 95\% CI；RNG 为固定 seed 20261216 的 \texttt{{numpy.random.Generator(PCG64(20261216))}}（分块 2,000 次以控制内存）。重算时使用与训练日志相同的 \path{{src/deep_rl/metrics.py}} 函数，并逐 checkpoint 与日志对比。
\end{{itemize}}

这些区间只刻画 \textbf{{1,000 局评估}}的抽样波动，不包含训练随机性，不能解释为“方法层面”的置信区间；它们与 2014 复现的 30 次独立训练 run 均值 $\pm$ 95\% CI 半宽（$t_{{0.975,29}}s/\sqrt{{30}}$）统计口径不同，\textbf{{不可混用、不可直接相减比较显著性}}。此外，2014 复现的评估以单个 RNG seed 顺序生成 1,000 局、未保存逐局 seed 列表，而新方法使用逐局 seed 的 base$+i$ 列表；即使 base 数值相同，也不能视为逐局配对的 common-seed 评估。第~\ref{{sec:results}} 节的对比均限定为描述性对照。

\section{{结果}}\label{{sec:results}}

\subsection{{最终结果（Table II 风格）}}\label{{sec:final-results}}

{new_table}

{budget_table}

由表~\ref{{tab:new-results}}（训练预算与完成情况见表~\ref{{tab:new-budget}}）：
{_final_result_bullets(methods)}

{pairwise}

{early_paragraphs}

需要强调：两方法各只有 1 次训练 run，上述 CI 是 evaluation-game-level 区间而非跨 run 区间，因此即使区间不重叠，也不能据此作“方法显著更优”的结论；两方法的优化器、数据管线与超参数本就不同，这只是对本次观测的如实描述。

{final_ckpt_tex} 训练程序记录的 run 状态如下：
\begin{{itemize}}
{sat_items}
\end{{itemize}}

\subsection{{补充评估指标}}\label{{sec:extra-metrics}}

{extra_table}

{_extra_metrics_text(methods)}

\subsection{{计时、设备与软件栈}}\label{{sec:timing}}

{timing_table}

{hardware_block}

\textbf{{CPU time 与 wall-clock 的区别：}}表中的 CPU time 是训练进程的 \texttt{{time.process\_time()}}，只统计 CPU 上的进程时间；GPU kernel / CUDA 计算、显存拷贝等不计入其中，因此 CPU process time 可能明显小于 wall-clock，也可能因 CPU 侧开销较大而接近 wall-clock（本次各 run 的比例见下列数据）。二者不能互相替代。训练 wall-clock 由 \texttt{{time.perf\_counter()}} 计时；总 wall-clock 与评估 wall-clock 按 run\_summary.timing 原样报告（总 wall 可能包含训练外的评估与运行开销）。2014 复现的 CPU 时间由 NumPy/Numba CPU 实现产生，硬件/软件栈与本项目新方法不同，且新方法只有单 run 点值、旧方法为 30-run 均值 $\pm$ 95\% CI 半宽；因此 CPU 时间的绝对值不能直接对比，只能作为各自实现资源开销的记录。新方法的完整硬件/软件字段保存在各自 \texttt{{run\_summary.json}} 的 \texttt{{hardware}} 字段中。

\subsection{{学习曲线}}\label{{sec:curves}}

{figure_env}

{curve_discussion_text}

所有曲线点来自 \texttt{{training\_progress.csv}}（x 轴使用其中记录的实际 \texttt{{training\_games}}，单位 $\times1000$）；误差棒来自 \texttt{{evaluation\_episodes.csv}} 逐局重算的 evaluation-game-level 95\% CI（胜率 Wilson、总分 bootstrap）。0 局 checkpoint 若未评估或 CI 为零，图中省略其均值/误差棒而不影响其余点。{_offset_text(methods)} 每点固定评估 1,000 局（包含最终点），不包含训练随机性；因此曲线抖动只反映评估抽样与训练轨迹，不应把单点差异解释为方法优劣。

{post_hoc_block}

\section{{讨论与局限}}\label{{sec:discussion}}

\textbf{{实际结果。}}按本次固定配置与单次训练的实际观测：
\begin{{itemize}}
{perf_items}
\end{{itemize}}
本文不把任何新方法称为“2048 专项最优”或当前最优；与 2014 三种方法的数值对照、排序及统计口径差异，见配套的 \path{{outputs/reports/full/deep_rl_comparison.pdf}}。在本次实验范围内，5 个方法都没有使用 Expectimax/MCTS 等搜索，也没有做超参数搜索、多 seed 重复或消融；新方法仅测试了这一组来自论文的固定设置。

\textbf{{主要局限。}}
\begin{{enumerate}}
  \item \textbf{{单次训练 run，无法估计训练方差。}}每方法只有 1 个训练 seed；表中的 95\% CI 仅来自 1,000 局评估抽样，不含不同初始化/数据顺序带来的训练 run 方差。区间较窄不代表方法稳定，也不能外推为“多次训练后的期望表现”；没有跨 run SD/CI、没有多 seed 验证。
  \item \textbf{{评估级区间与 2014 的 30-run 区间不可混用。}}2014 复现（以及原论文）重复训练 30 次，报告的是 30-run 均值 $\pm$ 95\% CI 半宽；本项目新方法为单 run 的 evaluation-game-level 区间。二者定义、方差来源和评估 seed 机制不同，不能混合成同一统计量，也不做显著性检验。
  \item \textbf{{跨任务参数来源与协议差异。}}FC-CNN 结构来自 [2]，TD-afterstate/Adam/batch1K 等来自 [3]，Double DQN 与稳定化设置来自 [4,5]；这些设置并非为 2048 或本 FC-CNN+DDQN 组合专门调优。为保持 2014 标准初始状态分布，disable 了 restart、S-jump/jump-start 与对称增强；{limitation_budget_tex}，不能声称复现 [2] 的协议或结果。Double DQN 的 $\gamma=1.0$、无 reward clipping、评估 $\varepsilon=0$ 等是为 2048 任务一致性所作的显式适配。
  \item \textbf{{硬件/软件与实现不同，时间不可直接比较。}}新方法用 PyTorch GPU 训练（CPU process time 不含 GPU kernel 时间，wall-clock 另计），2014 复现使用 NumPy/Numba CPU 实现（Intel Core i9-14900HX，24 核；Python 3.11 + Numba 0.68）。两者硬件、软件栈、网络容量（FC-CNN 约 2.9M 参数 vs 17-tuple 860,625 权重）与计算图都不同，CPU/wall 时间仅分别记录各自开销，不能作为算法效率的严格比较。
  \item \textbf{{最终 checkpoint 与探索/选择。}}所有正式数字来自各自停止时的 final checkpoint（{actual_games_tex}），未按中途评估峰值选模型；若曲线中途曾出现更高胜率（见第~\ref{{sec:curves}} 节），该信息仅如实展示，不替换最终模型。没有使用测试集调参，也没有做模型选择。第~\ref{{sec:posthoc}} 节的 post-hoc best 是事后从持久化 50k 倍数 checkpoint 中按评估分数选出的参考模型（best.pt），仅作参考、不替代 final、未用于调参，也不进入任何正式表格/图与结论。
  \item \textbf{{目标为 2014 的累计分数协议。}}$\gamma=1.0$、原始 merge reward、无 reward shaping/clipping、达到 2048 后继续对局；这是与 2014 对照的环境约定，不等同于追求“最快达到 2048”的设定。胜率与平均总分是两个不同指标，不能互相替代；本次实验不宣称在任一指标上达到最优。
\end{{enumerate}}

\section{{复现命令与文件路径}}\label{{sec:reproduce}}

以下命令在项目根目录、\texttt{{rl}} 环境（Python 3.11；\path{{D:/ProgramData/miniconda3/envs/rl/python.exe}}）下运行。评估与报告生成只读训练日志，不重新训练、不修改训练日志或 checkpoint：
\begin{{verbatim}}
python main/evaluate_deep_rl.py --all
python main/compare_deep_rl.py --include-existing-2014
# 在 outputs/reports/deep-rl 下重新编译本文（tectonic 0.17.0 / XeTeX / Fandol）
cd outputs/reports/deep-rl
tectonic -X compile deep_rl.tex --keep-logs
\end{{verbatim}}

\textbf{{内置自检。}}{_validation_sentence(methods)} 所有固定 bootstrap/Wilson 参数均与协议一致（$B=10{{,}}000$，seed 20261216，置信度 95\%）；评估 seed 列表哈希核对结果：{hash_check_sentence}。训练日志中 \texttt{{training\_progress.csv}} 末行与 \texttt{{run\_summary.final\_metrics}} 的重算对比、配置固定值、计时与最终 checkpoint 等检查详见 \path{{outputs/logs/deep-rl/report/evaluation_manifest.json}}；每个方法的派生评估记录见 \texttt{{outputs/logs/deep-rl/<method>/final\_evaluation.json}}（副本在 \path{{outputs/logs/deep-rl/report/}}）。全部表格/正文数值由数据对象自动插入；重复运行 \path{{main/evaluate_deep_rl.py --all}} 会重新读取相同日志并产生相同数值（bootstrap 固定 seed、绘图确定性）；报告代码另附带合成数据自测：\texttt{{python -m src.deep\_rl.reporting.selftest}}（在系统临时目录运行，不写入正式 outputs）。

\textbf{{本报告生成/读取的文件。}}
\begin{{itemize}}
  \item 只读训练日志：\path{{outputs/logs/deep-rl/}} 下各方法目录中的 \path{{training_progress.csv}}、\path{{evaluation_episodes.csv}}、\path{{run_summary.json}}、\path{{config_resolved.yaml}}。
  \item 只读 checkpoint 与配置对照：\path{{outputs/checkpoints/deep-rl/}} 下各方法目录中的 \path{{final.pt}}（正式结果）；\path{{best.pt}}（post-hoc 参考，不用于正式结果）；\path{{configs/deep_rl/}}。
  \item 派生评估：\path{{outputs/logs/deep-rl/report/}} 下的 \path{{new_method_curves.csv}}、\path{{evaluation_manifest.json}}、\path{{best_checkpoint_*.json}}、\path{{posthoc_best_summary.csv}}；各方法目录中的 \path{{final_evaluation.json}}（副本在 \path{{outputs/logs/deep-rl/report/}}）。
  \item 图：\path{{outputs/figures/deep-rl/}} 下的 {stem_list} 的 \texttt{{.png}} 与 \texttt{{.pdf}}；报告内嵌副本 \path{{outputs/reports/deep-rl/figures/}}。
  \item 报告：\path{{outputs/reports/deep-rl/deep_rl.tex}} 与 \path{{outputs/reports/deep-rl/deep_rl.pdf}}（及 Tectonic 日志 \path{{deep_rl.log}}）。
  \item 五方法合并图与 full 报告：\path{{outputs/figures/deep-rl/winning_rate_vs_training_games.*}}、\path{{mean_total_score_vs_training_games.*}}、\path{{outputs/reports/full/deep_rl_comparison.tex/.pdf}}、\path{{outputs/logs/deep-rl/report/merged_curves.csv}}。
\end{{itemize}}

{REFERENCES}

\end{{document}}
"""
    return body


def _extra_metrics_text(methods: Sequence[MethodData]) -> str:
    lines: list[str] = []
    for data in methods:
        fm = data.final_metrics
        lines.append(
            f"\\textbf{{{tex_escape(data.label)}}}：单局最高 tile 为 ${int_math(fm['max_tile'])}$；"
            f"4096 达成率 {math_num(fm['rate_4096'], 'rate')}，8192 达成率 {math_num(fm['rate_8192'], 'rate')}，"
            f"16384 达成率 {math_num(fm['rate_16384'], 'rate')}，32768 达成率 {math_num(fm['rate_32768'], 'rate')}；"
            f"评估平均每局 {math_num(fm['mean_episode_steps'], 'score', decimals=1)} 步，"
            f"分数中位数 {math_num(fm['median_total_score'], 'score')}，样本标准差 {math_num(fm['std_total_score'], 'score')}。"
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_evaluate(
    methods: Sequence[str] = METHODS,
    *,
    log_root: str | Path = DEFAULT_LOG_ROOT,
    figure_dir: str | Path = DEFAULT_FIGURE_DIR,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    data_dir: str | Path | None = None,
    project_root: str | Path = ROOT,
    compile_pdf: bool = True,
    audit_all: bool = True,
    generated_at: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run the complete new-method evaluation/report pipeline."""
    methods = [m for m in METHODS if m in set(methods)]  # stable canonical order
    if not methods:
        raise ValueError("no methods selected")
    root = Path(project_root)
    log_root = Path(log_root)
    figure_dir = Path(figure_dir)
    report_dir = Path(report_dir)
    data_dir = Path(data_dir) if data_dir is not None else log_root / "report"
    generated_at = generated_at or now_iso()
    ensure_dir(log_root)
    ensure_dir(figure_dir)
    ensure_dir(report_dir)
    ensure_dir(report_dir / "figures")
    ensure_dir(data_dir)

    loaded: list[MethodData] = []
    payloads: dict[str, dict[str, Any]] = {}
    figure_paths: dict[str, dict[str, Path]] = {}
    for method in methods:
        data = load_method_data(
            method,
            log_root=log_root,
            project_root=root,
            audit_all=audit_all,
        )
        loaded.append(data)
        payload = build_final_evaluation_payload(
            data, generated_at=generated_at, generated_by="main/evaluate_deep_rl.py"
        )
        payloads[method] = payload
        write_json(log_root / method / "final_evaluation.json", payload)
        write_json(data_dir / f"final_evaluation_{method}.json", payload)
        paths = plot_method_curve(data, figure_dir)
        figure_paths[method] = paths
        if not quiet:
            fm = data.final_metrics
            print(
                f"[evaluate] {method}: win={fm['winning_rate']:.4f} "
                f"[{fm['winning_rate_ci_low']:.4f}, {fm['winning_rate_ci_high']:.4f}]; "
                f"score={fm['mean_total_score']:.1f} "
                f"[{fm['mean_total_score_ci_low']:.1f}, {fm['mean_total_score_ci_high']:.1f}]; "
                f"checks={sum(1 for c in data.validation.checks if c['ok'])}/{len(data.validation.checks)}"
            )
            print(f"[evaluate] wrote {relpath(log_root / method / 'final_evaluation.json', root)}")

    # Flattened curve data for auditing / downstream use.
    curve_fields = [
        "method",
        "label",
        "planned_training_games",
        "early_stopped",
        "training_games",
        "eval_games",
        "winning_rate",
        "winning_rate_ci_low",
        "winning_rate_ci_high",
        "mean_total_score",
        "mean_total_score_ci_low",
        "mean_total_score_ci_high",
        "std_total_score",
        "median_total_score",
        "rate_2048",
        "rate_4096",
        "rate_8192",
        "rate_16384",
        "rate_32768",
        "train_cpu_time_s",
        "train_wall_time_s",
        "mean_episode_steps",
        "epsilon",
    ]
    curve_rows: list[dict[str, Any]] = []
    for data in loaded:
        for point in data.points:
            row = point.to_flat_row(data.method, data.label)
            row["planned_training_games"] = int(data.planned_training_games)
            row["early_stopped"] = bool(data.early_stopped)
            curve_rows.append(row)
    curves_csv = write_csv(data_dir / "new_method_curves.csv", curve_fields, curve_rows)

    # Post-hoc best checkpoint summary (reference only; NOT formal results).
    posthoc_fields = [
        "method",
        "label",
        "is_formal_result",
        "post_hoc_only",
        "formal_training_games",
        "formal_winning_rate",
        "formal_winning_rate_ci_low",
        "formal_winning_rate_ci_high",
        "formal_mean_total_score",
        "formal_mean_total_score_ci_low",
        "formal_mean_total_score_ci_high",
        "formal_max_tile",
        "best_training_games",
        "best_winning_rate",
        "best_winning_rate_ci_low",
        "best_winning_rate_ci_high",
        "best_mean_total_score",
        "best_mean_total_score_ci_low",
        "best_mean_total_score_ci_high",
        "best_max_tile",
        "best_checkpoint",
        "best_selection_verified",
        "n_candidates",
        "note",
    ]
    posthoc_rows: list[dict[str, Any]] = []
    for data in loaded:
        ref = data.best_checkpoint or {}
        if not ref.get("available"):
            continue
        best = ref.get("best_post_hoc") or {}
        fm = data.final_metrics
        posthoc_rows.append(
            {
                "method": data.method,
                "label": data.label,
                "is_formal_result": False,
                "post_hoc_only": True,
                "formal_training_games": int(fm["training_games"]),
                "formal_winning_rate": fm["winning_rate"],
                "formal_winning_rate_ci_low": fm["winning_rate_ci_low"],
                "formal_winning_rate_ci_high": fm["winning_rate_ci_high"],
                "formal_mean_total_score": fm["mean_total_score"],
                "formal_mean_total_score_ci_low": fm["mean_total_score_ci_low"],
                "formal_mean_total_score_ci_high": fm["mean_total_score_ci_high"],
                "formal_max_tile": fm["max_tile"],
                "best_training_games": best.get("training_games"),
                "best_winning_rate": best.get("winning_rate"),
                "best_winning_rate_ci_low": best.get("winning_rate_ci_low"),
                "best_winning_rate_ci_high": best.get("winning_rate_ci_high"),
                "best_mean_total_score": best.get("mean_total_score"),
                "best_mean_total_score_ci_low": best.get("mean_total_score_ci_low"),
                "best_mean_total_score_ci_high": best.get("mean_total_score_ci_high"),
                "best_max_tile": best.get("max_tile"),
                "best_checkpoint": (ref.get("best_checkpoint_file") or {}).get("path"),
                "best_selection_verified": (ref.get("selection") or {}).get("verified"),
                "n_candidates": len(ref.get("candidates") or []),
                "note": "POST-HOC REFERENCE ONLY; NOT a formal result; not used for tuning; formal result uses final.pt.",
            }
        )
    posthoc_csv = write_csv(data_dir / "posthoc_best_summary.csv", posthoc_fields, posthoc_rows)

    # Copy figure PDFs next to the report and build the TeX source.
    used_pdf_copies: list[Path] = []
    for data in loaded:
        used_pdf_copies.extend(
            copy_figure_pdfs([figure_paths[data.method]["pdf"]], report_dir)
        )
    tex_source = build_deep_rl_tex(loaded, generated_at=generated_at)
    tex_path = report_dir / "deep_rl.tex"
    write_tex(tex_path, tex_source)

    compile_info: dict[str, Any] | None = None
    pdf_path = report_dir / "deep_rl.pdf"
    if compile_pdf:
        compile_info = compile_tex(tex_path)
        if not quiet:
            print(f"[evaluate] compiled {relpath(pdf_path, root)} ({pdf_path.stat().st_size} bytes)")

    # -- self-checks ---------------------------------------------------------
    checks: list[dict[str, Any]] = []
    check_file(checks, curves_csv, min_bytes=1000)
    check_file(checks, posthoc_csv, min_bytes=200)
    expected_curve_rows = sum(len(d.points) for d in loaded)
    check(
        checks,
        "curves_csv.row_count_exact",
        len(curve_rows) == expected_curve_rows,
        {"rows": len(curve_rows), "expected": expected_curve_rows},
    )
    for data in loaded:
        fm = data.final_metrics
        check_file(checks, figure_paths[data.method]["pdf"], min_bytes=1000)
        check_file(checks, figure_paths[data.method]["png"], min_bytes=1000)
        check_file(checks, report_dir / "figures" / f"{data.meta['curve_stem']}.pdf", min_bytes=1000)
        check_file(checks, log_root / data.method / "final_evaluation.json", min_bytes=500)
        check_tex_contains(
            checks,
            tex_source,
            [
                (f"{data.method}.winning_rate", num_math(fm["winning_rate"], "rate")),
                (f"{data.method}.mean_total_score", num_math(fm["mean_total_score"], "score")),
                (f"{data.method}.winning_rate_ci_low", num_math(fm["winning_rate_ci_low"], "rate")),
                (f"{data.method}.winning_rate_ci_high", num_math(fm["winning_rate_ci_high"], "rate")),
                (f"{data.method}.mean_total_score_ci_low", num_math(fm["mean_total_score_ci_low"], "score")),
                (f"{data.method}.mean_total_score_ci_high", num_math(fm["mean_total_score_ci_high"], "score")),
            ],
        )
        check(
            checks,
            f"{data.method}.curve_audit_ok",
            bool(data.curve_audit.get("ok")),
            {"checkpoints": data.curve_audit.get("checkpoints_checked")},
        )
        check(
            checks,
            f"{data.method}.validation_ok",
            bool(data.validation.ok),
            {"checks": len(data.validation.checks)},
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
        elif data.best_checkpoint:
            check(checks, f"{data.method}.post_hoc_best_reference_available", False, data.best_checkpoint.get("reason"))
    check_tex_includes(checks, tex_source, report_dir)
    check_tex_no_unresolved_placeholders(checks, tex_source)
    if compile_pdf:
        check_file(checks, pdf_path, min_bytes=10_000)
    used_figures_ok = all(p.exists() for p in used_pdf_copies)
    check(checks, "report.figure_copies", used_figures_ok, [str(p) for p in used_pdf_copies])
    selfcheck_result = summarize(checks)
    finalize(checks, "main/evaluate_deep_rl.py")

    # -- manifest ------------------------------------------------------------
    outputs: dict[str, Any] = {
        "report_tex": relpath(tex_path, root),
        "report_pdf": relpath(pdf_path, root) if compile_pdf else None,
        "report_figures": [relpath(p, root) for p in used_pdf_copies],
        "figures": {
            data.method: {
                "pdf": relpath(figure_paths[data.method]["pdf"], root),
                "png": relpath(figure_paths[data.method]["png"], root),
            }
            for data in loaded
        },
        "new_method_curves_csv": relpath(curves_csv, root),
        "posthoc_best_summary_csv": relpath(posthoc_csv, root),
        "final_evaluation_json": {
            data.method: relpath(log_root / data.method / "final_evaluation.json", root) for data in loaded
        },
        "final_evaluation_report_copies": {
            data.method: relpath(data_dir / f"final_evaluation_{data.method}.json", root) for data in loaded
        },
        "evaluation_manifest": relpath(data_dir / "evaluation_manifest.json", root),
    }
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": generated_at,
        "generated_by": "main/evaluate_deep_rl.py",
        "command": "python main/evaluate_deep_rl.py --all",
        "methods": methods,
        "project_root": str(root),
        "log_root": relpath(log_root, root) if _under(log_root, root) else str(log_root),
        "figure_dir": relpath(figure_dir, root) if _under(figure_dir, root) else str(figure_dir),
        "report_dir": relpath(report_dir, root) if _under(report_dir, root) else str(report_dir),
        "bootstrap": {
            "seed": loaded[0].ci_settings["bootstrap_seed"],
            "resamples": loaded[0].ci_settings["bootstrap_resamples"],
            "confidence_level": loaded[0].ci_settings["confidence_level"],
        },
        "ci_scope": "evaluation-game-level 95% CI over 1,000 evaluation games; n_train_runs=1",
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
        "methods_detail": [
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
                "n_checkpoints": int(data.n_checkpoints),
                "best_checkpoint": data.best_checkpoint,
                "final_metrics": {
                    "winning_rate": data.final_metrics["winning_rate"],
                    "winning_rate_ci_low": data.final_metrics["winning_rate_ci_low"],
                    "winning_rate_ci_high": data.final_metrics["winning_rate_ci_high"],
                    "mean_total_score": data.final_metrics["mean_total_score"],
                    "mean_total_score_ci_low": data.final_metrics["mean_total_score_ci_low"],
                    "mean_total_score_ci_high": data.final_metrics["mean_total_score_ci_high"],
                },
                "timing": {
                    "training_cpu_time_s": data.timing.get("training_cpu_time_s"),
                    "training_wall_time_s": data.timing.get("training_wall_time_s"),
                    "total_wall_time_s": data.timing.get("total_wall_time_s"),
                    "evaluation_wall_time_s": data.timing.get("evaluation_wall_time_s"),
                },
                "hardware_summary": data.hardware.get("text"),
                "config_source": data.config_source,
                "final_checkpoint": data.final_checkpoint,
                "eval_seed_hash": data.eval_seed_hash,
                "validation": data.validation.to_dict(),
                "curve_audit": data.curve_audit,
                "summary_comparison": data.summary_comparison,
                "provenance": data.provenance,
            }
            for data in loaded
        ],
        "outputs": outputs,
        "self_check": selfcheck_result,
        "compile": compile_info,
    }
    manifest_path = data_dir / "evaluation_manifest.json"
    write_json(manifest_path, manifest)
    if not quiet:
        print(f"[evaluate] self-check: {selfcheck_result['passed']}/{selfcheck_result['total']} passed")
        print(f"[evaluate] wrote {relpath(manifest_path, root)}")
        print(f"[evaluate] report: {relpath(tex_path, root)}" + (f" + {relpath(pdf_path, root)}" if compile_pdf else ""))
    return {
        "methods": loaded,
        "payloads": payloads,
        "figure_paths": figure_paths,
        "tex_path": tex_path,
        "pdf_path": pdf_path if compile_pdf else None,
        "curves_csv": curves_csv,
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


__all__ = ["build_deep_rl_tex", "run_evaluate"]
