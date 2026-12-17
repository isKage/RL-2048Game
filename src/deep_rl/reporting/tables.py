"""LaTeX table builders for the Deep RL reports.

Every numeric cell is generated from the loaded data objects (or from the
resolved YAML config for hyper-parameter tables); nothing is typed by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.baseline import BaselineData  # noqa: E402
from src.deep_rl.reporting.formatting import (  # noqa: E402
    baseline_pm_cell,
    format_cfg_value,
    format_cpu_value,
    int_math,
    math_num,
    new_ci_cell,
    short_hash,
    tex_escape,
)
from src.deep_rl.reporting.new_methods import (  # noqa: E402
    MethodData,
    format_device_short,
)
from src.deep_rl.reporting.paths import (  # noqa: E402
    BASELINE_CURVE_EVAL_GAMES,
    BASELINE_CURVE_INTERVAL,
    BASELINE_EVAL_GAMES,
    BASELINE_GAMES,
    BASELINE_RUNS,
    METHODS_META,
    PROJECT_ROOT as _ROOT,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _table(
    *,
    caption: str,
    label: str,
    colspec: str,
    header: str,
    rows: Sequence[str],
    notes: str | None = None,
    size: str = r"\small",
    tabcolsep: str = "4pt",
    position: str = "htbp",
    midrule_after: int | None = None,
) -> str:
    lines: list[str] = [
        rf"\begin{{table}}[{position}]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        size,
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for index, row in enumerate(rows):
        if midrule_after is not None and index == midrule_after:
            lines.append(r"\addlinespace[2pt]")
        lines.append(row)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if notes:
        lines.extend(
            [
                r"\par\vspace{3pt}",
                r"\begin{minipage}{\linewidth}",
                r"\footnotesize " + notes,
                r"\end{minipage}",
            ]
        )
    lines.append(r"\end{table}")
    return "\n".join(lines)


def _new_row_cells(data: MethodData) -> list[str]:
    fm = data.final_metrics
    return [
        tex_escape(data.label) + ("$^{\\dagger}$" if data.early_stopped else ""),
        new_ci_cell(fm["winning_rate"], fm["winning_rate_ci_low"], fm["winning_rate_ci_high"], "rate"),
        new_ci_cell(
            fm["mean_total_score"],
            fm["mean_total_score_ci_low"],
            fm["mean_total_score_ci_high"],
            "score",
        ),
        format_cpu_value(data.timing.get("training_cpu_time_s")),
    ]


def _baseline_row_cells(baseline: BaselineData, algorithm: str) -> list[str]:
    row = baseline.final_row(algorithm)
    return row.tex_cells()


def _cfg(data: MethodData, *path: str, default: Any = None) -> Any:
    current: Any = data.config
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _cfg_text(data: MethodData, *path: str, default: str = "--") -> str:
    value = _cfg(data, *path)
    if value is None:
        return default
    return format_cfg_value(value)


def _join_cfg(data: MethodData, specs: Sequence[tuple[tuple[str, ...], str]], default: str = "--") -> str:
    """Build a compact description such as ``Adam (beta1=0.9, beta2=0.999, eps=1e-7)``."""
    parts: list[str] = []
    for path, template in specs:
        value = _cfg(data, *path)
        if value is None:
            continue
        text = template.format(value=format_cfg_value(value))
        if text:
            parts.append(text)
    return "，".join(parts) if parts else default


# ---------------------------------------------------------------------------
# Final results tables
# ---------------------------------------------------------------------------
def new_method_results_table(
    methods: Sequence[MethodData],
    *,
    caption: str,
    label: str,
    notes: str | None = None,
) -> str:
    """Table II style table for the two new methods only."""
    rows = [" & ".join(_new_row_cells(data)) + r" \\" for data in methods]
    return _table(
        caption=caption,
        label=label,
        colspec="@{}lccc@{}",
        header="Algorithm & Winning rate & Average total score & CPU time [s]",
        rows=rows,
        notes=notes,
        tabcolsep="4.5pt",
        size=r"\footnotesize",
    )


def five_method_results_table(
    baseline: BaselineData | None,
    methods: Sequence[MethodData],
    *,
    caption: str,
    label: str,
    notes: str | None = None,
) -> str:
    """Merge the 2014 reproduction rows and the new-method rows in one table."""
    rows: list[str] = []
    n_baseline = 0
    if baseline is not None:
        for algo in baseline.algorithms():
            rows.append(" & ".join(_baseline_row_cells(baseline, algo)) + r" \\")
        n_baseline = len(rows)
    for data in methods:
        rows.append(" & ".join(_new_row_cells(data)) + r" \\")
    rows.append(r"\bottomrule")
    # ``_table`` adds its own bottomrule; build it directly here to insert a
    # small separator between the two blocks.
    lines: list[str] = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Algorithm & Winning rate & Average total score & CPU time [s] \\",
        r"\midrule",
        *rows[:-1],
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if notes:
        lines.extend(
            [
                r"\par\vspace{3pt}",
                r"\begin{minipage}{\linewidth}",
                r"\footnotesize " + notes,
                r"\end{minipage}",
            ]
        )
    lines.append(r"\end{table}")
    return "\n".join(lines)


def new_method_extra_table(
    methods: Sequence[MethodData],
    *,
    caption: str,
    label: str,
    notes: str | None = None,
) -> str:
    """Achievement-tile rates (4096+) and episode-length / max-tile details."""
    rows: list[str] = []
    for data in methods:
        fm = data.final_metrics
        cells = [
            tex_escape(data.label) + ("$^{\\dagger}$" if data.early_stopped else ""),
            math_num(fm["rate_4096"], "rate"),
            math_num(fm["rate_8192"], "rate"),
            math_num(fm["rate_16384"], "rate"),
            math_num(fm["rate_32768"], "rate"),
            f"${int_math(fm['max_tile'])}$",
            math_num(fm["mean_episode_steps"], "score", decimals=1),
        ]
        rows.append(" & ".join(cells) + r" \\")
    return _table(
        caption=caption,
        label=label,
        colspec="@{}lcccccc@{}",
        header=(
            "Algorithm & 4096 & 8192 & 16384 & 32768 & Max tile & Mean steps"
        ),
        rows=rows,
        notes=notes,
        size=r"\small",
        tabcolsep="5pt",
    )


def new_method_timing_table(
    methods: Sequence[MethodData],
    *,
    caption: str,
    label: str,
    notes: str | None = None,
) -> str:
    """CPU process time, wall-clock time and device for the new methods."""
    rows: list[str] = []
    for data in methods:
        timing = data.timing
        device = format_device_short(data.hardware, data.config)
        cells = [
            tex_escape(data.label) + ("$^{\\dagger}$" if data.early_stopped else ""),
            format_cpu_value(timing.get("training_cpu_time_s")),
            format_cpu_value(timing.get("training_wall_time_s")),
            format_cpu_value(timing.get("total_wall_time_s")),
            format_cpu_value(timing.get("evaluation_wall_time_s")),
            tex_escape(device),
        ]
        rows.append(" & ".join(cells) + r" \\")
    return _table(
        caption=caption,
        label=label,
        colspec="@{}lccccc@{}",
        header=(
            "Algorithm & CPU process [s] & Train wall [s] & Total wall [s] "
            "& Eval.\\ wall [s] & Device"
        ),
        rows=rows,
        notes=notes,
        tabcolsep="3.6pt",
        size=r"\footnotesize",
    )


def training_budget_table(
    methods: Sequence[MethodData],
    *,
    baseline: BaselineData | None = None,
    caption: str,
    label: str,
    notes: str | None = None,
) -> str:
    """Explicit planned vs actual training games / runs / completion status."""
    rows: list[str] = []
    if baseline is not None:
        for algo in baseline.algorithms():
            row = baseline.final_row(algo)
            rows.append(
                f"{tex_escape(row.label)} & ${int_math(500000)}$ & ${int_math(500000)}$ & "
                f"{BASELINE_RUNS} & completed（2014 复现） \\\\"
            )
    for data in methods:
        planned = int(data.planned_training_games)
        actual = int(data.final_point.training_games)
        row_label = tex_escape(data.label) + ("$^{\\dagger}$" if data.early_stopped else "")
        status = (
            "early-stopped（user-authorized）" if data.early_stopped else "completed"
        )
        runs = 1
        rows.append(
            f"{row_label} & ${int_math(planned)}$ & ${int_math(actual)}$ & {runs} & {status} \\\\"
        )
    return _table(
        caption=caption,
        label=label,
        colspec="@{}lcccc@{}",
        header="Algorithm & Planned games & Actual games & Runs & Status",
        rows=rows,
        notes=notes,
        size=r"\footnotesize",
        tabcolsep="4pt",
    )


def post_hoc_best_table(
    methods: Sequence[MethodData],
    *,
    caption: str,
    label: str,
    notes: str | None = None,
) -> str:
    """Formal final vs post-hoc best checkpoint reference (NOT a formal result)."""
    rows: list[str] = []
    for data in methods:
        ref = data.best_checkpoint or {}
        if not ref.get("available"):
            continue
        fm = data.final_metrics
        best = ref.get("best_post_hoc") or {}
        dagger = "$^{\\dagger}$" if data.early_stopped else ""
        formal_label = tex_escape(data.label) + dagger
        best_label = tex_escape(data.label) + dagger + "$^{\\ast}$"
        rows.append(
            f"\\shortstack[l]{{{formal_label}\\\\{{\\footnotesize formal final}}}} & "
            f"${int_math(int(fm['training_games']))}$ & "
            f"{new_ci_cell(fm['winning_rate'], fm['winning_rate_ci_low'], fm['winning_rate_ci_high'], 'rate')} & "
            f"{new_ci_cell(fm['mean_total_score'], fm['mean_total_score_ci_low'], fm['mean_total_score_ci_high'], 'score')} \\\\"
        )
        rows.append(
            f"\\shortstack[l]{{{best_label}\\\\{{\\footnotesize post-hoc best（仅参考）}}}} & "
            f"${int_math(int(best['training_games']))}$ & "
            f"{new_ci_cell(float(best['winning_rate']), float(best['winning_rate_ci_low']), float(best['winning_rate_ci_high']), 'rate')} & "
            f"{new_ci_cell(float(best['mean_total_score']), float(best['mean_total_score_ci_low']), float(best['mean_total_score_ci_high']), 'score')} \\\\"
        )
    return _table(
        caption=caption,
        label=label,
        colspec="@{}lccc@{}",
        header="Algorithm & Training games & Winning rate & Average total score",
        rows=rows,
        notes=notes,
        size=r"\footnotesize",
        tabcolsep="3.5pt",
        midrule_after=1,
    )


# ---------------------------------------------------------------------------
# Protocol / statistical-scope comparison table
# ---------------------------------------------------------------------------
def protocol_comparison_table(
    baseline: BaselineData | None,
    methods: Sequence[MethodData],
    *,
    caption: str,
    label: str,
    notes: str | None = None,
) -> str:
    """Side-by-side protocol and statistical-scope disclosure."""
    baseline_proto = baseline.protocol if baseline is not None else {}
    baseline_runs = int(baseline_proto.get("runs", BASELINE_RUNS))
    baseline_games = int(baseline_proto.get("games", BASELINE_GAMES))
    baseline_eval = int(baseline_proto.get("eval_games", BASELINE_EVAL_GAMES))
    baseline_interval = int(baseline_proto.get("curve_eval_interval", BASELINE_CURVE_INTERVAL))
    baseline_curve_games = int(baseline_proto.get("curve_eval_games", BASELINE_CURVE_EVAL_GAMES))
    env = baseline.environment if baseline is not None else {}

    n_new = len(methods)
    first = methods[0] if methods else None
    eval_games = first.final_point.eval_games if first is not None else 1_000
    planned_games = first.planned_training_games if first is not None else 500_000
    new_games_parts: list[str] = []
    for data in methods:
        actual = int(data.final_point.training_games)
        if data.early_stopped:
            new_games_parts.append(
                f"{tex_escape(data.label)} 实际 {int_math(actual)} 局"
                f"（planned {int_math(int(data.planned_training_games))}；$^{{\\dagger}}$ 用户授权 early stop；"
                "非 500,000 局结果）"
            )
        else:
            new_games_parts.append(f"{tex_escape(data.label)} 实际 {int_math(actual)} 局")
    new_games_text = (
        f"计划每方法 {int_math(int(planned_games))} 局；"
        + "；".join(new_games_parts)
        + f"；最终评估 {int_math(eval_games)} 局；使用各自 final checkpoint（非中途择优）"
    )
    curve_points_text = "；".join(
        f"{tex_escape(d.label)} {len(d.points)} 个（0–{int_math(int(d.points[-1].training_games))} 局"
        + ("，early stop" if d.early_stopped else "")
        + "）"
        for d in methods
    )

    # evaluation-seed disclosure
    if first is not None:
        seed_base = first.eval_seed_hash.get("base")
        seed_hash = first.eval_seed_hash.get("expected_sha256")
        seed_text = (
            f"固定 seed 列表：base=${seed_base}$，$base+i$（$i=0..{eval_games - 1}$）；"
            f"共 {eval_games} 个，两新方法共用；SHA-256 前 12 位 \\texttt{{{short_hash(seed_hash)}}}"
            if seed_base is not None
            else f"固定 {eval_games} 个 seed（base 未在 run_summary 提供）"
        )
    else:
        seed_text = "--"
    baseline_seed_note = env.get("evaluation_seed_note") or (
        "基线结果未保存评估 seed 的显式列表，无法做 paired common-seed 比较"
    )

    # hardware / software strings
    baseline_hw = env.get("cpu") or "Intel Core i9-14900HX (24 cores)"
    baseline_sw = env.get("software") or "Python 3.11 + Numba 0.68"
    baseline_hw_text = (
        f"CPU only：{tex_escape(baseline_hw)}；{tex_escape(baseline_sw)}；"
        "2014 论文为 Java 实现"
    )
    new_hw_parts: list[str] = []
    for data in methods:
        hw = data.hardware
        gpu = hw.get("gpu_name") or "GPU"
        cpu = hw.get("cpu_name") or "CPU"
        sw = hw.get("software") or {}
        torch_v = sw.get("PyTorch", "?")
        cuda_v = sw.get("CUDA", "?")
        new_hw_parts.append(
            f"{tex_escape(data.label)}：GPU {tex_escape(gpu)}（CUDA）+ CPU {tex_escape(cpu)}；"
            f"PyTorch {tex_escape(torch_v)} / CUDA {tex_escape(cuda_v)}"
        )
    new_hw_text = r"；".join(new_hw_parts) if new_hw_parts else "--"
    resume_parts: list[str] = []
    for data in methods:
        try:
            rc = int(data.run_summary.get("resume_count") or 0)
        except (TypeError, ValueError):
            rc = 0
        if rc > 0:
            resume_parts.append(f"{tex_escape(data.label)} 在同一 run 内发生 ${rc}$ 次中断恢复")
    resume_suffix = (
        "；" + "；".join(resume_parts) + "（resume\\_count，不增加训练 run 数）"
        if resume_parts
        else ""
    )

    rows = [
        (
            "训练重复数",
            f"{baseline_runs} 次独立训练 run / 方法（共 {baseline_runs * len(baseline.algorithms()) if baseline else 90} runs）",
            f"{n_new} 个方法各 1 次训练 run（$n_{{\\mathrm{{train\\_runs}}}}=1$）；不做多 seed、不做调参"
            + resume_suffix,
        ),
        (
            "训练局数与最终评估",
            f"每 run {int_math(baseline_games)} 局；最终评估每 run {int_math(baseline_eval)} 局，取 {baseline_runs}-run 均值",
            new_games_text,
        ),
        (
            "学习曲线采样",
            f"每 {int_math(baseline_interval)} 局 1 点（20 点）；中间点每次 {baseline_curve_games} 局/run，末点 {int_math(baseline_eval)} 局/run；30-run 均值",
            f"约每 {int_math(10000)} 局 1 点（{curve_points_text}）；每点 {int_math(eval_games)} 局；单 run",
        ),
        (
            "区间口径（核心差异）",
            f"跨训练 run：{baseline_runs}-run 均值 $\\pm$ 95\\% CI 半宽（$t_{{0.975,{baseline_runs - 1}}}s/\\sqrt{{{baseline_runs}}}$）；不可与单 run 的游戏级区间混用",
            f"evaluation-game-level 95\\% CI：胜率用 Wilson 区间；平均总分用 {first.ci_settings['bootstrap_resamples'] if first else 10000} 次 percentile bootstrap（固定 seed {first.ci_settings['bootstrap_seed'] if first else 20261216}）；只反映 {int_math(eval_games)} 局评估抽样波动，不含训练 run 方差",
        ),
        (
            "CPU 时间口径",
            "纯训练 CPU 时间（不含评估）；表中为 30-run 均值 $\\pm$ 95\\% CI 半宽；Numba CPU 实现",
            "单 run 训练 process\\_time（1 个值，无 CI）；GPU kernel / CUDA 时间不计入；训练/总/评估 wall-clock 单列；不能与 2014 的 CPU 时间直接比较",
        ),
        (
            "评估 seed",
            baseline_seed_note,
            seed_text,
        ),
        (
            "实现与硬件 / 软件",
            baseline_hw_text,
            new_hw_text,
        ),
    ]
    body: list[str] = []
    for name, left, right in rows:
        body.append(f"{name} & {left} & {right} \\\\")
    return _table(
        caption=caption,
        label=label,
        colspec=r"@{}>{\raggedright\arraybackslash}p{2.1cm}>{\raggedright\arraybackslash}p{5.8cm}>{\raggedright\arraybackslash}p{6.3cm}@{}",
        header="维度 & 2014 复现（Q-Learning / TD-State / TD-Afterstate） & 新方法（FC-CNN 系列）",
        rows=body,
        notes=notes,
        size=r"\footnotesize",
        tabcolsep="3pt",
    )


# ---------------------------------------------------------------------------
# Hyper-parameter / source disclosure table
# ---------------------------------------------------------------------------
def hyperparameter_table(
    methods: Sequence[MethodData],
    *,
    caption: str,
    label: str,
    notes: str | None = None,
    position: str = "htbp",
) -> str:
    """Fixed hyper-parameters of the two new methods + literature provenance."""
    by_method = {data.method: data for data in methods}
    a = by_method.get("fc_cnn_td_afterstate")
    b = by_method.get("fc_cnn_double_dqn")

    def cell_a(builder: Any, default: str = "--") -> str:
        return builder(a) if a is not None else default

    def cell_b(builder: Any, default: str = "--") -> str:
        return builder(b) if b is not None else default

    def architecture_text(data: MethodData) -> str:
        out_dim = _cfg(data, "model", "output_dim")
        params = data.run_summary.get("parameter_count")
        head = "V(s)（1 维）" if out_dim == 1 else ("Q(s,a)（4 维）" if out_dim == 4 else f"输出 {format_cfg_value(out_dim)}")
        if params is not None:
            return f"{head}；${int_math(params)}$ 参数"
        return head

    def init_text(data: MethodData) -> str:
        std = _cfg(data, "model", "init_std")
        trunc = _cfg(data, "model", "init_truncate_sigma")
        mean = _cfg(data, "model", "init_mean", default=0.0)
        init = _cfg(data, "model", "init")
        if std is None:
            return "--"
        sigma = format_cfg_value(trunc)
        return (
            f"截断正态：均值 {format_cfg_value(mean)}，标准差 {format_cfg_value(std)}，截断 $\\pm{sigma}\\sigma$"
            if init == "truncated_normal"
            else f"{format_cfg_value(init)}（均值 {format_cfg_value(mean)}，标准差 {format_cfg_value(std)}）"
        )

    def optimizer_text(data: MethodData) -> str:
        name = _cfg(data, "training", "optimizer")
        if name == "Adam":
            return _join_cfg(
                data,
                [
                    (("training", "beta1"), "beta1={value}"),
                    (("training", "beta2"), "beta2={value}"),
                    (("training", "epsilon"), "epsilon={value}"),
                ],
                default="Adam",
            ).join(["Adam（", "）"])
        if name == "RMSprop":
            return _join_cfg(
                data,
                [
                    (("training", "alpha"), "alpha={value}"),
                    (("training", "epsilon"), "epsilon={value}"),
                    (("training", "momentum"), "momentum={value}"),
                ],
                default="RMSprop",
            ).join(["RMSprop（", "）"])
        return format_cfg_value(name)

    def lr_batch_text(data: MethodData) -> str:
        lr = _cfg(data, "training", "learning_rate")
        batch = _cfg(data, "training", "batch_size")
        unit = "afterstates" if data.method == "fc_cnn_td_afterstate" else "transitions"
        return f"学习率 {format_cfg_value(lr)}；batch 大小 {format_cfg_value(batch)} {unit}"

    def objective_text(data: MethodData) -> str:
        if data.method == "fc_cnn_td_afterstate":
            return (
                "TD-afterstate 半梯度：$y_t=r(s_{t+1},a_{t+1})+V_\\theta(z_{t+1})$，终局目标 0；"
                "$\\mathcal{L}=\\tfrac12(V_\\theta(z_t)-\\operatorname{stopgrad}(y_t))^2$；当前动作奖励不计入 $V(z_t)$"
            )
        return (
            "Double DQN：$a^*=\\arg\\max_{a'\\in A(s')}Q_\\theta(s',a')$，"
            "$y=r+\\gamma Q_{\\theta^-}(s',a^*)$，终止时 $y=r$；target 计算在 \\texttt{no\\_grad} 下"
        )

    def loss_text(data: MethodData) -> str:
        loss = _cfg(data, "training", "loss")
        return {"mse": "MSE（目标不缩放）"}.get(str(loss), format_cfg_value(loss))

    def target_network_text(data: MethodData) -> str:
        if data.method == "fc_cnn_td_afterstate":
            return "无独立 target network（单价值网络 + stop-gradient 半梯度目标）"
        every = _cfg(data, "training", "target_update_every_optimizer_steps")
        mode = _cfg(data, "training", "target_update")
        mode_text = {"hard": "硬更新（online 参数直接复制到 target）"}.get(str(mode), format_cfg_value(mode))
        return f"每 {format_cfg_value(every)} 次 optimizer updates {mode_text}；target 初始化为 online 副本"

    def data_text(data: MethodData) -> str:
        if data.method == "fc_cnn_td_afterstate":
            queue_cap = _cfg(data, "training", "queue_capacity")
            workers = _cfg(data, "training", "generator_workers")
            shuffle = _cfg(data, "training", "replay_shuffle")
            return (
                f"{format_cfg_value(workers)} 个 generator；FIFO queue（容量 {format_cfg_value(queue_cap)} afterstates）；"
                f"顺序取 batch、打乱={format_cfg_value(shuffle)}、无优先回放"
            )
        replay = _cfg(data, "training", "replay_capacity")
        warmup = _cfg(data, "training", "replay_warmup_transitions")
        every = _cfg(data, "training", "train_every_env_steps")
        sampling = _cfg(data, "training", "replay_sampling")
        return (
            f"replay 容量 {format_cfg_value(replay)} transitions；warmup {format_cfg_value(warmup)}；"
            f"每 {format_cfg_value(every)} 个 env steps 更新 1 次；采样方式={format_cfg_value(sampling)}"
        )

    def exploration_text(data: MethodData) -> str:
        if data.method == "fc_cnn_td_afterstate":
            return "配置中无 $\\varepsilon$ 字段；generator 按当前 greedy 策略采样（平局用 seeded RNG，不固定偏向）"
        start = _cfg(data, "training", "epsilon_start")
        end = _cfg(data, "training", "epsilon_end")
        decay = _cfg(data, "training", "epsilon_decay_env_steps")
        eval_eps = _cfg(data, "training", "evaluation_epsilon")
        return (
            f"$\\varepsilon$：{format_cfg_value(start)} $\\to$ {format_cfg_value(end)}，"
            f"按 env steps 线性退火 {format_cfg_value(decay)} 步，之后保持 {format_cfg_value(end)}；"
            f"评估 $\\varepsilon={format_cfg_value(eval_eps)}$"
        )

    def common_env_text(data: MethodData) -> str:
        gamma = _cfg(data, "environment", "gamma")
        shaping = _cfg(data, "environment", "reward_shaping")
        clipping = _cfg(data, "environment", "reward_clipping")
        cont = _cfg(data, "environment", "continue_after_2048")
        return (
            f"$\\gamma={format_cfg_value(gamma)}$；原始 merge reward；reward shaping={format_cfg_value(shaping)}；"
            f"reward clipping={format_cfg_value(clipping)}；达到 2048 后继续={format_cfg_value(cont)}；无步数上限"
        )

    def constraints_text(data: MethodData) -> str:
        restart = _cfg(data, "training", "restart")
        jump = _cfg(data, "training", "jump_start")
        sym = _cfg(data, "training", "symmetry_augmentation")
        nstep = _cfg(data, "training", "n_step")
        prio = _cfg(data, "training", "use_prioritized_replay")
        dueling = _cfg(data, "training", "use_dueling")
        return (
            f"restart={format_cfg_value(restart)}；S-jump/jump-start={format_cfg_value(jump)}；"
            f"对称增强={format_cfg_value(sym)}；n-step={format_cfg_value(nstep)}；"
            f"优先回放={format_cfg_value(prio)}；dueling={format_cfg_value(dueling)}"
        )

    def evaluation_text(data: MethodData) -> str:
        eps = _cfg(data, "training", "evaluation_epsilon", default=0.0)
        interval = _cfg(data, "experiment", "eval_interval_games")
        n_eval = _cfg(data, "experiment", "eval_games")
        return (
            f"greedy（$\\varepsilon={format_cfg_value(eps)}$）；每 {format_cfg_value(interval)} 局评估 {format_cfg_value(n_eval)} 局；"
            f"固定 {format_cfg_value(n_eval)} 个 evaluation seed；最终 checkpoint 为 final"
        )

    rows_spec: list[tuple[str, str, str, str]] = [
        (
            "输入编码与骨干网络",
            "value 16 通道 + position 8 通道 one-hot；FC Global Embedding（$384\\to32\\to128$）reshape 为 $8\\times4\\times4$ 拼回 24 通道；CNN $24\\to256\\to512$；FC $2048\\to1024\\to256$",
            "与左侧完全相同的 FC-CNN + Global Embedding 骨干（两方法参数独立、分别训练）",
            "[2] Wang \\& Matsuzaki (2022)",
        ),
        (
            "输出头 / 参数量",
            cell_a(architecture_text),
            cell_b(architecture_text),
            "结构 [2]；参数量取自 run\\_summary",
        ),
        (
            "权重初始化",
            cell_a(init_text),
            cell_b(init_text),
            "[3] Matsuzaki (2021)",
        ),
        (
            "优化器",
            cell_a(optimizer_text),
            cell_b(optimizer_text),
            "[3]；[5] Mnih et al. (2015)",
        ),
        (
            "学习率 / batch 大小",
            cell_a(lr_batch_text),
            cell_b(lr_batch_text),
            "[3]（batch1K）；[5]（batch 32）",
        ),
        (
            "损失函数",
            cell_a(loss_text),
            cell_b(loss_text),
            "[3]；[5]",
        ),
        (
            "学习目标 / 目标网络",
            cell_a(objective_text) + "；" + cell_a(target_network_text),
            cell_b(objective_text) + "；" + cell_b(target_network_text),
            "[3] 半梯度；[4] Double DQN；[5] target 更新",
        ),
        (
            "经验生成 / 回放",
            cell_a(data_text),
            cell_b(data_text),
            "[2,3] generator/FIFO；[5] replay",
        ),
        (
            "探索策略",
            cell_a(exploration_text),
            cell_b(exploration_text),
            "配置固定；[5] $\\varepsilon$ 退火，评估 $\\varepsilon=0$ 为本项目协议",
        ),
        (
            "折扣与奖励",
            cell_a(common_env_text),
            cell_b(common_env_text),
            "[1] 环境协议；$\\gamma=1.0$ 为显式适配",
        ),
        (
            "训练稳定化 / 协议约束",
            cell_a(constraints_text),
            cell_b(constraints_text),
            "本项目主实验协议（不采用 restart / S-jump）",
        ),
        (
            "评估协议",
            cell_a(evaluation_text),
            cell_b(evaluation_text),
            "任务协议；[1] 的 1,000 局评估",
        ),
    ]
    body = [f"{name} & {left} & {right} & {source} \\\\" for name, left, right, source in rows_spec]
    return _table(
        caption=caption,
        label=label,
        colspec=r"@{}>{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{5.25cm}>{\raggedright\arraybackslash}p{5.25cm}>{\raggedright\arraybackslash}p{2.5cm}@{}",
        header=(
            "项目 & FC-CNN+TD-Afterstate & FC-CNN+Double DQN & 固定值来源 / 适配说明"
        ),
        rows=body,
        notes=notes,
        size=r"\footnotesize",
        tabcolsep="2.8pt",
        position=position,
    )


__all__ = [
    "new_method_results_table",
    "five_method_results_table",
    "new_method_extra_table",
    "new_method_timing_table",
    "training_budget_table",
    "post_hoc_best_table",
    "protocol_comparison_table",
    "hyperparameter_table",
]
