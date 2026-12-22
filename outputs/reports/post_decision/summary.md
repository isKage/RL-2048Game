# post_decision 实验摘要（30 次独立运行 × 500,000 局）

完整报告见 `outputs/reports/full/full.pdf`；说明文档见 `docs/post_decision/README.md`。

## 结果（30 次独立运行，每次 500,000 局，1,000 局最终评估）

| 方法 | Winning rate | Total score | CPU time [s] |
|---|---:|---:|---:|
| TD-Afterstate | 0.9033 ± 0.0077 | 51,282.7 ± 633.1 | 467.5 ± 12.2 |
| Coupled Dual-TD | 0.8811 ± 0.0050 | 46,701.4 ± 879.1 | 398.0 ± 11.5 |

（均值 ± 95% 置信区间半宽 t_{0.975,29} s/sqrt(30)。同 run 配对差：胜率 +2.21 个百分点 ±0.95，
平均总分 +4,581.3 ±1,088.8。每次 run 的最终评估为 1,000 局，且同一 run 内两方法用同一组评估局。）

## 学习曲线

30 次独立运行的均值 ± 95% CI 带，见
`outputs/reports/full/figures/post_decision_multirun_{winning_rate,total_score}.pdf`；
数据在 `outputs/logs/post_decision/multirun/`（逐 run JSON + summary.json + learning_curves.csv）。

## 关键文件

- 30-run 数据：`outputs/logs/post_decision/multirun/`
- 30-run 图：`outputs/figures/post_decision/multirun/`
- 30-run 代码：`src/post_decision/multirun.py`
- 单-run 500k 续训记录：`outputs/logs/post_decision/extensions/<method>_ext500k/`
- 最新模型：`outputs/checkpoints/post_decision_td_{afterstate,coupled_dual}.npz`
- 报告：`outputs/reports/full/full.{tex,pdf}`
