# Stochastic Reward 分支实验报告（PDS-PBRS 与非对称风险敏感 r_sto）

> 自动生成：2026-12-22T16:46:14+08:00  
> 代码：`src/stochastic_reward/`，配置：`configs/stochastic_reward/`，入口：`main/stochastic_reward.py`  
> 数学定义：`docs/stochastic_reward/doc.tex`

## 1. 实验协议

- 3 个方法各训练 **500,000 局**，**runs = 1**（单次运行）；17×4-tuple n-tuple 网络（15 值，单表 860,625 权重）。
- 共同超参数：`alpha = 0.0025`, `epsilon = 0.0`, `gamma = 1.0`，`seed = 20240614`（纯贪婪在线学习，alpha 语义与 post_decision 一致：不除以 17）。
- 过程评估：每 25,000 局在固定 200 局（`curve_eval_seed = 10240618`）上做贪婪评估；最终在固定 1,000 局（`eval_seed = 10240617`）上评估。
- 断点：每 50,000 局保存 checkpoint（weights + RNG state + progress + history），支持 `--resume` 精确续训；最终模型另存于顶层 checkpoints 目录。
- 方法定义：
  1. **`pbrs_td_afterstate`**：两阶段配对 PBRS + 算法 1（Post-Decision TD），1 套表 $\tilde{U}(s')$，$\beta=1.0$, $(w_{eq}, w_{near}, w_{diff})=(2.0, 1.0, 0.5)$；评估用 $r_{merge}+\beta\Phi(s')+\tilde{U}(s')$。
  2. **`pbrs_coupled_dual`**：两阶段配对 PBRS + 算法 2（Coupled Dual-TD），2 套表 $\tilde{V}(s), \tilde{U}(s')$，同一势函数；更新 A 保留 $-\beta\Phi(s)$。
  3. **`asym_coupled_dual`**：非对称风险敏感 $r_{sto}$ + 算法 2，2 套表 $V(s), U(s')$，$\lambda_+=0.0$, $\lambda_-=0.15$（温和风险厌恶，$\tau\approx 0.465$）；评估用标准 $r_{merge}+U(s')$。

## 2. 最终结果（1,000 局固定种子评估）

| 方法 | 胜率 (2048) | 95% CI (Wilson) | 平均总分 | 标准差 | 中位分 | 平均步数 | 最大方块 | CPU 时间 (s) | Wall 时间 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PBRS TD-Afterstate | 85.80% | [83.50%, 87.83%] | 48,960.2 | 20,291.5 | 56,384.0 | 2316.5 | 8192 | 378.1 | 383.8 |
| PBRS Coupled Dual-TD | 86.40% | [84.14%, 88.39%] | 48,184.1 | 21,264.4 | 54,340.0 | 2287.3 | 8192 | 385.4 | 391.0 |
| Asymmetric Coupled Dual-TD | 88.60% | [86.48%, 90.42%] | 47,792.1 | 20,210.9 | 53,248.0 | 2267.1 | 8192 | 320.1 | 325.3 |

> 说明：胜率 95% CI 为单次 1,000 局评估的 Wilson 区间；平均总分的 CI 为 $\pm 1.96\,s/\sqrt{n}$（见 JSON）。CPU 时间为训练 batch 的 `process_time` 累计；Wall 时间额外包含曲线评估/最终评估耗时。

### 2.1 与 post_decision 500,000 局基线对比

post_decision 主结果（30 次独立运行 × 500,000 局，均值 ± 95% CI 半宽，摘自 `agent-space/final/final.tex` / `outputs/logs/post_decision/multirun/summary.json`）：

| 基线方法 | 胜率 | 平均总分 | CPU 时间 (s) |
|---|---:|---:|---:|
| TD-Afterstate | 0.9033 ± 0.0077 | 51,282.7 ± 633.1 | 467.5 ± 12.2 |
| Coupled Dual-TD | 0.8811 ± 0.0050 | 46,701.4 ± 879.1 | 398.0 ± 11.5 |

同一训练种子（20240614）的单-run 500,000 局 post_decision 续训记录（本地只读引用，用于与本次 3 个方法做 single-run 对照）：

| 基线方法（single run） | 胜率 | 平均总分 | 最大方块 | CPU 时间 (s) |
|---|---:|---:|---:|---:|
| TD-Afterstate | 91.30% | 50,696.4 | 4096 | 320.5 |
| Coupled Dual-TD | 87.00% | 47,557.5 | 8192 | 278.5 |

**相对 post_decision 30-run 均值的差值**（百分点 = 100×(新−基线)）：

| 方法 | Δ胜率 vs TD-Afterstate | Δ总分 vs TD-Afterstate | Δ胜率 vs Coupled Dual-TD | Δ总分 vs Coupled Dual-TD |
|---|---:|---:|---:|---:|
| PBRS TD-Afterstate | -4.53 pp | -2,322.4 | -2.31 pp | +2,258.8 |
| PBRS Coupled Dual-TD | -3.93 pp | -3,098.6 | -1.71 pp | +1,482.7 |
| Asymmetric Coupled Dual-TD | -1.73 pp | -3,490.6 | +0.49 pp | +1,090.7 |

**相对同种子 post_decision single-run 的差值**：

| 方法 | Δ胜率 vs TD-Afterstate(single) | Δ总分 vs TD-Afterstate(single) | Δ胜率 vs Coupled Dual-TD(single) | Δ总分 vs Coupled Dual-TD(single) |
|---|---:|---:|---:|---:|
| PBRS TD-Afterstate | -5.50 pp | -1,736.1 | -1.20 pp | +1,402.8 |
| PBRS Coupled Dual-TD | -4.90 pp | -2,512.3 | -0.60 pp | +626.6 |
| Asymmetric Coupled Dual-TD | -2.70 pp | -2,904.3 | +1.60 pp | +234.6 |

### 2.2 学习曲线关键点（固定 200 局曲线评估，末尾为 1,000 局最终评估）

| 训练局数 | PBRS TD-Afterstate 胜率 / 均分 | PBRS Coupled Dual-TD 胜率 / 均分 | Asymmetric Coupled Dual-TD 胜率 / 均分 |
|---:|---:|---:|---:|
| 25,000 | 45.5% / 24,098.4 | 9.5% / 14,693.7 | 9.0% / 14,296.3 |
| 100,000 | 79.5% / 37,417.2 | 73.0% / 29,141.0 | 70.5% / 31,162.5 |
| 250,000 | 84.0% / 45,732.0 | 83.0% / 40,773.7 | 83.5% / 43,897.6 |
| 500,000 | 85.8% / 48,960.2 | 86.4% / 48,184.1 | 88.6% / 47,792.1 |

### 2.3 最大方块分布（最终 1,000 局评估）

| 方法 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PBRS TD-Afterstate | 0.0% | 0.3% | 2.3% | 11.6% | 26.6% | 59.0% | 0.2% |
| PBRS Coupled Dual-TD | 0.1% | 1.1% | 4.3% | 8.1% | 31.9% | 54.2% | 0.3% |
| Asymmetric Coupled Dual-TD | 0.1% | 0.7% | 2.9% | 7.7% | 34.6% | 53.7% | 0.3% |

## 3. 现象与结论

### 3.1 主要发现

- **本次 3 个新方法内部排序**（按胜率）：
  - Asymmetric Coupled Dual-TD：胜率 88.60%，平均总分 47,792.1。
  - PBRS Coupled Dual-TD：胜率 86.40%，平均总分 48,184.1。
  - PBRS TD-Afterstate：胜率 85.80%，平均总分 48,960.2。
- 胜率最高：**Asymmetric Coupled Dual-TD**（88.60%）；平均总分最高：**PBRS TD-Afterstate**（48,960.2）；3 个新方法的最大方块都达到 8192。
- **总体结论**：3 个新方法在单次 500,000 局训练后的胜率都**低于** post_decision 的 TD-Afterstate 30-run 均值（90.33%）；新方法中相对最好的是 **Asymmetric Coupled Dual-TD**（88.60%，比 TD-Afterstate 30-run 均值低 1.73 pp）。
- 与 **Coupled Dual-TD 30-run 均值**（88.11% / 46,701.4）相比，Asymmetric Coupled Dual-TD 的胜率差为 +0.49 pp；即温和风险厌恶的 asym 方法只比其对应的 Coupled Dual-TD 基线略高，仍明显低于 TD-Afterstate 基线。
- 与 post_decision **TD-Afterstate 30-run 均值**（胜率 0.9033、均分 51,282.7）相比：
  - PBRS TD-Afterstate：胜率 -4.53 pp（≈-3.9 个合成标准误），均分 -2,322.4（≈-3.2 个合成标准误）。
  - PBRS Coupled Dual-TD：胜率 -3.93 pp（≈-3.4 个合成标准误），均分 -3,098.6（≈-4.2 个合成标准误）。
  - Asymmetric Coupled Dual-TD：胜率 -1.73 pp（≈-1.6 个合成标准误），均分 -3,490.6（≈-4.9 个合成标准误）。
  - 其中 **PBRS TD-Afterstate 相对 TD-Afterstate 30-run 均值低 4.53 pp（≈-3.9 个合成标准误）**，超出单次 1,000 局评估的抽样噪声；本轮实验中该 PBRS 组合对 TD-Afterstate 的训练动态是明确负面的。
- 与 post_decision **Coupled Dual-TD 30-run 均值**（胜率 0.8811、均分 46,701.4）相比：
  - PBRS TD-Afterstate：胜率 -2.31 pp（≈-2.0 个合成标准误），均分 +2,258.8（≈+2.9 个合成标准误）。
  - PBRS Coupled Dual-TD：胜率 -1.71 pp（≈-1.5 个合成标准误），均分 +1,482.7（≈+1.8 个合成标准误）。
  - Asymmetric Coupled Dual-TD：胜率 +0.49 pp（≈+0.5 个合成标准误），均分 +1,090.7（≈+1.4 个合成标准误）。
  - 解读：**PBRS Coupled Dual-TD 与 Coupled Dual-TD 基线基本持平**（胜率略低、均分略高，都在约 2 个合成标准误内）；**asym_coupled_dual 相对 Coupled Dual-TD 30-run 均值略高**（+0.49 pp / +1,090.7），但只约 0.5–1.4 个合成标准误，属于轻微正向信号而非置信结论。
- 与同训练种子（20240614）的 post_decision 单-run 500k 扩展结果对比（single-run 对 single-run，但基线曲线评估间隔为 2,500 局，仅最终 1,000 局评估口径一致）：
  - 基线 TD-Afterstate：胜率 91.30%，均分 50,696.4，CPU 320.5s。
    - PBRS TD-Afterstate：胜率 -5.50 pp，均分 -1,736.1。
    - PBRS Coupled Dual-TD：胜率 -4.90 pp，均分 -2,512.3。
    - Asymmetric Coupled Dual-TD：胜率 -2.70 pp，均分 -2,904.3。
  - 基线 Coupled Dual-TD：胜率 87.00%，均分 47,557.5，CPU 278.5s。
    - PBRS TD-Afterstate：胜率 -1.20 pp，均分 +1,402.8。
    - PBRS Coupled Dual-TD：胜率 -0.60 pp，均分 +626.6。
    - Asymmetric Coupled Dual-TD：胜率 +1.60 pp，均分 +234.6。
- **学习曲线形态**（每 25,000 局的 200 局固定 seed 曲线评估，末尾为 1,000 局最终评估）：
  - PBRS TD-Afterstate：200 局曲线评估最高胜率 88.5%（150,000 局），最高平均总分 50,422.9（400,000 局）；最终 1,000 局评估 85.80% / 48,960.2。
  - PBRS Coupled Dual-TD：200 局曲线评估最高胜率 90.0%（400,000 局），最高平均总分 48,184.1（500,000 局）；最终 1,000 局评估 86.40% / 48,184.1。
  - Asymmetric Coupled Dual-TD：200 局曲线评估最高胜率 90.0%（475,000 局），最高平均总分 48,723.9（475,000 局）；最终 1,000 局评估 88.60% / 47,792.1。
  - 200 局曲线评估的二项标准误在 p≈0.9 时约 ±2.1 pp；因此曲线在 80%–90% 间 ±3–5 pp 的上下波动主要来自评估抽样噪声与训练后期的不稳定性，单点高低只宜看趋势。三条新方法曲线在 400k–500k 仍有明显波动，**尚未稳定收敛到超过 TD-Afterstate 的平台**。
- **PBRS 不变性检查**：两个 PBRS 方法按文档采用两阶段配对塑形 $\tilde r_{det}=r_{merge}+\beta(\Phi(s')-\Phi(s))$、$\tilde r_{sto}=\beta(\gamma\Phi(s'')-\Phi(s'))$，并在终局强制 $\Phi=0$。因此其最优策略与未塑形问题一致；实现中评估期使用 $r_{merge}+\beta\Phi(s')+\tilde U(s')$，更新 A 保留 $-\beta\Phi(s)$（有单测数值校验）。
  - 但“最优策略不变”只在精确价值函数下成立；本实验是 17×4-tuple 线性逼近 + 在线 TD。PBRS 把目标从 $U^*$ 平移为 $U^*-\beta\Phi$，并改变每步 TD 目标（$\tilde r_{det}$、$\tilde r_{sto}$），在函数逼近下会影响学习动态。PBRS TD-Afterstate 的下滑与 PBRS Coupled Dual-TD 的中性结果说明：这套手工势函数在当前 $\beta=1$ 设置下并不是“免费午餐”；Coupled Dual-TD 的 V/U 双表分解对塑形更稳健。
- **非对称风险敏感**：`asym_coupled_dual` 使用 $\delta_{sto}=\gamma V(s'')-U(s')$ 与 $\lambda_+=0,\ \lambda_-=0.15$（$\tau\approx 0.465$）；它不保持原最优策略，目标是通过对负面出块惊喜施加更重惩罚来降低下尾风险。其决策仍用 $r_{merge}+U(s')$，只是 U 的更新对负 $\delta_{sto}$ 放大 1.15 倍（正 $\delta$ 不变）。本轮它是 3 个新方法中胜率最高者，相对 Coupled Dual-TD 30-run 均值约 +0.49 pp / +1,090.7 分，方向与“温和风险厌恶提升胜率”的假设一致，但幅度很小、单-run 下不足以给出统计结论。
- **与 TD-Afterstate 的差距**：即使最好的新方法也比 TD-Afterstate 30-run 均值低约 1.7 pp / 3,491 分（vs 同 seed 单-run TD-Afterstate 低约 2.7 pp / 2,904 分），且平均总分的差距超过 4 个合成标准误。在 2048 中 TD-Afterstate 的 afterstate 表示本身已非常强；两个 PBRS 方法只改变两阶段奖励的分配，并未增加信息或模型容量，因此要超过 TD-Afterstate 并不容易。

### 3.2 统计口径与局限

- **统计口径提醒**：本分支每个方法仅 `runs: 1`（题目要求），最终评估 1,000 局，胜率的 Wilson 95% 区间约 ±2–3 pp；post_decision 基线是 30-run 均值 ± 约 1 pp 的 95% CI。因此单个方法之间 1–2 pp 的差距落在单-run 评估噪声/训练种子方差范围内，结论应结合 30-run 基线区间与学习曲线趋势解读，而不宜过度解读微小差异。
- 上文“合成标准误”只是把本方法 1,000 局评估的二项/均值标准误与基线的 30-run CI 半宽/1.96 作近似合并，用于给出量级参考，并非严格的假设检验；基线 30-run 均值还包含训练种子方差。新方法各自只有一次训练，无法估计它们自身的 run-to-run 方差。
- 时间：3 个方法在同一台 8 核机器上并行训练（各自 1 个进程）；CPU 为训练 batch 的 `process_time` 累计，wall 包含曲线评估与最终评估耗时。post_decision 基线的 CPU 时间来自 6 进程并行 multirun，两者都受并行争用影响，只适合量级比较，不是严格基准测试。
- 复现：同配置、同 seed 重跑应得到逐位相同的权重与评估结果（resume/确定性由单元测试保证）。

### 3.3 下一步建议

- 对 3 个新方法按同样协议补 **多 run（如 30 run × 500k）** 才能得到均值 ± CI，并与 post_decision 的 30-run 基线做同口径统计比较；当前单-run 结论（尤其 1–2 pp 的差异）只能作为探索性观察。
- 对 PBRS 系列优先调 $\beta$（如 0.1/0.5/1.0）与势函数权重比例（当前为文档默认 $w_{eq}=2,w_{near}=1,w_{diff}=0.5$）；PBRS TD-Afterstate 在本轮明显下滑，值得先检查是否 $\beta=1$ 过强，或势函数在 2048 的“边相等/相近”偏向上与实际合并收益不够一致。
- 对 `asym_coupled_dual` 可沿 $\lambda_- \in \{0.05, 0.15, 0.3, 0.5\}$（对应 $\tau$ 变化）做小规模扫描，并在多个训练 seed 上确认 88.6% 的胜率提升是否稳定；当前 $\lambda_-=0.15$ 只是温和风险厌恶的单点设置。

## 4. 产物索引

- 训练日志：`outputs/logs/stochastic_reward/training/`（`*_train_log.json/.csv`）
- 最终评估：`outputs/logs/stochastic_reward/evaluation/`（`*_final_eval.json`）
- 汇总：`outputs/logs/stochastic_reward/summary.json`、`final_comparison.csv`、`learning_curves.csv`
- 学习曲线/对比图：`outputs/figures/stochastic_reward/`（PNG + PDF）
- 断点：`outputs/checkpoints/stochastic_reward/<method>/step_*.npz` 与 `latest.npz`
- 最终模型：`outputs/checkpoints/stochastic_reward_*.npz`
- 复现命令：`python -m main.stochastic_reward run-all`（或 `train` / `evaluate` / `report`）

