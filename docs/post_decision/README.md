# Post-Decision TD 初步实验（`src/post_decision/`）

本分支按 `agent-space/prompts/AGENT2.md` 完成一次聚焦、轻量、隔离的 **30 次独立运行 × 500,000 局**实验（另有 25,000 局初始协议 + 续训至 500,000 局的单-run 记录）：
基于 2014 年的 **17 × 4-tuple n-tuple 查表**架构，实现并对比

* **TD-Afterstate**（Post-Decision State TD 基线）；
* **Coupled Dual-TD**（新方法，V 表 + U 表双价值耦合）。

**本分支没有引入任何深度强化学习（神经网络）训练**；新代码只依赖 `src.common.game_rules`
的 2048 规则原语，不 import `src.reproduce` / `src.deep_rl`，也未修改它们或 `GAME/`。

---

## 1. 算法与公式

统一记号：`s` 为决策前（随机出块后）的棋盘，`s' = f(s,a)` 为确定性滑动合并后的
afterstate，`s'' ~ P(·|s')` 为随机出块后的下一状态，`r(s,a)` 为合并奖励，
`A(s)` 为合法动作集；`gamma = 1`、`r_sto = 0`、`epsilon = 0`（纯贪婪）。

### 1.1 TD-Afterstate（基线，单表 U）

* **决策**：`a = argmax_{a∈A(s)} [ r(s,a) + U(f(s,a)) ]`。
* **更新**：环境出块得到 `s''` 后，
  * 若 `s''` 终局：`y = 0`；
  * 否则 `y = max_{a'∈A(s'')} [ r(s'',a') + U(f(s'',a')) ]`；
  * `U(s') ← U(s') + alpha * (y - U(s'))`，`alpha = 0.0025`。
* **语义**：与 `src/reproduce/` 的 TD-Afterstate（`alpha = 0.0025`，对每个被寻址的 tuple
  权重直接加 `delta = alpha*(y-U(s'))`，不按 tuple 数归一化）逐位一致；测试
  `tests/post_decision/test_kernels_parity.py` 用相同种子对比过两份 kernel 的输出权重、scores、
  max tiles、moves、RNG state（`np.array_equal` 全部相等）。

### 1.2 Coupled Dual-TD（新方法，V 表 + U 表）

两套**同构独立**的 17×4-tuple n-tuple 表（各 860,625 个权重）：`V(s)` 吃随机出块后的棋盘 `s`，
`U(s')` 吃 afterstate `s'`；`V(terminal) = 0`，`alpha_V = alpha_U = 0.0025`。

每一步 `s → s' → s''`：

1. **决策**（仅用 U）：对 `a∈A(s)` 算 `Q_cand(a) = r(s,a) + U(f(s,a))`，
   `q_max = max_a Q_cand(a)`，`a = argmax_a Q_cand(a)`（严格 `>`、动作序 0..3）。
2. **更新 A（确定性阶段）**：`V(s) ← V(s) + alpha_V * (q_max - V(s))`（复用 `q_max`，0 额外查表）。
3. **更新 B（随机采样阶段，无内层 max）**：出块得到 `s''` 后
   `y_U = 0`（终局）或 `V(s'')`（非终局，读的是**更新 A 之后**的 V 表），
   `U(s') ← U(s') + alpha_U * (y_U - U(s'))`。

> 注意：`V(s'')` 是在同一步的更新 A 之后从 V 表读出的——这是“同一步两阶段耦合更新”的
> 定义；终局分支不更新 V(terminal)（恒 0），只对 U 用 y_U = 0。
> 测试 `tests/post_decision/test_coupled_dual_update.py` 对两阶段数值、更新顺序、
> 终局边界与 kernel 逐位一致性做了覆盖。

### 1.3 与 reproduce 的 alpha 语义

`src/reproduce/training/kernels.py` 的 `td_afterstate` 将 `delta = alpha*(y-v)` 直接加到全部
17 个被寻址 tuple 权重上（不除以 17）。本分支的 `src/post_decision/kernels.py` 采用同一语义；
测试同时校验了表（row_index / square_index / tuple_cells / tuple_powers）与 reproduce 逐位相等。

---

## 2. 统一协议

### 2.1 30 次独立运行（报告第 4 节主结果；`src/post_decision/multirun.py`）

| 字段 | 值 |
|---|---|
| 方法 | `td_afterstate`（TD-Afterstate） / `td_coupled_dual`（Coupled Dual-TD） |
| 运行次数 | 30 次独立运行（run r = 0..29，每次从零初始化） |
| 训练局数 | 每次 500,000 局 |
| 网络 | 17 个 4-tuple：4 行 + 4 列 + 9 个 2×2 方块；`num_values=15`；每 tuple 50,625；每表 860,625 权重 |
| 学习率 / 探索 | `alpha = alpha_V = alpha_U = 0.0025`；`epsilon = 0`（纯贪婪） |
| 训练种子 | run r：`20240614 + r`（两方法同 run 同种子；与 reproduce 的 seed_base 同源） |
| 最终评估 | 每次 run 1,000 局；seed = `20240614 + r + 1000003` |
| 曲线评估 | 每 25,000 局一次（20 个点），每次 200 局；run r 第 j 点 seed = `20240614 + r + 1000004 + j` |
| 统计口径 | 30 次运行均值的 95% CI 半宽：`t_{0.975,29} * s / sqrt(30)`（t=2.0452） |
| 终局 | 无合法动作；win_tile = 2048 |

`src/post_decision/multirun.py` 实现 30-run 的 train / aggregate / plot，run 级结果写到
`outputs/logs/post_decision/multirun/<method>_run<NN>.json`，聚合到同目录的 `summary.json`
与 `learning_curves.csv`。

### 2.2 初始 25,000 局单-run 协议（`configs/post_decision/*.yaml`）

`configs/post_decision/{td_afterstate,td_coupled_dual}.yaml` 是完整的 resolved 初始协议
（单 run、25,000 局、`curve_eval_interval=2500`、`eval_seed=10240617`、`curve_eval_seed=10240618`）。
该协议曾在 25,000 局 checkpoint 上以同一 RNG 流续训至 500,000 局（单 run；记录见
`outputs/logs/post_decision/extensions/<method>_ext500k/`）。报告 30-run 主结果采用 §2.1 的协议，
两套协议共用同一网络、学习率与种子族。

### 统计口径（重要）

* 表中 ± 为 **30 次独立运行**均值的 95% CI 半宽 `t_{0.975,29} * s / sqrt(30)`（t=2.0452，s 为
  30 次运行的样本标准差），反映跨训练重复（不同训练种子）的波动；学习曲线上每个点同理。
* 同一 run 内两方法使用相同训练种子与相同评估局（1,000 局最终评估 / 200 局曲线评估），可做配对比较。
* 2014 复现使用同款 30-run 协议（同一 seed 族），其 TD-Afterstate 数值（0.9033 ± 0.0077 /
  51,282.7 ± 633.1）与本报告完全一致，可直接对照。

---


## 3. 运行命令

```bash
conda activate rl

# 30 次独立运行（报告第 4 节主结果）：train → aggregate → plot（6 进程约 95 分钟）
python -m src.post_decision.multirun run --workers 6
python -m src.post_decision.multirun aggregate
python -m src.post_decision.multirun plot

# 一键复现（25k × 2 训练 → 曲线评估 → 1,000 局最终评估 → summary + 图片）
python -m main.post_decision all

# 500,000 局续训（在 25,000 局 checkpoint 上、同一 RNG 流继续）
python -m main.post_decision train --method td_afterstate --resume --games 500000
python -m main.post_decision train --method td_coupled_dual --resume --games 500000

# 断点续训：all 默认 resume 感知（从 outputs/checkpoints/post_decision/<method>/latest.npz 继续）
python -m main.post_decision train --method td_coupled_dual --resume
python -m main.post_decision train --method td_afterstate --resume

python -m main.post_decision evaluate --method td_coupled_dual   # 用最新模型重跑 1,000 局评估
python -m main.post_decision report                              # summary.json/csv + 图
python -m main.post_decision status                               # 查看训练进度

# 测试
python -m unittest tests.post_decision -v

# Web UI：默认统一入口的模型选择里已包含「Post-Decision TD (500k)」分组的两个模型
python -m main.play --port 8000
# （可选）只开 post_decision 两个模型的独立 provider：
python -m main.play --port 8000 --provider src.post_decision.serving:create_provider
```

`all` 是幂等的：若 25k checkpoint 已存在且完整，会直接走“already complete”分支（不重训）。
想从头再跑：`python -m main.post_decision all --fresh`。
`--games N` 可覆盖训练局数（用于续训，如 `--games 500000`；resume 时允许 `games` 变大、不允许缩小）。

### 断点续训（resume）语义

* 每个 `save_every` 边界（默认 2,500 局）写：
  `outputs/checkpoints/post_decision/<method>/step_<trained:05d>.npz`（阶段性参数）与
  `.../latest.npz`（最新可续训状态）。
* checkpoint metadata 保存：weights、`rng_state`（SplitMix64 uint64）、`trained_games`、
  `cpu_time_seconds`、`wall_time_seconds`、`history`、`final_eval`、`config`、`status`、`saved_at` 等。
* 从某个 checkpoint 继续与不中断跑到同一局数是**逐位一致**的：V/U 权重、RNG state、
  历史评估行都相等（测试 `test_checkpoint_resume.py`；16 局缩小版，stop_after_games=8
  → resume → 16，对比 fresh 16）。
* 恢复时会校验 method / alpha / 种子 / 评估设置 / 网络形状等协议字段；不一致直接报错。
* 最新可用模型同时写到 `outputs/checkpoints/post_decision_td_afterstate.npz` 与
  `outputs/checkpoints/post_decision_td_coupled_dual.npz`。

---

## 4. 结果（30 次独立运行 × 500,000 局，1,000 局最终评估）

| 方法 | Winning rate | Total score | CPU time [s] |
|---|---:|---:|---:|
| **TD-Afterstate** | **0.9033 ± 0.0077** | **51,282.7 ± 633.1** | 467.5 ± 12.2 |
| **Coupled Dual-TD** | 0.8811 ± 0.0050 | 46,701.4 ± 879.1 | 398.0 ± 11.5 |

（30 次独立运行均值 ± 95% CI 半宽；每次 run 1,000 局最终评估。CPU time 为 6 进程并行执行时
测得的纯训练 process time，含 CPU 争用开销，仅作同设置下的相对比较。）

同 run 配对差（TD-Afterstate − Coupled Dual-TD）：胜率 +2.21 个百分点（95% CI 半宽 0.95），
平均总分 +4,581.3（±1,088.8）；30 次运行中有 3 次 Coupled Dual-TD 胜率反超（总分均未反超）。
TD-Afterstate 的 30-run 数值与 2014 复现完全一致（0.9033 ± 0.0077 / 51,282.7 ± 633.1）。

30 次独立运行的学习曲线（实线均值，阴影带 95% CI 半宽）见报告
`outputs/reports/full/figures/post_decision_multirun_{winning_rate,total_score}.pdf`：
胜率在 25,000 局为 44.0% vs 7.8%，100,000 局 81.9% vs 71.3%，500,000 局 90.3% vs 88.1%
（差距由 36.2 个百分点缩小到 2.2 个百分点）。30 次运行合计 30,000 局最终评估中达到 8192 的
局数：76（TD-Afterstate）vs 86（Coupled Dual-TD）。

产物（30 次独立运行）：

* 每 run：`outputs/logs/post_decision/multirun/<method>_run<00..29>.json`
* 汇总：`outputs/logs/post_decision/multirun/summary.json`、`learning_curves.csv`
* 图：`outputs/figures/post_decision/multirun/learning_curves_{winning_rate,total_score}.{pdf,png}`
  与报告图 `outputs/reports/full/figures/post_decision_multirun_*.pdf`
* 代码：`src/post_decision/multirun.py`（`python -m src.post_decision.multirun run|aggregate|plot`）

此前 500,000 局单-run 续训记录（seed=20240614、eval_seed=10240617）保留在
`outputs/logs/post_decision/extensions/<method>_ext500k/` 与
`outputs/checkpoints/post_decision/extensions/<method>_ext500k/`。

---


## 5. Web UI（统一入口已包含）

`src/post_decision/serving.py` 的 `PostDecisionModelProvider` 已接入统一七模型注册表
（`src/integration/model_registry.py` 的 `Post-Decision TD (500k)` 分组）：
`python -m main.play --port 8000` 的模型选择里直接可选 TD-Afterstate 与 Coupled Dual-TD，
与 Reproduce (2014) / Deep RL 的 5 个模型在同一列表、同一入口（不隔离）。

也可以用独立 provider 只开这两个模型：

```bash
python -m main.play --port 8000 --provider src.post_decision.serving:create_provider
```

它只读取 `outputs/checkpoints/post_decision_td_*.npz`，在 UI 里展示分组
「Post-Decision TD (500k)」的两张模型卡（含 trained_games / win_rate / mean_score / max_tile）。
`choose_action` 用 U 表做 `argmax_a [r + U(f(s,a))]`，返回 GAME 的 `Action`，不改动游戏状态。

---

## 6. 测试

```bash
/opt/miniconda3/envs/rl/bin/python -m unittest tests.post_decision -v   # 94 tests, OK
```

`tests/post_decision/` 覆盖：

* `test_coupled_dual_update.py`：手算两阶段数值正确性、`V(s'')` 必须来自“更新 A 之后”的 V 表
  （用共享 tuple 地址的稀疏权重验证 pre/post 会不同）、严格 `>` tie-break、终局 `y_U=0`、
  numba kernel 对纯 Python 参考实现的逐位一致性（含终端分支）。
* `test_checkpoint_resume.py`：checkpoint roundtrip、中断（`stop_after_games=8`）→ resume 与
  连续训练逐位一致（两方法）、产物齐全、metadata/status 等。
* `test_kernels_parity.py`：TD-Afterstate kernel 与 `src.reproduce.training.kernels` 同种子
  逐位一致（weights/scores/max_tiles/moves/rng），coupled dual 评估 == afterstate 评估。
* `test_config_tables.py`：协议不变量、20 个校验错误、表格与 topology 对齐。
* `test_report_cli.py`：Wilson CI、summary/plot、CLI parser 与子进程冒烟。
* `test_serving.py`：独立 PolicyProvider 的 descriptor / select / choose_action / 不可用处理。
* `test_multirun.py`：30-run 的 eval 点、均值 ± t 置信区间、聚合与出图冒烟（合成 30-run 数据）。

**既有测试**：`python main/test.py --quick` 在改动前后失败集合一致（跑前目录快照对比：
基线 HEAD worktree 与当前分支同为既有失败；这些失败来自本仓库快照缺少 reproduce/deep-rl 的
既有 checkpoint/日志等资产，与本次改动无关；`tests/post_decision` 全部通过）。
`tests/integration/test_dependency_boundaries.py` 只做了两处允许性改动：新的
`outputs/{checkpoints,logs,figures}/post_decision...` 路径加入白名单，并新增
`src.post_decision` 不得 import 其他分支的边界测试。

---

## 7. 环境说明：`.deps/` 与 numba

当前 `rl` conda 环境**没有安装 numba**（`requirements.txt` 却列出 `numba>=0.60`），
直接跑 `src.reproduce.training` 就会 `ModuleNotFoundError`。为不改动全局环境，
本次把与当前 Python 3.11 / x86_64 / numpy 1.26.4 兼容的
`numba==0.59.1` + `llvmlite==0.42.0` 安装到了仓库本地 `.deps/`（已 gitignore），
并在 `src/__init__.py` 与 `src/post_decision/__init__.py` 中做 sys.path 引导。
如果环境已自带 numba，这段引导是 no-op；也可 `pip install numba` 后删除 `.deps/`。

---

## 8. 目录速查

```text
configs/post_decision/{td_afterstate,td_coupled_dual}.yaml  协议配置
src/post_decision/config.py         YAML 解析 + 协议 dataclass 校验 + 路径
src/post_decision/tables.py         n-tuple 寻址表（+ src.common.game_rules 的规则表）
src/post_decision/kernels.py        Numba 训练/评估：TD-Afterstate、Coupled Dual-TD
src/post_decision/checkpoint.py     checkpoint 读写（原子写）
src/post_decision/trainer.py        训练/曲线评估/最终评估/resume/日志
src/post_decision/report.py         summary + 学习曲线/最终对比图
src/post_decision/multirun.py       30 次独立运行：train/aggregate/plot（报告主结果）
src/post_decision/serving.py        独立 GAME PolicyProvider
main/post_decision.py               CLI：train / evaluate / report / all / status

outputs/checkpoints/post_decision/<method>/{step_*,latest}.npz
outputs/checkpoints/post_decision_td_{afterstate,coupled_dual}.npz
outputs/checkpoints/post_decision/extensions/<method>_ext500k/...  # 500k 续训 checkpoint
outputs/logs/post_decision/{training,evaluation}/
outputs/logs/post_decision/{summary.json,final_comparison.csv}
outputs/logs/post_decision/extensions/<method>_ext500k/        # 500k 单-run 续训日志与评估
outputs/logs/post_decision/multirun/<method>_run<NN>.json      # 30 次独立运行逐 run 结果
outputs/logs/post_decision/multirun/{summary.json,learning_curves.csv}
outputs/figures/post_decision/{learning_curves,final_comparison,...}.{pdf,png}
outputs/figures/post_decision/multirun/learning_curves_{winning_rate,total_score}.{pdf,png}
outputs/reports/full/figures/post_decision_multirun_{winning_rate,total_score}.pdf
outputs/reports/full/full.{tex,pdf}               四算法数学模型+伪代码+结果
docs/post_decision/README.md                      本文档
```
