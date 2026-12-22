# post_decision 验收自检记录

日期：2026-12-21。工作目录：`/Users/shukunjun/Desktop/code/antigravity/RL-2048Game`。
Python：`/opt/miniconda3/envs/rl/bin/python`（3.11.13；numba 走 `.deps/` 引导）。

## 1. 单元测试

```bash
cd /Users/shukunjun/Desktop/code/antigravity/RL-2048Game
/opt/miniconda3/envs/rl/bin/python -m unittest tests.post_decision -v
# -> Ran 94 tests ... OK   (7 test modules + reference_step.py)
/opt/miniconda3/envs/rl/bin/python -m unittest tests.integration.test_dependency_boundaries -q
# -> Ran 10 tests ... OK
```

覆盖：两阶段更新数值正确性（含 V(s'') 必须取更新 A 之后的 V 表）、严格 `>` tie-break、终局 y_U=0、
coupled-dual kernel 与纯 Python 参考实现逐位一致、afterstate kernel 与 reproduce kernel 逐位 parity、
checkpoint roundtrip、`stop_after_games=8` 中断 → resume 与连续训练逐位一致（两方法）、
`save_every` 间隔 checkpoint、resume 验证、summary/CI、CLI、独立 UI provider、30-run 均值 ± t CI 聚合与出图。

## 2. 既有测试对照（baseline HEAD worktree vs 当前）

`python main/test.py --quick`：

| | core tests (tests/) | GAME tests |
|---|---|---|
| 基线 HEAD worktree（`git worktree add`，无本次改动） | 10 failures / 10 errors / 12 skipped（557 tests） | 1 failure（135 tests） |
| 当前分支 | 10 failures / 10 errors / 12 skipped | 1 failure |

失败集合一致，均为**本仓库快照缺失 reproduce / deep-rl 既有 checkpoint、日志、图表资产**以及一个
GAME 并发读 flake、一个 macOS `/var` vs `/private/var` 路径 resolve 断言（均与本次改动无关）；
`tests/post_decision` 的 89 项（加入 2 项 schedule 测试前）在全局 run 中全部通过。
另外 `tests/integration/test_dependency_boundaries.py` 作了允许性改动：
`outputs/{checkpoints,logs,figures}/post_decision...` 路径加入白名单；新增
`src.post_decision` 不得 import 其他分支的边界测试；允许 integration 层仅通过
`src.post_decision.serving` 的公共 provider 接入（默认 `main.play` 七模型注册表已包含
Post-Decision TD (500k) 分组的两个模型）。

> 注：`main/test.py` 的既有测试会在 `outputs/` 下留下空的 `checkpoints/reproduce`、
> `logs/reproduce`、`figures/reproduce` 目录（测试副作用，跑后已清理，不影响结果）。
> 连续第二次跑时这 2 个“目录存在性”断言会从 fail 变 pass（属既有测试的顺序依赖）。

## 3. 产物（30 次独立运行 × 500,000 局，1,000 局 final eval）

| 文件 | 状态 |
|---|---|
| `configs/post_decision/{td_afterstate,td_coupled_dual}.yaml` | ✓ 2 份 resolved 协议 |
| `src/post_decision/` | ✓ config / tables / kernels / checkpoint / trainer / report / multirun / serving |
| `outputs/logs/post_decision/multirun/<method>_run<00..29>.json` | ✓ 30 次独立运行逐 run 结果（30 × 2） |
| `outputs/logs/post_decision/multirun/{summary.json,learning_curves.csv}` | ✓ 30-run 聚合 |
| `outputs/figures/post_decision/multirun/learning_curves_{winning_rate,total_score}.{pdf,png}` | ✓ 30-run 学习曲线 |
| `main/post_decision.py` | ✓ `all / train / evaluate / report / status` |
| `outputs/checkpoints/post_decision/extensions/<method>_ext500k/step_*.npz` + `latest.npz` | ✓ 500,000 局续训 checkpoint（2,500 局一档，至 500,000） |
| `outputs/logs/post_decision/extensions/<method>_ext500k/<method>_{train_log,final_eval}.json` | ✓ 500k 训练日志与 final eval |
| `outputs/checkpoints/post_decision/<method>/step_{02500..25000}.npz` + `latest.npz` | ✓ 25k 初始协议记录 |
| `outputs/checkpoints/post_decision_td_{afterstate,coupled_dual}.npz` | ✓ 最新模型（500k） |
| `outputs/logs/post_decision/{training,evaluation,summary.json,final_comparison.csv}` | ✓ 25k 初始协议 |
| `outputs/figures/post_decision/*.{pdf,png}` | ✓ 25k 学习曲线 / 最终对比 / 最大方块分布 |
| `outputs/reports/full/full.{tex,pdf}` | ✓ 7 页，xelatex 两遍成功（30 次独立运行结果） |
| `outputs/reports/full/figures/post_decision_multirun_{winning_rate,total_score}.pdf` | ✓ 30-run 学习曲线图 |
| `docs/post_decision/README.md`, `README.md` | ✓ |
| `agent-space/research/research.{tex,pdf}` | ✓ 已删除 Deep-RL 描述，6 页，xelatex 成功 |

## 4. 边界 / git 状态

`git status --short`（最终）只出现：`.gitignore`、`README.md`、两份 post_decision 配置、
`src/__init__.py`（numba path 引导）、`tests/integration/test_dependency_boundaries.py`，
以及新增的 `docs/post_decision/`、`main/post_decision.py`、`src/post_decision/`、
`tests/post_decision/`、`outputs/reports/full/full.{tex,pdf}` + 2 个 30-run 学习曲线 pdf 图、
`outputs/reports/post_decision/summary.md`。
`GAME/`、`src/reproduce/`、`src/deep_rl/`、`configs/reproduce/`、`configs/deep_rl/`、
既有 reproduce/deep-rl/full 报告文件：**无改动**（`git diff` 为空）。
`outputs/logs|figures|checkpoints/post_decision/` 按仓库既有惯例被 gitignore 规则忽略
（文件在磁盘上齐全）；`.deps/` 已加入 gitignore。

## 5. 主结果（30 次独立运行 × 500,000 局，每次 1,000 局最终评估）

| 方法 | Winning rate | Total score | CPU time [s] |
|---|---:|---:|---:|
| TD-Afterstate | 0.9033 ± 0.0077 | 51,282.7 ± 633.1 | 467.5 ± 12.2 |
| Coupled Dual-TD | 0.8811 ± 0.0050 | 46,701.4 ± 879.1 | 398.0 ± 11.5 |

（30 次运行均值 ± 95% CI 半宽，t_{0.975,29} = 2.0452。CPU time 为 6 进程并行测量，含争用开销。）
同 run 配对差（TD-Afterstate − Coupled Dual-TD）：胜率 +2.21 个百分点（95% CI 半宽 0.95），
平均总分 +4,581.3 ± 1,088.8。TD-Afterstate 的 30-run 数值与 2014 复现完全一致
（0.9033 ± 0.0077 / 51,282.7 ± 633.1）。
