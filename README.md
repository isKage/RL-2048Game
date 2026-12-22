# RL-2048Game — 2048 强化学习实验平台（Reproduce 2014 · Deep RL · Post-Decision TD · 统一 Web UI）

## 快速开始：一条命令看模型下 2048

```bash
conda activate rl
pip install -r requirements.txt          # 只需安装一次
python -m main.play --port 8000
```

浏览器打开 **http://127.0.0.1:8000**，在右侧「RL MODEL」里选模型、切到「自动」即可观看模型自动下 2048
（也可以随时切回「手动」自己玩）。等价入口：`python main/play.py --port 8000`、`bash scripts/play.sh --port 8000`。

默认统一入口展示 **7 个已训练模型**（按分组）：

| 分组 | 模型 |
|---|---|
| Reproduce (2014) | Q-Learning、TD-State、TD-Afterstate |
| Deep RL | FC-CNN+TD-Afterstate、FC-CNN+Double DQN |
| Post-Decision TD (500k) | TD-Afterstate、Coupled Dual-TD |

`python -m main.play --port 8000` 的模型选择里直接可选 Post-Decision TD 的两个模型，与上面 5 个模型在同一列表、同一入口（不隔离）。

模型卡显示训练局数 / 胜率 / 均分等元数据；checkpoint 缺失时卡片会显示「不可用」及原因。
更多 UI 细节见 [`GAME/README.md`](GAME/README.md)。查看已训练模型**不需要**训练或评估。

---

## 三个实验分支

| 分支 | 内容 | 一键复现 / 入口 | 报告 · 文档 |
|---|---|---|---|
| **reproduce** | 2014 年 Szubert & Jaśkowski n-tuple TD 复现：Q-Learning / TD-State / TD-Afterstate（17 个 4-tuple，30 runs × 500,000 局） | `python main/reproduce.py` | [`outputs/reports/reproduce/reproduce.pdf`](outputs/reports/reproduce/reproduce.pdf) · [`docs/reproduce/doc.pdf`](docs/reproduce/doc.pdf) |
| **deep_rl** | FC-CNN + Global Embedding：FC-CNN+TD-Afterstate / FC-CNN+Double DQN | `bash scripts/train_deep_rl.sh all` | [`outputs/reports/deep-rl/deep_rl.pdf`](outputs/reports/deep-rl/deep_rl.pdf) · [`docs/deep-rl/doc.pdf`](docs/deep-rl/doc.pdf) |
| **post_decision** ★ | **新增 30 次独立运行 × 500,000 局：TD-Afterstate vs 新方法 Coupled Dual-TD**（17×4-tuple n-tuple，`alpha=0.0025`，`epsilon=0`，同种子、同一 1,000 局评估集） | `python -m main.post_decision all` | [`outputs/reports/full/full.pdf`](outputs/reports/full/full.pdf) · [`docs/post_decision/README.md`](docs/post_decision/README.md) |

三个分支的源码分别在 `src/reproduce/`、`src/deep_rl/`、`src/post_decision/`，配置在
`configs/{reproduce,deep_rl,post_decision}/`，结果在 `outputs/.../<branch>/`；
`src/common/` 只放共用的 2048 规则/环境，`src/integration/` 是统一 UI 的七模型薄注册表。
`GAME/` 是独立、零依赖的 2048 游戏 + Web UI（不 import `src/`）。

### post_decision 一键复现 ★

```bash
python -m src.post_decision.multirun run --workers 6   # 30 次独立运行 × 500,000 局（报告 §4 主结果）
python -m src.post_decision.multirun aggregate          # 30-run 均值 ± 95% CI
python -m src.post_decision.multirun plot               # 学习曲线图

python -m main.post_decision all          # 25,000 局初始协议 × 2（曲线评估 → 1,000 局最终评估 → summary + 图）
python -m main.post_decision train --method td_coupled_dual --resume --games 500000  # 续训至 500,000 局
python -m main.post_decision status
python -m unittest tests.post_decision -v # 94 项单元测试
```

**30 次独立运行 × 500,000 局结果**（每次 1,000 局最终评估；均值 ± 95% 置信区间半宽）：

| 方法 | Winning rate | Total score | CPU time [s] |
|---|---:|---:|---:|
| TD-Afterstate | 0.9033 ± 0.0077 | 51,282.7 ± 633.1 | 467.5 ± 12.2 |
| Coupled Dual-TD | 0.8811 ± 0.0050 | 46,701.4 ± 879.1 | 398.0 ± 11.5 |

学习曲线：`outputs/reports/full/figures/post_decision_multirun_{winning_rate,total_score}.pdf`；
30-run 数据：`outputs/logs/post_decision/multirun/`（逐 run JSON + summary.json + learning_curves.csv）；
代码：`src/post_decision/multirun.py`。
单-run 500,000 局续训记录保留在 `outputs/logs/post_decision/extensions/<method>_ext500k/` 与
`outputs/checkpoints/post_decision/extensions/<method>_ext500k/`；最新模型
`outputs/checkpoints/post_decision_td_{afterstate,coupled_dual}.npz`；
综合报告 `outputs/reports/full/full.{tex,pdf}`。
---

## 测试

```bash
python main/test.py                 # 全部 Python 测试（tests/ + GAME/tests/）
python main/test.py --quick         # 跳过慢速 CLI 子进程冒烟测试
python -m unittest tests.post_decision -v
```

`tests/reproduce/`、`tests/deep_rl/`、`tests/integration/`、`tests/report/` 为既有测试；
`tests/post_decision/` 为本次新增（两阶段更新数值正确性、终局边界、checkpoint 保存与断点续训一致性、
kernel 与 reproduce 的逐位 parity、config、report/CLI、独立 UI provider）。

---

## 目录结构（简）

```text
configs/{reproduce,deep_rl,post_decision}/   各分支协议配置
src/{reproduce,deep_rl,post_decision,common,integration}/
main/                 统一 UI 入口 main.play 与各分支训练/评估/报告入口（main/post_decision.py）
tests/                tests/{reproduce,deep_rl,post_decision,integration,report}/
docs/                 docs/post_decision/README.md、docs/reproduce/doc.pdf、docs/deep-rl/doc.pdf
GAME/                 独立 2048 游戏 + Web UI（PolicyProvider 接口）
outputs/              checkpoints / logs / figures / reports（各分支并列）
agent-space/          research 笔记（research.tex/pdf）、td 教程等
```

## 文档索引

- [`outputs/reports/full/full.pdf`](outputs/reports/full/full.pdf) — 本次综合报告：四类 RL 算法（Q-Learning、TD-State、TD-Afterstate、Coupled Dual-TD）的统一数学模型与伪代码 + 25k 结果
- [`docs/post_decision/README.md`](docs/post_decision/README.md) — post_decision 算法、配置、运行、checkpoint/resume 与 500,000 局结果说明
- [`outputs/reports/full/deep_rl_comparison.pdf`](outputs/reports/full/deep_rl_comparison.pdf) — 之前五种方法（reproduce + deep_rl）综合报告（原样保留）
- [`outputs/reports/reproduce/reproduce.pdf`](outputs/reports/reproduce/reproduce.pdf)、[`outputs/reports/deep-rl/deep_rl.pdf`](outputs/reports/deep-rl/deep_rl.pdf)、[`docs/reproduce/doc.pdf`](docs/reproduce/doc.pdf)、[`docs/deep-rl/doc.pdf`](docs/deep-rl/doc.pdf)
- [`GAME/README.md`](GAME/README.md) — 独立游戏 / UI、`PolicyProvider` 协议与 UI 测试
- `agent-space/research/research.pdf` — 后决策 MDP 理论与 Coupled Dual-TD 推导
