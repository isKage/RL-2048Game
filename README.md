# RL-2048Game — 2048 强化学习实验平台（n-tuple TD + 可视化 UI）

一个独立、可扩展的 2048 强化学习项目：内置 **17 个 4-tuple 的 n-tuple 网络**与 **Q-Learning / TD-State / TD-Afterstate** 三种时序差分方法，提供 Numba 加速训练、可断点续训的实验调度、学习曲线与统计汇总，以及一个独立的玻璃拟态 Web UI——可以手动游玩，也可以在自动模式下**选择已训练的 RL 模型**对弈并调节落子速度。项目按“RL 实验平台”组织，方便继续接入你自己写的新模型。

> 方法出处：n-tuple 时序差分学习参考 M. Szubert 与 W. Jaśkowski, *Temporal Difference Learning of N-Tuple Networks for the Game 2048*, IEEE Conference on Computational Intelligence and Games (CIG), 2014（论文与 Java 参考实现保留在只读目录 `2048-master/` 中，不参与本项目运行）。

---

## 1. 快速开始：可视化 UI（选模型自动对弈）

**这是最推荐的展示方式**：打开 Web UI，在右侧选择已训练的 RL 模型，切到「自动」，即可看模型自动下 2048；也可以随时切回「手动」自己玩，或拖动速度滑条调整落子节奏。

![自动模式：选择 TD-Afterstate 自动对弈](outputs/figures/ui/auto-mode.png)

### 1.1 先激活环境（Windows / macOS 通用）

```bash
conda activate rl        # 换成你自己的环境名即可；项目不依赖固定环境名
```

如果还没有创建环境，见[第 2 节](#2-环境安装windows--macos-通用)。脚本只使用**当前终端已激活环境**里的 `python`，不会自动 `conda activate` 或猜测环境名。

### 1.2 一行命令启动（激活环境之后）

```bash
python main/play.py --port 8000
```

然后浏览器打开 **http://127.0.0.1:8000** 。也可以用包装脚本：

| 平台 / 终端 | 命令 |
|---|---|
| 任意平台（最通用） | `python main/play.py --port 8000` |
| macOS / Linux / Git Bash / WSL | `bash scripts/play.sh --port 8000` |
| Windows PowerShell | `.\scripts\play.ps1 --port 8000` |

启动后可以在 UI 里：

- **选择 RL 模型**：右侧「RL MODEL」卡片列出 `outputs/checkpoints/*.npz` 中已训练的模型；每张卡片显示训练局数 / 评估局数、胜率、均分；自动模式下可随时切换模型，当前选中的模型会高亮。
- **自动 / 手动**：玻璃分段控件一键切换；手动支持方向键 / WASD / 拖拽 / 触屏，自动模式下按方向键或点击「手动」会立即交还控制权。
- **落子速度**：0.5×–8× 滑条（约 800 ms–50 ms/步），自动对弈节奏可随时调整；可暂停/继续、重新开局。
- **外观与适配**：浅色/深色主题、性能模式、`prefers-reduced-motion`、窄屏响应式；截图见 `outputs/figures/ui/`。

常用选项（`python main/play.py --help` 查看全部）：

```bash
python main/play.py --port 8000 --open-browser           # 启动并打开浏览器
python main/play.py --checkpoint-dir outputs/checkpoints  # 扫描指定目录的 checkpoint（默认）
python main/play.py --no-models --port 8000              # 仅手动模式，不加载模型
python main/play.py --provider my_models.provider:create_provider --port 8000   # 接入自定义模型提供者
```

当前已训练好的模型（放在 `outputs/checkpoints/`，UI 会自动发现）：

| 模型 | checkpoint | 说明 |
|---|---|---|
| Q-Learning | `q-learning.npz` | 4 个动作值网络，`V_UP/V_RIGHT/V_DOWN/V_LEFT` |
| TD-State | `td-state.npz` | 1 个状态值网络，EVALUATE 对随机新方块求期望 |
| TD-Afterstate | `td-afterstate.npz` | 1 个 afterstate 值网络，EVALUATE 用动作后的 afterstate |

若 `outputs/checkpoints/` 里没有模型，自动模式会显示空状态提示（手动模式仍可玩）；先训练或 promote 一个模型即可，见[第 5 节](#5-训练与评估)。

### 1.3 其他相关入口

```bash
python GAME/run.py --port 8000                            # 独立运行 2048 + UI（仅手动；零第三方依赖）
python main/play.py --provider GAME.tests.mock_provider:MockPolicyProvider --port 8000  # 用内置启发式 mock 预览自动模式
```

`GAME/` 是独立的小游戏与 UI 包（只依赖 Python 标准库，**不 import `src/`**）；`main/play.py` 通过 `PolicyProvider` 协议把 RL 模型注入进去。更多 UI/接口细节见 [`GAME/README.md`](GAME/README.md)。

---

## 2. 环境安装（Windows / macOS 通用）

推荐 Python 3.11（项目在 Python 3.11 + numpy 2.4.6 + numba 0.68.1 下完成全量实验与测试；numba 对较新的 Python 版本支持可能滞后）。

```bash
conda create -n rl python=3.11 -y
conda activate rl
pip install -r requirements.txt
```

`requirements.txt` 包含：`numpy`、`numba`、`matplotlib`、`pypdfium2`、`pillow`。

- **Windows**：推荐 PowerShell 或 Git Bash。PowerShell 里直接 `python main/...` 最稳；`.\scripts\*.ps1` 是等价包装。若 PowerShell 执行策略拦截 `.ps1`，用 `python main/...` 或 `powershell -ExecutionPolicy Bypass -File .\scripts\play.ps1 --port 8000`。
- **macOS / Linux**：`conda activate rl` 后直接 `python main/...` 或 `bash scripts/...`（脚本兼容 macOS 自带 bash 3.2，无 GNU 专有参数）。
- **WSL（Windows 上的 `bash`）**：如果在 PowerShell 已 `conda activate rl`，WSL 会继承 Windows 的 `PATH`；`scripts/*.sh` 会自动回退使用 Windows 的 `python.exe`。也可以直接用 PowerShell 的 `python main/play.py`。WSL 启动时打印的 `localhost 代理` 警告来自 WSL 本身，不影响使用。
- **指定解释器**：不想依赖 PATH 时可以 `PYTHON=/path/to/python bash scripts/play.sh --port 8000`（PowerShell：`$env:PYTHON = "C:\path\to\python.exe"; .\scripts\play.ps1 --port 8000`）。
- **可选依赖**：重新编译 LaTeX 文档/报告需要 [Tectonic](https://tectonic-typesetting.github.io/)（XeTeX；Windows 本机在 `C:\Tools\tectonic\tectonic.exe`，macOS 可用 Homebrew 安装）；UI E2E/截图脚本需要 Node + 本机 Chrome + `puppeteer-core`（装在仓库外临时目录，不在 `requirements.txt` 中）。只运行训练、评估、UI 不需要这些。

验证环境：

```bash
python -c "import numpy, numba, matplotlib; print(numpy.__version__, numba.__version__)"
```

---

## 3. 一行命令速查（先激活环境）

| 目的 | 直接运行（任意平台，推荐） | 打包脚本（bash / PowerShell） |
|---|---|---|
| **可视化 UI：选 RL 模型自动对弈** | `python main/play.py --port 8000` | `bash scripts/play.sh --port 8000` / `.\scripts\play.ps1 --port 8000` |
| 独立 2048 游戏（仅手动，零依赖） | `python GAME/run.py --port 8000` | — |
| 运行全部测试 | `python main/test.py` | `bash scripts/test.sh` / `.\scripts\test.ps1` |
| 快速测试（跳过慢速 CLI 冒烟） | `python main/test.py --quick` | `bash scripts/test.sh --quick` / `.\scripts\test.ps1 --quick` |
| 训练单个 run | `python main/train.py --algorithm td-afterstate --run 0 --promote` | `bash scripts/train.sh ...` / `.\scripts\train.ps1 ...` |
| 完整实验（30 runs × 3 算法 × 500k 局） | `python main/reproduce.py` | `bash scripts/reproduce.sh` / `.\scripts\reproduce.ps1` |
| 快速 pilot（每算法 1 个 run） | `python main/reproduce.py --runs 1 --workers 3` | `bash scripts/reproduce.sh --runs 1 --workers 3` |
| 仅聚合/重新 promote（不训练） | `python main/reproduce.py --skip-training` | `bash scripts/reproduce.sh --skip-training` |
| 评估已 promote 的三个模型 | `python main/evaluate.py --all --games 1000` | `bash scripts/evaluate.sh --all --games 1000` |
| 评估任意 checkpoint | `python main/evaluate.py --checkpoint outputs/checkpoints/td-afterstate.npz --games 1000` | `bash scripts/evaluate.sh ...` |
| 纯 Python 参考实现交叉验证 | `python main/evaluate.py --checkpoint ... --games 20 --backend python` | 同上加 `--backend python` |
| 重绘学习曲线 | `python tests/report/plot_results.py` | `bash scripts/plot_results.sh` / `.\scripts\plot_results.ps1` |
| 用启发式 mock 预览自动模式 | `python main/play.py --provider GAME.tests.mock_provider:MockPolicyProvider --port 8000` | — |
| TD-State 终止后继对照实验 | `python tests/report/td_state_terminal_diagnostic.py --games 100000` | — |

说明：`scripts/reproduce.sh` 是完整实验调度脚本（名称沿用），内部调用 `main/reproduce.py`；任何命令加 `--help` 可查看全部参数。

---

## 4. 目录结构

```text
RL-2048Game/
├── GAME/                      # 独立 2048 游戏 + Web UI（仅标准库，不 import src/）
│   ├── game2048.py            #   纯 Python OOP 规则：Action / Board / Game2048
│   ├── server.py              #   ThreadingHTTPServer + JSON API + PolicyProvider 协议
│   ├── run.py                 #   独立入口：python GAME/run.py
│   ├── static/                #   index.html / css / js（玻璃拟态 UI、动画、Canvas 环境光）
│   └── tests/                 #   GAME 引擎/服务测试 + UI E2E 与截图脚本
├── src/                       # RL 核心 Python 包
│   ├── envs/                  #   Game2048Env（与 GAME.game2048 对齐的环境适配层）
│   ├── models/                #   NTupleNetwork / QValueFunctions / ntuple-v1 npz 序列化
│   ├── agents/                #   NtupleAgent、RandomAgent、TD learners（Q/State/Afterstate）
│   ├── training/              #   Numba 内核、快速训练器、实验汇总、纯 Python 参考训练器
│   ├── utils/                 #   EvalResult、evaluate_agent、TrainLogger（CSV/JSON）
│   └── serving/               #   RLModelProvider：把 checkpoints 注入 GAME Web UI
├── main/                      # 入口编排（只调用 src / GAME 的类与函数）
│   ├── play.py                #   启动 Web UI 并注入 RL 模型（支持 --provider 自定义模型）
│   ├── train.py               #   训练单个 run（Numba / 纯 Python 后端）
│   ├── reproduce.py           #   30×3 完整实验调度器（并行、断点续训、汇总、promote）
│   ├── evaluate.py            #   评估 checkpoint / 汇总表
│   └── test.py                #   运行 tests/ 与 GAME/tests/ 测试套件
├── scripts/                   # 一行命令入口（先激活环境；bash + PowerShell 双版本）
│   ├── _common.sh / _common.ps1  # 解析当前激活环境的 Python（不猜环境名）
│   ├── play.sh / play.ps1        # 启动带 RL 模型的 Web UI
│   ├── train.sh / train.ps1      # 训练单个 run
│   ├── reproduce.sh / reproduce.ps1  # 完整实验 / 断点续训 / 汇总
│   ├── evaluate.sh / evaluate.ps1    # 评估模型
│   ├── test.sh / test.ps1            # 运行测试
│   └── plot_results.sh / plot_results.ps1  # 生成学习曲线图
├── tests/                     # 测试 + 绘图/结果展示脚本（与核心代码分离）
│   ├── test_*.py              #   单元测试（环境/模型/学习器/内核/训练/CLI/报告）
│   ├── reference_slow.py      #   逐行直译算法的慢速参考实现（内核语义锚点）
│   └── report/                #   plot_results.py、table_results.py、终止后继诊断脚本
├── docs/reproduce/            # doc.tex / doc.pdf：n-tuple TD 的数学模型与实现推导
├── outputs/
│   ├── checkpoints/           #   最终模型 q-learning.npz / td-state.npz / td-afterstate.npz
│   │   └── cache/             #   每个 run 的可恢复缓存：<alg>_run<NN>_latest.npz / _final.npz
│   ├── logs/training/         #   每 run 的 CSV/JSON/console 日志、summary.json、learning_curves.csv
│   ├── logs/evaluation/       #   评估结果 JSON
│   ├── figures/               #   学习曲线（PDF/PNG）与 UI 截图（outputs/figures/ui/）
│   └── reports/reproduce/     #   本次实验报告（reproduce.tex/pdf + 矢量图）
├── config.py                  # 路径、默认实验协议、17-tuple 布局、算法标签
├── requirements.txt           # Python 依赖
├── README.md
└── 2048-master/               # 参考 Java 实现与论文（只读资料，未修改、不参与运行）
```

---

## 5. 训练与评估

### 5.1 内置的三种 n-tuple TD 方法

- **网络**：17 个 4-tuple（4 行 + 4 列 + 9 个 2×2 方块），每个 tuple 的 LUT 大小 15⁴ = 50,625，总权重 860,625；编码 c=15（空格=0，2^k 方块=k，k>14 截断为 14），权重零初始化。
- **Q-Learning**：4 个网络 `V_UP, V_RIGHT, V_DOWN, V_LEFT`；`EVALUATE(s,a)=V_a(s)`；更新 `V_a(s) ← V_a(s)+α(r + max_{a'} V_{a'}(s'') − V_a(s))`（终局后继取 0）。
- **TD-State**：1 个状态值网络；`EVALUATE(s,a)=r + Σ_{s''} P(s,a,s'')V(s'')`，对 afterstate 的每个空格等概率选格、以 0.9/0.1 放置 2/4 方块枚举全部后继；更新 `V(s) ← V(s)+α(r+V(s'')−V(s))`（终局后继取 0）。
- **TD-Afterstate**：1 个 afterstate 值网络；`EVALUATE(s,a)=r+V(T(s,a))`；更新所选 afterstate `s'`：`target=0`（若 s'' 终局）否则 `max_{a'}[r_next+V(T(s'',a'))]`，`V(s') ← V(s')+α(target−V(s'))`。
- **更新约定**：与参考 Java `NTuples.update` 一致，对 17 个 tuple 各按 `ΔLUT_i[addr_i] = α(target−V(s))` 更新（一次更新使 V 改变 17·α·error）；贪心动作选择为“严格大于取首个最大动作”，动作枚举顺序 UP/RIGHT/DOWN/LEFT；无显式探索（ε=0）。

### 5.2 默认实验协议（`config.py`）

| 参数 | 值 | 说明 |
|---|---|---|
| `ALGORITHMS` | `q-learning`, `td-state`, `td-afterstate` | 内置三种 TD 方法 |
| `ALPHA` | `0.0025` | 学习率 |
| `EPSILON` | `0.0` | 无显式探索（贪心） |
| `TRAIN_GAMES` | `500_000` | 每个 run 的训练局数 |
| `NUM_RUNS` | `30` | 每个算法的独立重复次数（均值 ± 95% CI 半宽） |
| `EVAL_GAMES` | `1_000` | 最终评估局数 |
| `CURVE_EVAL_INTERVAL` | `25_000` | 学习曲线评估间隔（共 20 个点） |
| `CURVE_EVAL_GAMES` | `200` | 曲线每个点的评估局数 |
| `SAVE_EVERY` | `25_000` | 可恢复缓存写入间隔 |
| `TRAIN_CHUNK_GAMES` | `5_000` | Numba 单批训练局数（中断时最多丢一批） |
| `SEED_BASE` | `20_240_614` | run r 训练种子 = `SEED_BASE+r`；最终评估种子 = 训练种子 + `EVAL_SEED_OFFSET` |
| `NUM_VALUES` | `15` | 编码值数 c=15 |
| `NUM_TUPLES` / `TUPLE_WEIGHTS` | `17` / `50_625` | 17 个 4-tuple，每 tuple 15⁴ 项 |
| `TUPLE_CELLS` | 4 行 + 4 列 + 9 个 2×2 方块 | 单元组按行优先排序 |

### 5.3 训练

```bash
# 单个 run（--promote 会把最终模型写到 outputs/checkpoints/<algorithm>.npz）
python main/train.py --algorithm td-afterstate --run 0 --promote

# 快速 pilot：每个算法 1 个 run，24 核机器上可再调 --workers
python main/reproduce.py --runs 1 --workers 3

# 完整实验：30 runs × 3 算法 × 500,000 局（Numba，24 进程并行）
python main/reproduce.py
```

- 每个 run 每 25,000 局做一次 200 局贪心评估（学习曲线点），每 25,000 局写一次可恢复缓存 `outputs/checkpoints/cache/<alg>_run<NN>_latest.npz`；500,000 局结束时做 1,000 局最终评估并写 `_final.npz` 与 CSV/JSON/console 日志。
- 中断（Ctrl-C / 断电 / 失败）后重新执行**同一条命令**即可从各自最新缓存继续，已完成的 run 自动跳过；`--no-resume` 可强制从头；`--run-ids 0,1,2` 只跑指定 run。
- 全部结束后自动聚合 `outputs/logs/training/summary.json`、`learning_curves.csv`，并把每个算法最终胜率最高的 run 复制为 `outputs/checkpoints/<algorithm>.npz`。
- `main/reproduce.py --skip-training` 只重新聚合与 promote；`--dry-run` 打印将执行的命令。
- `--backend python` 为纯 Python 参考训练器，仅适合几十~几百局的小规模核对（慢）。

### 5.4 评估与绘图

```bash
python main/evaluate.py --all --games 1000        # 三个 promote 模型，共用一组评估种子
python main/evaluate.py --list                    # 列出 outputs/checkpoints 下的模型与元数据
python main/evaluate.py --checkpoint outputs/checkpoints/td-afterstate.npz --games 1000
python main/reproduce.py --skip-training          # 重算 summary.json / learning_curves.csv 并重新 promote
python tests/report/plot_results.py               # 重绘 learning_curves_*.{pdf,png}
```

### 5.5 常用命令行覆盖

- `main/train.py` / `main/reproduce.py`：`--algorithm`、`--run`、`--games`、`--alpha`、`--epsilon`、`--eval-interval`、`--curve-eval-games`、`--final-eval-games`、`--save-every`、`--chunk-games`、`--seed`、`--checkpoint-dir`、`--log-dir`、`--resume`、`--promote`、`--backend {numba,python}`、`--quiet`。
- `main/reproduce.py` 额外：`--runs`、`--run-ids`、`--workers`、`--no-resume`、`--skip-training`、`--no-promote`、`--dry-run`。
- `main/play.py`：`--host`、`--port`、`--open-browser`、`--seed`、`--checkpoint-dir`、`--provider`、`--no-models`、`--quiet`。

---

## 6. 当前实验结果（内置三种方法）

以下为 **30 次独立重复**、每次 500,000 局训练后的 1,000 局最终评估结果（均值 ± 95% 置信区间半宽；`t_{0.975,29}=2.0452`）：

| Algorithm | Winning rate | Total score | CPU time [s] |
|---|---:|---:|---:|
| Q-Learning | 0.4757 ± 0.0065 | 20394.8 ± 154.8 | 191.1 ± 6.3 |
| TD-State | 0.9426 ± 0.0035 | 68708.8 ± 986.8 | 1937.5 ± 139.4 |
| TD-Afterstate | 0.9033 ± 0.0077 | 51282.7 ± 633.1 | 740.4 ± 29.4 |

胜率 = 1,000 局中出现 2048 方块的比例；Total score = 1,000 局总分的均值；CPU time 为学习阶段 CPU 时间（不含评估、JIT 预热与 I/O）。

用于 UI 自动模式的模型为各算法 30 个 run 中最终胜率最高者（仅用于演示与手动交互，不参与上表统计）：

| 模型 | run | 胜率 | 均分 | 训练局数 |
|---|---:|---:|---:|---:|
| Q-Learning | run13 | 51.50% | 21161.2 | 500,000 |
| TD-State | run1 | 96.20% | 70588.2 | 500,000 |
| TD-Afterstate | run29 | 92.40% | 53819.7 | 500,000 |

### 6.1 学习曲线

![Winning rate vs training games](outputs/figures/learning_curves_winning_rate.png)

![Total score vs training games](outputs/figures/learning_curves_total_score.png)

曲线为 30 次 run 的均值，阴影为 95% CI 半宽；每 25k 局评估一次（每次 200 局），末点 500k 为 1,000 局最终评估。矢量 PDF 见 `outputs/figures/learning_curves_*.pdf`，报告内嵌副本在 `outputs/reports/reproduce/figures/`。

### 6.2 观察

- **Q-Learning** 在 500k 局时仍明显上升（25k 时胜率约 0.7%，500k 时 47.57%，总分 20,394.8），尚未饱和；若要继续提升可延长训练或调参。
- **TD-State** 是当前实现下表现最好的方法：25k 局时胜率已达 68.35%，最终 94.26% / 68,708.8；30 个 run 的最终胜率在 92.4%–96.2% 之间。
- **TD-Afterstate** 在约 20 万局后进入 0.88–0.91 的胜率平台，总分仍继续上升，最终 90.33% / 51,282.7；30 个 run 的最终胜率在 83.2%–92.4% 之间。
- **CPU 时间**：Q-Learning 191.1 s < TD-Afterstate 740.4 s < TD-State 1,937.5 s。这与算法结构一致：Q-Learning 每步 4 次网络求值；TD-Afterstate 评估 4 个确定性 afterstate；TD-State 还需枚举随机新方块的全部后继状态。
- **终止状态约定（TD-State 实现细节）**：TD-State 的 `EVALUATE` 需在 afterstate 的所有可能后继上求期望；当 afterstate 仅剩 1 个空格时，落子后可能形成满盘终局。本实现按 MDP 约定 `V(terminal)=0`（概率质量保留、价值取 0；终局棋盘从不作为决策状态 `s` 出现，也不被训练），与 Q-Learning、TD-Afterstate 的终局处理一致。对照实验 `tests/report/td_state_terminal_diagnostic.py`（10 万局、单 seed、200 局评估）显示：把未受训练约束的网络终局输出计入 EVALUATE 会显著降低性能（本实现 89.5% / 48,070；仅在 EVALUATE 计入终局输出 80.0% / 36,217；EVALUATE 与更新目标都计入 42.5% / 21,837），因此不推荐按字面把终局网络输出用于动作评估。

实验的完整报告在 [`outputs/reports/reproduce/reproduce.pdf`](outputs/reports/reproduce/reproduce.pdf)，数学模型推导在 [`docs/reproduce/doc.pdf`](docs/reproduce/doc.pdf)。

---

## 7. 接入你自己的模型（扩展指南）

项目把“游戏/UI”（`GAME/`）、“模型提供者”（`PolicyProvider`）与“训练/评估”（`src/`、`main/`）解耦，后续加新模型时一般不需要改 UI：

### 7.1 任意模型接入 UI：实现 `PolicyProvider` + `--provider`

`GAME` 只要求 provider 实现三个方法（详见 [`GAME/README.md`](GAME/README.md) 第 4 节与 `GAME/tests/mock_provider.py`）：

```python
# my_models/provider.py（放在项目根目录或 PYTHONPATH 可导入的位置）
class MyProvider:
    def list_models(self):
        return [{
            "id": "my-model",
            "name": "My Model",
            "algorithm": "my-method",
            "trained_games": 100_000,
            "win_rate": 0.80,
            "mean_score": 30_000.0,
            "description": "my new model",
        }]

    def select_model(self, model_id):
        return self.list_models()[0]

    def choose_action(self, game):
        legal = game.board.legal_actions()
        return legal[0] if legal else None   # 替换成你的策略（返回 GAME.game2048.Action）

def create_provider():
    return MyProvider()
```

```bash
# 激活环境后：module:attribute（可以是实例、类或零参工厂）
python main/play.py --provider my_models.provider:create_provider --port 8000
```

也可以直接把 provider 传给 `GAME.server.run_server(provider=...)`。`list_models()` 返回的 `id/name/algorithm/trained_games/eval_games/win_rate/mean_score/description` 会显示在 UI 的模型卡片中；`choose_action(game)` 只读取 `game.board`，不要修改 server 持有的游戏状态。

### 7.2 复用 n-tuple 网络与训练管线

- **只换策略/评估方式**：复用 `NTupleNetwork`/`QValueFunctions` 与 `ntuple-v1` checkpoint，参考 `src/agents/ntuple_agent.py`、`src/agents/base.py` 的 `Agent` 接口（`choose_action(env)`）；环境为 `src/envs/game2048_env.py`。
- **新增一种可训练算法**：在 `config.ALGORITHMS`/`ALGORITHM_LABELS` 中登记；在 `src/training/`（内核/训练器）与 `src/agents/` 中实现训练与推理；checkpoint 以 `ntuple-v1` npz 保存，`metadata["algorithm"]` 填你的算法名，并在 `src/agents/ntuple_agent.py::mode_for_algorithm` 与 `src/serving/policy_provider.py` 中补上模式映射，UI 即可自动发现该模型。
- **非 n-tuple 模型（DQN、CNN、搜索类等）**：训练/保存格式完全自由；推荐实现一个上面的 `PolicyProvider` 供 UI 使用；评估可复用 `src/utils/evaluation.py` 的 `evaluate_agent`，或用 `GAME.game2048` 自写评估循环。
- 现有的汇总/绘图/报告脚本（`tests/report/plot_results.py`、`table_results.py`）按当前 3 个内置算法组织；新增算法后，如果希望进入同一张表/曲线，需要扩展 `config.ALGORITHMS` 与 `tests/report/common.py` 的期望集合；也可以复用其样式函数写自己的脚本。
- **保持隔离**：不要让 `GAME/` import `src/`；游戏/UI 与 RL 代码只通过 `PolicyProvider` 通信，这样新模型可以独立演进。

---

## 8. Web UI 与 `GAME/` 独立游戏

- **独立运行**：`python GAME/run.py --port 8000`（仅 Python 标准库 + `GAME/static/`；手动模式；零第三方依赖）。
- **接入 RL**：`python main/play.py --port 8000`（`RLModelProvider` 扫描 `outputs/checkpoints/*.npz`；无模型时自动模式给出友好提示，手动照常可玩）。
- **手动 / 自动**：玻璃分段控件随时切换；手动支持方向键 / WASD / 拖拽 / 触屏；自动模式下按方向键会切回手动。
- **自动模式**：模型选择器显示每个模型的训练局数/评估局数/胜率/均分，可随时切换模型或暂停；速度滑条 0.5×–8×。
- **视觉与动效**：macOS 控制中心风格玻璃拟态（低饱和极光背景、毛玻璃棋盘、玻璃方块高光/内阴影、低饱和统一色系、深浅色自适应）；滑动/合并/新方块/分数滚动/结束遮罩动画，仅使用 transform/opacity 与轻量 Canvas；尊重 `prefers-reduced-motion`，提供性能模式。
- **无障碍与响应式**：键盘可操作、ARIA/焦点可见、窄屏不溢出；`prefers-reduced-motion` / 性能模式下关闭粒子与背景流动。
- **截图**（`outputs/figures/ui/`，元数据与重拍说明见 [`outputs/figures/ui/README.md`](outputs/figures/ui/README.md)）：`desktop-light.png`、`desktop-dark.png`、`midgame.png`、`auto-mode.png`、`auto-mode-dark.png`、`gameover.png`、`win.png`、`narrow.png`、`narrow-auto.png`、`reduced-motion.png`、`low-perf.png`、`no-models.png`（桌面 1440×900 / 窄屏 390 宽）。
- **UI 测试**：Python 侧 `GAME/tests/test_game2048.py`、`test_server.py`；浏览器 E2E 与截图在 `GAME/tests/ui/`（`run-e2e.ps1`，需 Node + Chrome；E2E 72/72 通过，真实模型截图由 `RLModelProvider` 驱动）。

---

## 9. 输出文件与 checkpoint 格式

- **最终模型**：`outputs/checkpoints/q-learning.npz`、`td-state.npz`、`td-afterstate.npz`（每个算法取 30 个 run 中最终胜率最高者；`metadata` 记录 `selected_run`、`selection`、最终指标、训练配置）。
- **缓存（断点续训）**：`outputs/checkpoints/cache/<alg>_run<NN>_latest.npz`（每 25,000 局覆盖写入，含权重、RNG 状态、历史评估行）与 `<alg>_run<NN>_final.npz`（500,000 局完成时）。
- **checkpoint 格式（ntuple-v1）**：`.npz` 含 `weights`（float64；形状 `(17, 50625)` 或 Q 的 `(4, 17, 50625)`，顺序 `[UP, RIGHT, DOWN, LEFT]`）、`tuple_cells`、`num_values`、`tuple_length`、`num_tuples`、`metadata`（JSON 字符串）。
- **训练日志**：`outputs/logs/training/<alg>_run<NN>.csv`（`trained_games, win_rate, mean_score, std_score, max_tile, eval_games, cpu_time_seconds`）、`.json`（配置、逐评估行、最终指标、checkpoint 路径）、`.console.log`。
- **汇总**：`outputs/logs/training/summary.json`（每算法均值/标准差/95% CI 半宽、逐 run 指标）、`learning_curves.csv`（长表：algorithm, trained_games, eval_games, n_runs, win_rate_mean/std/ci_half, score_mean/std/ci_half）。
- **评估输出**：`outputs/logs/evaluation/eval_all_<timestamp>.json`。
- **图表与报告**：`outputs/figures/learning_curves_*.{pdf,png}`、`outputs/figures/ui/*.png`、`outputs/reports/reproduce/reproduce.{tex,pdf}`、`docs/reproduce/doc.{tex,pdf}`。

---

## 10. 测试与正确性验证

```bash
python main/test.py             # 全部测试（核心 + GAME）；约 40 秒
python main/test.py --quick     # 跳过慢速 CLI 子进程测试
python main/test.py --game-only # 只跑 GAME 测试
```

- 全量测试：`tests/` **218** 项 + `GAME/tests/` **131** 项，共 **349** 项；覆盖环境/模型/学习器/内核/训练器/CLI/报告/绘图/GAME 规则与 HTTP 服务。
- **快慢双实现交叉验证**：`tests/reference_slow.py` 逐行直译三种算法；`tests/test_training.py` 验证 Numba 内核与它在随机初始权重下整局训练/评估的每一步走法、得分、最大方块与最终 860,625 维权重完全一致（误差 < 1e-11），分块调用（断点续训）与单次调用逐位一致。
- 行/列移动、奖励、终局判定与 `GAME/game2048.py` 在随机棋盘上逐动作对齐（滑动后先消空格再合并、每步每块最多合并一次、初始两格 90% 2 / 10% 4）。
- 训练器端到端（CSV/JSON 日志、npz 格式、断点续训、promote）与 `RLModelProvider` 注入、UI E2E 均由测试覆盖。
- 每次运行的 CPU 时间用 `time.process_time()` 统计训练内核调用（不含 JIT 预热、评估与 I/O）；训练前先做 1 局 warmup。

---

## 11. 实现约定与注意事项

- **随机性**：SplitMix64 训练流，run r 种子 = `SEED_BASE + r`；最终评估独立种子 = 训练种子 + `1_000_003`（1,000 局）；学习曲线评估独立流（训练种子 + `1_000_004`，每点 200 局）。
- **统计**：均值、样本标准差、95% CI 半宽 = `t_{0.975,n-1}·s/√n`（n=30 时 t=2.0452）。
- **贪心与平局**：严格大于取首个最大动作；动作枚举顺序 UP/RIGHT/DOWN/LEFT（`reference_slow` 与快速内核共享同一顺序，保证逐位对拍）。
- **tile 指数截断**：编码 c=15（0..14，最大 16384）；若出现 32768（指数 15）则编码截断为 14（奖励仍按真实值）；统计中极少数超界局不影响结论。
- **CPU 时间**：不同硬件/实现之间不可直接比较；同一机器上方法间相对快慢有意义（Q < TD-Afterstate < TD-State）。
- **Git**：仓库仅初始化并暂存（`git add`），未执行 `commit`；`.gitignore` 使文档/报告只追踪 `.tex` 与 `.pdf` 交付物，模型、日志、图片等生成物不入库；`.gitattributes` 固定 `.sh`/`.py`/`.md`/`.tex` 等为 LF、`.ps1` 为 CRLF，避免 Windows↔macOS 换行问题。
- **原项目只读**：`2048-master/` 未做任何修改，仅作为参考资料保留；本项目未实现 symmetric network 或 3×2 长方形 tuple。

---

## 12. 常见问题（Troubleshooting）

- **`PYTHON: unbound variable` / 找不到 Python**：脚本不再自动激活环境；请先在当前终端 `conda activate rl`。脚本会打印它尝试过的解释器与缺失模块，并提示如何激活；也可以用 `PYTHON=/path/to/python` 指定。
- **`ModuleNotFoundError: No module named 'numba'`**：当前激活的不是训练环境；执行 `conda activate rl` 并对齐 `requirements.txt`。`python -c "import numpy, numba"` 应无报错。
- **Windows 上 `bash` 进入 WSL / 出现 `wsl: 检测到 localhost 代理配置` 警告**：这是 WSL 自身的提示，可忽略。脚本会自动尝试 Windows `python.exe`；最稳妥的是用 PowerShell 运行 `python main/play.py --port 8000` 或 `.\scripts\play.ps1 --port 8000`。
- **PowerShell 拒绝运行 `.ps1`**：用 `powershell -ExecutionPolicy Bypass -File .\scripts\play.ps1 --port 8000`，或直接 `python main/play.py --port 8000`。
- **端口被占用**：换端口 `--port 8001`；`--port 0` 让系统选空闲端口（启动日志会打印实际地址）。
- **UI 里没有模型可选**：确认 `outputs/checkpoints/*.npz` 存在；先运行 `python main/train.py --algorithm td-afterstate --run 0 --promote` 或完整实验；可用 `python main/evaluate.py --list` 检查。
- **重新生成截图/E2E**：见 `GAME/tests/ui/README.md`（`run-e2e.ps1 -Mode screenshots` 只拍预置场景；`-Mode real` 用真实 checkpoint 重拍模型相关截图）。
