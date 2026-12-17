# RL-2048Game — 2048 强化学习实验平台（Reproduce 2014 + Deep RL + 统一 Web UI）

本项目包含两个**并列、相互独立**的 2048 强化学习实验分支，以及一个独立的 2048 Web UI：

- **reproduce** — 2014 年 Szubert & Jaśkowski 的 n-tuple TD 复现：**Q-Learning / TD-State / TD-Afterstate**（17 个 4-tuple 网络，30 runs × 500,000 games）；
- **deep-rl** — **FC-CNN + Global Embedding** 的两种 Deep RL 方法：**FC-CNN+TD-Afterstate / FC-CNN+Double DQN**（各 1 次正式 run）；
- **GAME/** — 独立的 2048 游戏与玻璃拟态 Web UI（只依赖 Python 标准库，不 import `src/`）；`src/integration/` 通过薄 `PolicyProvider` 适配层把五个已训练模型注入 UI。

> **本次只是目录结构整理**：`reproduce` 与 `deep-rl` 的源码、配置、checkpoint、日志、图表与报告已按分支并列归位；既有五种模型与全部实验结果**没有**被重新训练、重新评估或重算，checkpoint / 日志 / 图表 / 报告的数据内容逐字节保留（仅修正了报告源文件与文档中的路径文字，PDF 未重新编译）。迁移清单与逐项校验见 [`docs/structure-migration-manifest.json`](docs/structure-migration-manifest.json) 与 [`docs/structure-migration-report.md`](docs/structure-migration-report.md)。

---

## 1. 快速开始：启动 2048 可视化游戏（一条命令）

```bash
conda activate rl
pip install -r requirements.txt          # 只需安装一次，详见第 8 节
python -m main.play --port 8000
```

然后浏览器打开 **http://127.0.0.1:8000**。在右侧「RL MODEL」卡片中选择五个已训练模型之一，切到「自动」，即可看模型自动下 2048，也可以随时切回「手动」自己玩。这就是本项目唯一的推荐游戏入口。

- 等价写法（同一入口）：`python main/play.py --port 8000`；PowerShell 包装 ` .\scripts\play.ps1 --port 8000`；macOS / Linux / Git Bash 包装 `bash scripts/play.sh --port 8000`。
- 查看全部选项：`python -m main.play --help`。常用：`--port 0`（自动选空闲端口）、`--open-browser`、`--no-models`（仅手动模式，不加载任何模型）、`--provider MODULE:ATTR`（接入自定义 `PolicyProvider`）。
- 从**任意当前工作目录**用脚本路径启动也可以：`python D:\path\to\RL-2048Game\main\play.py --port 8000`（入口会把项目根加入包路径，资源路径全部基于项目根解析）。
- 查看已训练模型**不需要**训练或评估：直接启动 UI 即可。下面的训练 / 评估命令会写 `outputs/`，不是启动 UI 的必需步骤。

---

## 2. 游戏模式

### 2.1 手动游玩

方向键 / WASD / 拖拽 / 触屏滑动；`R` 键或「新游戏」重开。手动游玩不加载任何模型，也可用 `python GAME/run.py --port 8000` 单独运行 `GAME/` 的零依赖游戏。

### 2.2 RL 自动游玩：五种已训练模型（分组显示）

自动模式的选择器按两个实验分组展示五张模型卡：

| 分组 | 模型 | UI 模型 ID | checkpoint |
|---|---|---|---|
| **Reproduce (2014)** | Q-Learning | `q-learning` | `outputs/checkpoints/reproduce/q-learning.npz` |
| **Reproduce (2014)** | TD-State | `td-state` | `outputs/checkpoints/reproduce/td-state.npz` |
| **Reproduce (2014)** | TD-Afterstate | `td-afterstate` | `outputs/checkpoints/reproduce/td-afterstate.npz` |
| **Deep RL** | FC-CNN+TD-Afterstate | `fc_cnn_td_afterstate` | `outputs/checkpoints/deep-rl/fc_cnn_td_afterstate/final.pt` |
| **Deep RL** | FC-CNN+Double DQN | `fc_cnn_double_dqn` | `outputs/checkpoints/deep-rl/fc_cnn_double_dqn/final.pt` |

- 模型列表来自**显式注册表** [`src/integration/model_registry.py`](src/integration/model_registry.py)（不扫描 checkpoint 目录，不会把 cache/临时文件当成可选模型）；注册表记录显示名、分组、算法类型、checkpoint 相对路径与 adapter。
- 统一 provider 是 [`src/integration/adapters.py`](src/integration/adapters.py) 的 `UnifiedModelProvider`：它只把注册表的五个条目路由到两个分支各自的公开只读 provider（`src.reproduce.serving.policy_provider.RLModelProvider` / `src.deep_rl.ui_adapter.DeepRLModelProvider`），不改变模型结构、权重、预处理、动作编号或 greedy 行为。
- 模型卡显示训练局数 / 评估局数、胜率、均分等元数据；自动模式下可随时切换模型，当前选中的模型会高亮。
- **可用性**：某个 checkpoint 缺失或加载失败时，该模型卡片会明确显示「不可用」及原因（provider 的 `available: false` + `error`），不会静默回退到另一个算法，也不会用随机权重冒充已训练模型。
- 对外模型 ID 与整理前完全一致（`q-learning` / `td-state` / `td-afterstate` / `fc_cnn_td_afterstate` / `fc_cnn_double_dqn`），旧配置中的模型选择仍然有效。

### 2.3 Pause / Resume（RL 自动游玩暂停控件）

RL 自动运行（或已暂停）时，自动面板会显示 **Pause / Resume** 按钮：

- 点击 **Pause**：立即停止后续自动动作调度，棋盘、当前分数、已选模型与游戏状态保持不变；已在途的 autoStep 应答完成后也不会再触发下一步。
- 点击 **Resume**：从暂停前的同一个棋盘状态继续，不重开游戏、不重置模型、不重新加载 checkpoint、不重新抽取随机方块；始终只有一个 autoplay 循环，不产生重复 timer / loop 或加速。
- 游戏结束、切换模型、重开新游戏、切回手动模式时，暂停状态与执行句柄都会被清理；手动游玩不受该按钮影响。

### 2.4 速度、主题与其他既有功能

落子速度滑条 0.5×–8×（约 800 ms–50 ms/步）；浅色 / 深色主题、性能模式、`prefers-reduced-motion`、窄屏响应式。截图见 [`outputs/figures/ui/`](outputs/figures/ui/README.md)。UI 细节与 `PolicyProvider` 接口见 [`GAME/README.md`](GAME/README.md)。

---

## 3. 项目结构

`reproduce` 与 `deep-rl` 是并列、互不依赖的实验分支：源码分别在 `src/reproduce/` 与 `src/deep_rl/`，配置在 `configs/reproduce/` 与 `configs/deep_rl/`，结果在 `outputs/.../reproduce/` 与 `outputs/.../deep-rl/`。`outputs/reports/full/` 是**五种方法的综合报告**目录，不是第三个训练分支。

```text
RL-2048Game/
├── agent-prompts/                # 任务提示词（只读）
├── configs/
│   ├── reproduce/                # 2014 三种方法的 resolved 配置（q_learning/td_state/td_afterstate.yaml）
│   └── deep_rl/                  # 两种 Deep RL 方法的固定配置（原样保留）
├── docs/
│   ├── reproduce/                # 2014 复现的数学推导文档（doc.tex / doc.pdf）
│   ├── deep-rl/                  # Deep RL 文档（doc.tex / doc.pdf）
│   └── structure-migration*      # 本次结构整理的迁移清单、校验与报告
├── GAME/                         # 独立 2048 游戏 + Web UI（不 import src/）
├── main/                         # 统一 UI 入口 main.play + 训练/评估/测试入口
├── outputs/
│   ├── checkpoints/
│   │   ├── reproduce/            # q-learning.npz / td-state.npz / td-afterstate.npz + cache/
│   │   └── deep-rl/              # <method>/final.pt + cache/
│   ├── figures/
│   │   ├── reproduce/            # 2014 学习曲线（PDF/PNG）
│   │   ├── deep-rl/              # Deep RL 曲线与五方法合并曲线
│   │   └── ui/                   # UI 截图（独立 UI 资源）
│   ├── logs/
│   │   ├── reproduce/{training,evaluation,cache}/
│   │   └── deep-rl/{fc_cnn_td_afterstate,fc_cnn_double_dqn,report,_audit}/
│   └── reports/{reproduce,deep-rl,full}/
├── scripts/                      # bash / PowerShell 一行命令包装
├── src/
│   ├── reproduce/                # 2014 复现代码包（agents, models, training, serving, utils）
│   ├── deep_rl/                  # Deep RL 实现（原样保留，仅更新 import 路径）
│   ├── common/                   # 两侧共用的 2048 规则内核 + 通用环境协议/适配（无算法）
│   └── integration/              # 五模型注册表 / loader / UnifiedModelProvider（薄集成，无算法）
├── tests/
│   ├── reproduce/                # 2014 复现测试（含 reference_slow.py）
│   ├── deep_rl/                  # Deep RL 测试
│   ├── integration/              # 注册表 / 五模型加载 / 推理 parity / 依赖边界 / 入口测试
│   └── report/                   # 报告绘图/表格脚本（保持原职责）
├── requirements.txt              # reproduce + deep-rl + UI 的统一依赖清单
└── README.md
```

### 3.1 源码边界（本次整理）

- 原根级 `src/agents/`、`src/models/`、`src/training/`、`src/serving/`、`src/utils/` 已迁移为 `src/reproduce/...`；原 `src/__init__.py` 的文档迁入 `src/reproduce/__init__.py`，`src/__init__.py` 现在是顶层包说明。
- 原 `src/envs/`（`Game2048Env` 与 `Environment` 协议）是算法无关的**通用环境协议/适配**，同时也是 Deep RL 测试的对照基准，因此迁入 `src/common/envs/`；两边使用同一份实现。
- 原 `src/training/kernels.py` 的 2048 棋盘规则原语（`apply_move_nb`、`add_random_tile_nb`、`is_terminal_nb`、`max_exponent`、`_next_rand` 等）与 `src/training/tables.py` 的行规则查找表，被 Deep RL 的 `env_adapter.py` / `rollout.py` 直接使用，已**原样**抽到 `src/common/game_rules.py`；`src/reproduce/training/kernels.py` 与 `tables.py` 改为从 `src.common.game_rules` 导入同一份函数（n-tuple 寻址相关的表仍留在 reproduce）。
- `src/reproduce` 不 import `src.deep_rl`，`src.deep_rl` 不 import `src.reproduce`，`src.common` 不依赖任何分支，`src.integration` 只依赖两分支公开的只读 provider 接口；`tests/integration/test_dependency_boundaries.py` 用 AST 做静态校验。
- 原根级 `config.py` 的**纯实验参数**迁到 `configs/reproduce/*.yaml`，**代码部分**（路径常量、tuple 布局推导、CLI 默认值与辅助函数、YAML 读取器）保留在 [`src/reproduce/config.py`](src/reproduce/config.py)；根目录 `config.py` 已移除，所有引用改为 `from src.reproduce import config`。
- 测试按分支并列：`tests/reproduce/`、`tests/deep_rl/`、`tests/integration/`；`tests/report/` 保持原职责。
- 旧的根级 `src/<module>` 目录不再保留（无兼容 shim，因为项目内没有外部旧 import 调用方；所有内部引用已迁移）。

---

## 4. 实验结果

### 4.1 Reproduce（2014，三种 n-tuple TD 方法）

30 次独立重复 × 每次 500,000 局训练，1,000 局最终评估（均值 ± 95% CI 半宽）：

| Algorithm | Winning rate | Total score | CPU time [s] |
|---|---:|---:|---:|
| Q-Learning | 0.4757 ± 0.0065 | 20394.8 ± 154.8 | 191.1 ± 6.3 |
| TD-State | 0.9426 ± 0.0035 | 68708.8 ± 986.8 | 1937.5 ± 139.4 |
| TD-Afterstate | 0.9033 ± 0.0077 | 51282.7 ± 633.1 | 740.4 ± 29.4 |

- 完整报告：[`outputs/reports/reproduce/reproduce.pdf`](outputs/reports/reproduce/reproduce.pdf)（源文件 `reproduce.tex`，图表位于 `outputs/reports/reproduce/figures/`）。
- 数学模型与实现推导：[`docs/reproduce/doc.pdf`](docs/reproduce/doc.pdf)。
- 学习曲线：`outputs/figures/reproduce/learning_curves_winning_rate.{pdf,png}`、`..._total_score.{pdf,png}`。
- UI 自动模式使用的三个模型是各算法 30 个 run 中最终胜率最高者（仅用于展示，不参与上表统计）：Q-Learning run13（51.50% / 21161.2）、TD-State run1（96.20% / 70588.2）、TD-Afterstate run29（92.40% / 53819.7）。

### 4.2 Deep RL（FC-CNN + Global Embedding，两种方法）

每种方法 1 次正式 run（**一次训练 run，不报告跨 run SD/CI**）；最终模型在固定 1,000 个 evaluation seed 上 greedy 评估；方括号为 evaluation-game-level 95% CI：

| 方法 | 实际训练局数 | Winning rate | 平均总分 | 训练 CPU [s] |
|---|---:|---:|---:|---:|
| FC-CNN+TD-Afterstate | 500,000 | 0.9630 [0.9494, 0.9730] | 174,841.9 [169,827.8, 179,862.2] | 55,748.0 |
| FC-CNN+Double DQN † | 250,000（planned 500,000） | 0.0000 [0.0000, 0.0038] | 4,300.9 [4,158.2, 4,446.6] | 30,228.9 |

† FC-CNN+Double DQN 在 250,000 局（planned 500,000）经用户授权 early stop，固定配置未学到 2048；不是 500,000 局结果，不能与 500,000 局结果等同。两种方法的统计口径（1 次训练 run、evaluation-game-level CI）与 2014 的 30-run 跨训练重复区间**不可混用**，详见报告。

- Deep RL 报告：[`outputs/reports/deep-rl/deep_rl.pdf`](outputs/reports/deep-rl/deep_rl.pdf)（源文件 `deep_rl.tex`）。
- 五种方法综合报告：[`outputs/reports/full/deep_rl_comparison.pdf`](outputs/reports/full/deep_rl_comparison.pdf)（源文件 `deep_rl_comparison.tex`）。
- Deep RL 文档：[`docs/deep-rl/doc.pdf`](docs/deep-rl/doc.pdf)。
- 曲线：`outputs/figures/deep-rl/`（两种方法各自曲线 + 五方法合并曲线）。

---

## 5. 训练与评估命令

以下命令会启动训练/评估并写 `outputs/`，**不是启动 UI 的必要步骤**。本次结构整理没有重跑它们；既有结果全部保留。

### 5.1 Reproduce (2014)

```bash
python main/train.py --algorithm td-afterstate --run 0 --promote   # 单个 run；promote 写 outputs/checkpoints/reproduce/<algorithm>.npz
python main/reproduce.py                                            # 完整实验：30 runs × 3 算法 × 500,000 局
python main/reproduce.py --runs 1 --workers 3                       # 快速 pilot
python main/reproduce.py --skip-training                            # 仅重新聚合 / promote（不训练）
python main/evaluate.py --all --games 1000                          # 评估已 promote 的三个模型
python tests/report/plot_results.py                                 # 重绘学习曲线（会写 outputs/figures/reproduce/）
```

- 默认 `--checkpoint-dir outputs/checkpoints/reproduce`、`--log-dir outputs/logs/reproduce/training`。
- `main/reproduce.py` 的完整实验会重写 `outputs/logs/reproduce/training/` 与 `outputs/checkpoints/reproduce/`；**不要**在已完成的结果上误跑。
- `--backend python` 为纯 Python 参考训练器（慢，仅适合小规模核对）。

### 5.2 Deep RL（FC-CNN）

```bash
bash scripts/train_deep_rl.sh all                                    # 训练两种方法（默认配置）
python -m main.train_deep_rl --method fc_cnn_double_dqn --config configs/deep_rl/fc_cnn_double_dqn.yaml
python -m main.train_deep_rl --method fc_cnn_td_afterstate --resume  # 中断后续跑同一 run
python -m main.evaluate_deep_rl --all                                # 评估两种方法，生成单独结果
python -m main.compare_deep_rl --include-existing-2014               # 只读 2014 基线日志，生成五方法比较
```

- 等价的 PowerShell 包装在 `scripts/*_deep_rl.ps1`；完整参数以各脚本 `--help` 为准。
- 这些入口默认只读既有 Deep RL checkpoint / 日志（`outputs/checkpoints/deep-rl/`、`outputs/logs/deep-rl/`），并读取 2014 基线 `outputs/logs/reproduce/training/`。
- `main/play_deep_rl.py` 仍保留为 Deep-RL-only 的兼容播放入口（使用 `src.deep_rl.ui_adapter.DeepRLModelProvider`）；**推荐**统一入口 `python -m main.play`。

---

## 6. 配置位置

- **reproduce**：`configs/reproduce/q_learning.yaml`、`td_state.yaml`、`td_afterstate.yaml`。三份文件是已完成 30-run 实验的 **resolved config**（`alpha=0.0025`、`epsilon=0.0`、500,000 games、1,000 eval games、25,000 间隔、200 curve eval games、`seed_base=20240614`、`eval_seed_offset=1_000_003`、17 个 4-tuple 的 layout 等），数值逐项等于 `outputs/logs/reproduce/training/summary.json` 的 `protocol` 与 90 个 run 的 `config` 块（对比见 `docs/structure-migration/config-diff.json`）。
- 读取器：[`src/reproduce/config.py`](src/reproduce/config.py)（内置 YAML 子集解析器，**不要求安装 PyYAML**），同时导出原 `config.py` 的全部常量与 helper（`ALGORITHMS`、`ALPHA`、`TUPLE_CELLS`、`run_seed`、`ensure_output_dirs` …），CLI 默认值、参数优先级与行为保持不变。
- **deep-rl**：`configs/deep_rl/fc_cnn_td_afterstate.yaml`、`fc_cnn_double_dqn.yaml`（原样保留，未改写）；正式运行的 resolved 配置在 `outputs/logs/deep-rl/<method>/config_resolved.yaml`。
- 训练脚本的 CLI 覆盖参数全部保留（`--games`、`--alpha`、`--seed` …）。

---

## 7. 结果位置

| 类型 | reproduce | deep-rl | 其他 |
|---|---|---|---|
| checkpoints | `outputs/checkpoints/reproduce/*.npz` + `reproduce/cache/` | `outputs/checkpoints/deep-rl/<method>/final.pt` + `cache/` | — |
| logs | `outputs/logs/reproduce/{training,evaluation,cache}/` | `outputs/logs/deep-rl/{<method>,report,_audit}/` | — |
| figures | `outputs/figures/reproduce/` | `outputs/figures/deep-rl/` | `outputs/figures/ui/`（UI 截图） |
| reports | `outputs/reports/reproduce/` | `outputs/reports/deep-rl/` | `outputs/reports/full/`（五方法综合） |

- 2014 checkpoint 格式（`ntuple-v1`）：`.npz` 含 `weights`、`tuple_cells`、`num_values`、`tuple_length`、`num_tuples`、`metadata`（JSON 字符串，含算法、种子、训练配置与最终指标）。
- 2014 训练日志：`outputs/logs/reproduce/training/<alg>_run<NN>.{csv,json,console.log}`、`summary.json`、`learning_curves.csv`。
- Deep RL 导出：`outputs/logs/deep-rl/report/`（`merged_curves.csv`、`merged_final_table.csv`、`comparison_manifest.json` 等）。
- UI 截图 / 静态资源在 `outputs/figures/ui/`，不属于任何实验分支。
- 本次迁移把 reproduce 的 3 个最终 checkpoint、180 个 cache checkpoint、272 份 training 日志、5 份 evaluation 日志、1 份 campaign_console 日志、4 张学习曲线等移入 `outputs/.../reproduce/`（SHA-256 均与迁移前一致）。

---

## 8. 依赖安装

推荐 Python 3.11 + `numpy 2.4.x` / `numba 0.68.x`（项目在 `rl` conda 环境下完成实验与测试）。

```bash
conda create -n rl python=3.11 -y
conda activate rl
pip install -r requirements.txt
```

`requirements.txt` 现在是**统一清单**（原 `requirements-deep-rl.txt` 已合并并删除）：`numpy>=2.0`、`numba>=0.60`、`matplotlib>=3.8`、`pypdfium2>=4.30`、`pillow>=10.0`、`torch>=2.0`、`pyyaml>=6.0`。

- 不装 `torch` 也能运行 2014 reproduce 的训练 / 评估 / 报告（`main.play --no-models` 的手动 UI 也可用）；Deep RL 的 UI 推理与训练需要 `torch`。
- `pyyaml` 是 `configs/deep_rl/*.yaml` 的首选解析器；没有 PyYAML 时 `src/deep_rl/config_io.py` 用内置小解析器。reproduce 的 YAML 由 `src/reproduce/config.py` 内置解析器读取，不依赖 PyYAML。
- 本次没有升级 / 降级 / 改动当前 conda 环境中的任何包。
- 可选工具：重编译 LaTeX 文档需 Tectonic；UI E2E / 截图需 Node + Chrome + `puppeteer-core`（装在仓库外临时目录，不属于 Python 依赖）。

---

## 9. 测试与验证

```bash
python main/test.py                 # 全部 Python 测试（tests/ + GAME/tests/）
python main/test.py --quick         # 跳过慢速 CLI 子进程冒烟测试
python main/test.py --game-only     # 只跑 GAME 测试
python -m unittest discover -s tests -t . -p "test_*.py"
```

- `tests/reproduce/`：原 2014 全套测试（环境 / 模型 / 学习器 / Numba 内核与 `reference_slow.py` 的逐位对照 / 训练器 / CLI / 报告绘图）。
- `tests/deep_rl/`：Deep RL 全套测试（编码、目标、rollout 适配、Double DQN、checkpoint、UI adapter 等）。
- `tests/integration/`（新增）：五模型注册表、统一 provider 分组与可用性、五个 checkpoint 只读加载、固定 observation 的迁移前后动作 parity（16 块棋盘 × 5 模型 = 80 个动作，与迁移前一致）、依赖边界静态检查、统一入口 `python -m main.play` 与从其它工作目录启动的 HTTP 冒烟测试、配置 resolved 对比与路径布局。
- `GAME/tests/`：2048 规则、HTTP 服务；`GAME/tests/ui/` 是真实 headless-Chrome E2E（包括模型分组显示与 Pause / Resume 六项测试）。运行方式见 [`GAME/tests/ui/README.md`](GAME/tests/ui/README.md)。
- 本次迁移的逐文件审计：`docs/structure-migration-manifest.json`（原路径 / 目标路径 / 大小 / SHA-256 / 类别）、`docs/structure-migration/config-diff.json`、`docs/structure-migration/inference-parity.json`、`docs/structure-migration-report.md`。

---

## 10. 更多文档

- [`GAME/README.md`](GAME/README.md) — 独立游戏/UI、`PolicyProvider` 协议与 UI 测试。
- [`docs/reproduce/doc.pdf`](docs/reproduce/doc.pdf) — 2014 复现的数学模型与实现推导。
- [`docs/deep-rl/doc.pdf`](docs/deep-rl/doc.pdf) — Deep RL 两种方法的数学建模、网络结构与训练目标。
- [`outputs/reports/reproduce/reproduce.pdf`](outputs/reports/reproduce/reproduce.pdf)、[`outputs/reports/deep-rl/deep_rl.pdf`](outputs/reports/deep-rl/deep_rl.pdf)、[`outputs/reports/full/deep_rl_comparison.pdf`](outputs/reports/full/deep_rl_comparison.pdf) — 已完成的实验结果报告。
- [`docs/structure-migration-report.md`](docs/structure-migration-report.md) — 本次结构整理的迁移报告（路径映射汇总、SHA-256 对账、测试结果、未重训证据）。
- `2048-master/` — 2014 论文与 Java 参考实现（只读，不参与运行）。
