# RL-2048Game — From Pre- to Post-Decision Temporal Difference

More info: [https://iskage.github.io/RL-2048Game/](https://iskage.github.io/RL-2048Game/)

2048 强化学习的后决策状态时序差分（PDS-TD）实验：Q-Learning、TD-State、TD-Afterstate 与 Coupled Dual-TD。
推导与完整实验见 [agent-space/final/final.tex](agent-space/final/final.tex)（[PDF](agent-space/final/final.pdf)）。

## 一行命令展示 UI

```bash
conda activate rl && python -m main.play --port 8000
```

浏览器打开 <http://127.0.0.1:8000>，切到「自动」即可看模型下 2048。

纯前端（GitHub Pages）版本：[index.html](index.html) 是首页，[online/](online/) 是浏览器本地推理的在线 2048
（无需后端，部署见 [online/README.md](online/README.md)；本地预览：`python3 -m http.server 8000` → <http://localhost:8000/online/>）。

## 复现

```bash
# 三种 2014 方法（Q-Learning / TD-State / TD-Afterstate）：30 次独立运行 × 500,000 局
python main/reproduce.py

# Post-Decision 两种方法（TD-Afterstate / Coupled Dual-TD）：30 次独立运行 × 500,000 局
python -m src.post_decision.multirun run --workers 6
python -m src.post_decision.multirun aggregate
python -m src.post_decision.multirun plot
```

## 核心结果

500,000 局 / 次训练，30 次独立运行，均值 ± 95% 置信区间半宽；每次运行 1,000 局最终评估，α = 0.0025。

| 方法 | Winning rate | Average total score | CPU time [s] |
|---|---:|---:|---:|
| Q-Learning | 0.4757 ± 0.0065 | 20,394.8 ± 154.8 | 191.1 ± 6.3 |
| TD-State | **0.9426 ± 0.0035** | **68,708.8 ± 986.8** | 1,937.5 ± 139.4 |
| TD-Afterstate (Post-Decision TD) | 0.9033 ± 0.0077 | 51,282.7 ± 633.1 | 467.5 ± 12.2 |
| Coupled Dual-TD | 0.8811 ± 0.0050 | 46,701.4 ± 879.1 | 398.0 ± 11.5 |

- Q-Learning 最差：它不利用已知规则，要从 50 万局里同时学会滑动规则与出块期望。
- TD-State 与 TD-Afterstate 都利用了规则，胜率超过 90%；TD-State 精确枚举出块期望拿到最高分，但单步约 112 次查表。
- Coupled Dual-TD 单步只需 5 次查表，训练最快，但胜率与均分略低于 TD-Afterstate。

> CPU 时间取自 `final.tex` 的两张结果表：Q-Learning / TD-State 来自论文方法复现实验，
> TD-Afterstate / Coupled Dual-TD 来自 post-decision 实验的 6 进程并行设置，不同表不可直接横向比较
> （论文复现表中 TD-Afterstate 为 740.4 ± 29.4 s）。
