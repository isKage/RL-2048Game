# online — GitHub Pages 纯前端 2048

[首页](../index.html) 的在线游戏：2048 规则、TD-Afterstate n-tuple 推理与权重加载全部在浏览器本地完成，无后端。

- 线上：<https://isKage.github.io/RL-2048Game/online/>
- 本地一行命令（仓库根目录）：

```bash
python3 -m http.server 8000    # 打开 http://localhost:8000/online/
```

## 部署到 GitHub Pages

1. 推送 `index.html` 与 `online/` 到 `main`。
2. 仓库 **Settings → Pages → Build and deployment**：Source 选 **Deploy from a branch**，
   Branch 选 `main`、目录选 `/ (root)`，点 Save。
3. 等 Actions 的 `pages build and deployment` 变绿，访问
   <https://isKage.github.io/RL-2048Game/> 与 <https://isKage.github.io/RL-2048Game/online/>。

仓库需为 Public；必须通过 http(s) 访问（`file://` 下 ES Module / fetch 不工作）。
首次进入游戏会下载约 3.44 MB 的 `data/weights.bin`，之后全部在本地推理。

更新模型：覆盖 `online/checkpoints/post_decision_td_afterstate.npz`，重新导出权重后 push。

```bash
python3 online/tools/export_weights.py
node online/tools/verify_logic.mjs
```

## 文件

- `index.html` — 游戏页（沿用 `GAME/static` 的界面）
- `js/engine.js` — 2048 规则引擎；`js/policy.js` — n-tuple 推理；`js/api.js` — 本地版 GameApi
- `js/app.js`、`js/board-view.js`、`js/ambient.js` — 界面逻辑与动画
- `data/model.json`、`data/weights.bin` — 模型清单与 float32 权重（17 × 50,625）
- `tools/export_weights.py`、`tools/verify_logic.mjs` — 导出与回归脚本

训练复现与核心结果见根目录 [README.md](../README.md) 与 [final.tex](../agent-space/final/final.tex)。
