# 2048 · 在线版（GitHub Pages 静态部署）

这个目录是 **RL-2048Game** 的纯前端在线版本：打开一个静态页面就能玩 2048，
并可以让训练好的 **TD-Afterstate** 4-tuple n-tuple 网络替你在浏览器里自动落子。

- 首页（项目展示 + 训练曲线 + 部署指南）：仓库根目录的 [`index.html`](../index.html)
- 在线游戏：`online/index.html`（即 `https://isKage.github.io/RL-2048Game/online/`）

和 `GAME/` 下的本地服务器版本（`GAME/server.py` + `main/play.py`）不同，
这里 **没有任何后端**：2048 规则、n-tuple 推理、模型权重加载都在浏览器里完成，
站点可以直接托管在 GitHub Pages 上。

---

## 1. 目录结构

```
online/
├── index.html                 # 游戏页面（沿用 GAME/static 的界面）
├── css/style.css              # 界面样式
├── js/
│   ├── engine.js              # 2048 规则引擎（GAME/game2048.py 的 JS 移植）
│   ├── policy.js              # TD-Afterstate n-tuple 网络的浏览器推理
│   ├── api.js                 # 本地版 GameApi（替代原来的 fetch("/api/...")）
│   ├── app.js                 # 界面逻辑（GAME/static/js/app.js）
│   ├── board-view.js          # 棋盘动画
│   └── ambient.js             # 背景动效
├── data/
│   ├── model.json             # 模型清单：网络布局、指标、训练曲线
│   └── weights.bin            # float32 权重，17 × 50,625，3,442,500 字节
├── checkpoints/
│   └── post_decision_td_afterstate.npz   # 原始 checkpoint（浏览器不直接读）
├── tools/
│   └── export_weights.py      # 从 .npz 重新生成 data/model.json + weights.bin
└── README.md                  # 本文件
```

浏览器只会加载 `platform` 上的静态文件：

1. `online/index.html` → `css/style.css` → `js/app.js`
2. `js/app.js` 通过 `api.js` 启动 `engine.js`（本地 2048 对局）
3. 第一次用到模型（初始加载 / 切到「自动」模式）时，`policy.js` 会下载
   `data/model.json` 和 `data/weights.bin`（约 3.44 MB），之后全部在本地推理。

`online/checkpoints/*.npz` 留作溯源和重新导出用；如果你想让站点更小，可以删掉它
（不影响在线游戏），但首页/本 README 的说明里仍然引用了这个路径。

---

## 2. 在 GitHub 上开启 GitHub Pages（线上展示）

仓库：<https://github.com/isKage/RL-2048Game>

### 第 1 步：把文件推到 `main`

在仓库根目录执行：

```bash
git add index.html online
git commit -m "Add GitHub Pages online 2048 demo"
git push origin main
```

> 只 `git add index.html online`，不要把工作区里其它无关改动带进这次提交。

### 第 2 步：在仓库设置里打开 Pages

1. 打开仓库主页 → **Settings**（顶部标签）
2. 左侧栏找到 **Pages**
3. **Build and deployment → Source** 选择 **Deploy from a branch**
4. **Branch** 选择 `main`，目录选择 **`/ (root)`**
5. 点击 **Save**

要求：仓库必须是 **Public（公开）**（GitHub Free 账户的 Pages 只支持公开仓库）。
不需要写任何 workflow、也不需要构建命令 —— 这是纯静态站点。

### 第 3 步：等待并访问

保存后，GitHub 会在仓库的 **Actions** 里跑一个名为
「pages build and deployment」的任务，通常 30 秒～1 分钟变绿。然后访问：

| 页面 | 地址 |
| --- | --- |
| 首页（项目展示、训练曲线、部署指南） | <https://isKage.github.io/RL-2048Game/> |
| 在线游戏 | <https://isKage.github.io/RL-2048Game/online/> |

之后每次 `git push origin main` 都会自动重新发布，约 1 分钟生效。

### 常见问题

- **404 / 页面空**：确认 `index.html` 在仓库**根目录**、`online/` 也一起被推上去了；
  回到 Settings → Pages 看 Branch 是否为 `main` + `/ (root)`；等 Actions 的任务变绿再刷新。
- **只有 README 没有页面**：说明还没选 Pages 的 branch，或者选成了别的分支。
- **模型列表一直加载失败**：打开浏览器控制台看是否是 `online/data/weights.bin` 404（路径或文件缺失），
  或者网络较慢。首次加载需要下载约 3.44 MB。
- **本地双击 `index.html` 不能用**：`file://` 下浏览器的 ES Module 和 `fetch` 会被拦截。
  在仓库根目录运行 `python3 -m http.server 8000`，然后访问
  <http://localhost:8000/online/>（或 <http://localhost:8000/> 首页）。
- **以后加了下划线开头的文件**：Jekyll 可能忽略它；可以在仓库根目录放一个空的 `.nojekyll`。
  当前这份站点不依赖 `.nojekyll`。
- **自定义域名**：Settings → Pages → Custom domain，按提示配置 DNS 即可；不影响本项目路径。

---

## 3. 模型推理细节（为什么浏览器里也能还原 Python 的策略）

原策略在 [`src/post_decision/serving.py`](../src/post_decision/serving.py) 的
`_greedy_action_from_u` 里：

```
a* = argmax_a [ r(s, a) + U(afterstate(s, a)) ]      （只在合法方向里选）
```

- 动作顺序：`0=UP, 1=RIGHT, 2=DOWN, 3=LEFT`
- 只在 `afterstate != 当前棋盘` 的合法方向里比较
- **严格大于**（`>`）才更新最优动作 → 并列时保留更靠前的动作（UP 优先）
- `r` 是这一步合并得到的分数（两数之和）
- `U` 是 17 个 4-tuple 查找表的和

### 权重与寻址

- checkpoint 的 `weights` 形状是 `(17, 50625)`，`tuple_cells` 给出了 17 个 4-tuple
  （4 行、4 列、9 个 2×2 方块）的 16 个格子编号（row-major，0..15）。
- 每格编码为 2 的指数（空 = 0，2 = 1，4 = 2，……），并 clamp 到 `max_exponent = 14`。
- 一个 4-tuple 的地址 = `e0 * 3375 + e1 * 225 + e2 * 15 + e3`（15 进制；权重
  `position_weights = (3375, 225, 15, 1)`）。
- 导出时把 float64 权重转成 **little-endian float32**：`17 × 50625 × 4 = 3,442,500` 字节。
  在 7,573 个可达状态上对比过，float32 舍入没有改变任何一次 argmax；另外在 996 个状态上
  与 Python `_greedy_action_from_u` 的决策 **996/996 完全一致**。

### 和 Python 的两处「有意」差异

1. **随机数**：`engine.js` 用 Mulberry32 生成随机方块的位置和数值（位置均匀、4 的概率 0.1），
   与 Python `random.Random` 不等价 —— 所以同一 seed 下 JS 和 Python 的刷块序列不同，
   但规则、转移、奖励、动画轨迹一致（`200/200` 次滑合并、`80/80` 条 transition 轨迹对比通过）。
2. **大指数截断**：n-tuple 查表时指数 clamp 到 14（对应 16384），与 checkpoint
   的 `max_exponent` 一致；正常对局最多到 8192，不触及这个边界。

### 导出器

修改了 checkpoint 之后，重新生成浏览器用的权重：

```bash
python3 online/tools/export_weights.py
# 或者指定：python3 online/tools/export_weights.py --checkpoint online/checkpoints/xxx.npz
```

脚本只依赖 numpy，输出：

- `online/data/weights.bin`：float32，行优先，`weights[t]` 对应第 t 个 tuple
- `online/data/model.json`：`network`（tupleCells 等）、`model`（卡片指标）、
  `evaluation`（最大方块分布）、`history`（训练曲线 `[局数, 胜率, 均分, 最大方块]`）

把这两个文件和 `online/js/policy.js` 一起部署后，页面指标、曲线会自动更新。

---

## 4. 本地验证（开发用）

```bash
# 在仓库根目录
python3 -m http.server 8000
# 打开 http://localhost:8000/online/

# 用 Node 跑 JS 引擎 + 策略的回归检查（24 个策略向量 + 12 个滑合并向量 + 20 局自对弈）
node online/tools/verify_logic.mjs
```

本次交付时做过的对比（Node 24，对比 Python 的 `GAME/game2048.py` 与
`src/post_decision/serving.py`）：

| 检查项 | 结果 |
| --- | --- |
| 随机棋盘滑合并（afterstate + reward） | 200 / 200 一致 |
| 带 tile id 的 transitions / merges 轨迹 | 80 / 80 一致 |
| 策略决策 vs Python `_greedy_action_from_u`（float32 权重） | 996 / 996 一致 |
| JS 策略自对弈 200 局（不同随机种子） | 胜率 95.5%，均分 52,389，平均 2,458 步 |

（Python 评估的官方数字是 1,000 局胜率 91.3% / 均分 50,696，来自 checkpoint metadata；
随机种子不同，区间波动属正常。）

---

## 5. 浏览器兼容性

需要现代浏览器：ES Modules、`fetch`、Canvas 2D、CSS `backdrop-filter`（不支持时会退化为
半透明背景，不影响功能）。Chrome / Edge / Firefox / Safari 的较新版本均可。
界面保留了原 GAME UI 的深浅色切换、键盘 / 滑动操作、自动对弈、速度滑杆与暂停功能。
