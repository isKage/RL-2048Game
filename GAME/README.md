# GAME — 独立 2048 游戏与 macOS 玻璃拟态 Web UI

> 本目录是**完全独立**的 2048 小游戏：纯 Python 标准库实现游戏核心与 HTTP 服务，
> 前端为原生 HTML/CSS/ES Modules + 轻量 Canvas，**零第三方依赖、零 `src/` 导入**。
> 手动游玩直接运行 `python GAME/run.py`；接入 RL 模型时由 `main/play.py` 通过
> `PolicyProvider` 协议把训练好的 Q-Learning / TD-State / TD-Afterstate 注入即可。

---

## 1. 目录结构

```
GAME/
├── __init__.py            # 仅导出（import 无副作用、不启动服务）；server 符号懒加载
├── game2048.py            # 纯 Python OOP 游戏核心：Action / Board / Game2048 / MoveOutcome / possible_next_states
├── server.py              # 标准库 ThreadingHTTPServer + PolicyProvider 协议 + GameApplication + JSON API
├── run.py                 # 独立入口：python GAME/run.py（仅手动模式）
├── static/                # 前端（无构建步骤）
│   ├── index.html         # 语义化结构 + 内联 SVG 图标 sprite + 首屏主题/性能预解析脚本
│   ├── css/style.css      # 设计 tokens、极光/灯光背景、玻璃卡片、方块与动效、响应式、reduced-motion、性能模式
│   └── js/
│       ├── app.js         # 应用状态机：手动/自动、模型选择、速度、计分滚动、覆盖层、键盘/触摸、主题/性能
│       ├── board-view.js  # 方块 DOM 层与动画编排（滑动/合并/新方块/粒子触发/快速输入快进）
│       ├── ambient.js     # AmbientScene（极光光斑 + 微尘，≤30fps）+ FxLayer（合并粒子，随用随停）
│       └── api.js         # fetch 封装与统一错误模型
└── tests/
    ├── test_game2048.py   # 72 项核心规则单测（含 Java State2048 参考实现的随机对拍）
    ├── test_server.py     # 59 项服务端/Provider/CLI 单测（含真实 HTTP 与子进程）
    ├── mock_provider.py   # 确定性启发式 MockPolicyProvider（仅用于 UI 测试/演示，非 RL 模型）
    ├── ui_scene_server.py # 预置棋盘场景服务（midgame/gameover/win/auto-win/reduced），用于截图与 E2E
    └── ui/                # 无头 Chrome E2E 与截图脚本（见 GAME/tests/ui/README.md）
```

## 2. 快速开始

环境：Python 3.11（`conda activate rl`），无需安装任何第三方包。

```bash
# ① 独立运行（仅手动游玩；自动模式显示友好「未检测到 RL 模型」空状态）
python GAME/run.py                          # 默认 http://127.0.0.1:8000/
python GAME/run.py --port 0 --open-browser  # 随机空闲端口并打开浏览器
python GAME/run.py --port 8765 --seed 42    # 固定种子，整局可复现
python -m GAME.run --port 8765              # 模块方式等价

# ② 用 Mock Provider 预览自动模式（3 个演示启发式策略，非 RL 模型）
python GAME/tests/mock_provider.py --port 8765 --seed 42

# ③ 接入真实 RL 模型（由 RL 侧入口注入 RLModelProvider）
python main/play.py --port 8000 --open-browser
# 或直接使用 GAME 的注入接口（见 §4）
```

浏览器打开终端打印的 URL 即可；`Ctrl+C` 退出。`--seed` 会确定性地生成初始与后续新游戏（`/api/new` 不传 seed 时由主 RNG 派生），便于测试与截图。

## 3. 界面与交互

- **视觉**：低饱和极光渐变 + 缓慢漂移柔光斑（CSS 大光斑 52–76s 周期 + 轻量 Canvas 光斑/微尘 ≤30fps）、毛玻璃棋盘（`backdrop-filter: blur(20px) saturate(180%)`、1px 高光边框、内外阴影、大圆角）、玻璃方块（边缘高光、内阴影、折射高光、随数值递进的低饱和高明度统一色系）、玻璃分数/最佳/步数卡、玻璃控制面板与按钮。
- **深浅色**：默认跟随 `prefers-color-scheme`（首屏内联脚本提前解析，无闪烁），右上角按钮可手动切换并持久化；`prefers-color-scheme` 实时变化时自动跟随（除非用户手动固定）。
- **手动模式**：方向键 / `WASD`、棋盘上鼠标拖动或触摸滑动；非法方向有轻微回弹提示；`R` 重新开始；快速连按会排队（只保留最新一个）且不与服务端失步。
- **自动模式**：随时通过玻璃分段控件切换；自动拉取 `/api/models` 渲染模型卡片（显示名称、算法、训练局数、评估局数、胜率、平均得分；悬停/读屏含完整描述），支持键盘方向键选择；速度滑条 **0.5×–8×**（每步 800ms–50ms），实时显示倍率与毫秒；状态行展示运行/等待继续/结束/错误；切回手动即暂停。
- **计分**：得分滚动（从当前显示值单调滚动到目标值，快节奏自动对弈下也不会回跳）、`+N` 浮动增量、最佳分本地持久化（`localStorage: rl2048.best`）与破纪录光晕、目标 2048 进度条。
- **覆盖层**：达成 2048（`继续游戏` / `新游戏`，继续后不再重复弹出）；游戏结束（`再来一局` / `查看棋盘`，`Esc` 关闭、`R` 重开）；焦点自动落到主按钮并支持 Tab 循环与 Esc。
- **动效**：滑动 140ms（`cubic-bezier`）、合并 190ms 弹性回弹（`0.34,1.56,0.64,1`）、新方块 125ms 淡入缩放；合并触发轻微光晕与 7 颗粒子（2048 合并加强）；仅使用 `transform`/`opacity` 与轻量 Canvas，无重型滤镜堆叠。
- **降级与无障碍**：
  - `prefers-reduced-motion: reduce`：关闭极光流动、背景 Canvas、粒子、滚动数字与所有过渡，保留静态玻璃质感；合并/新方块直接落位；覆盖层即时出现。
  - 性能模式（右上角叶片按钮，`localStorage: rl2048.perf` 持久化；低端设备按 `hardwareConcurrency<=2` 或 `deviceMemory<=2` 自动开启）：关闭 `backdrop-filter`、背景 Canvas、极光动画、粒子与光晕，卡片改为高不透明度玻璃，数字对比度不变。
  - 语义化按钮/`aria-label`、`role="tablist"`/`role="radiogroup"` 键盘漫游、`:focus-visible` 焦点环、`aria-live` 走子播报、画布 `aria-hidden`、对话框 `role="dialog" aria-modal="true"`。
- **响应式**：桌面双栏（棋盘 516px + 控制栏 336px，居中）；≤980px 单栏；390/360/320px 宽度无横向溢出，触摸滑动可用；棋盘单元尺寸随容器实时计算。
- **音效**：按需求为「可选/默认关闭」，当前版本未实现音效（无任何音频资源与自动播放问题）。

## 4. 接入 RL 模型（`PolicyProvider`）

`GAME/server.py` 定义鸭子类型协议（`typing.Protocol` 仅用于类型提示，运行时不强制继承）：

```python
class PolicyProvider(Protocol):
    def list_models(self) -> list[dict]: ...          # 至少含 id；可选 name/algorithm/trained_games/win_rate/mean_score/eval_games/description...
    def select_model(self, model_id: str) -> dict: ... # 选择模型并返回其信息（可返回 None；服务端自行记录 selected）
    def choose_action(self, game: Game2048) -> Action: ...  # 返回合法动作；收到的是 game.copy()（隔离副本）
```

注入方式（`main/play.py` 即采用第一种）：

```python
from GAME.server import run_server, create_app

# 阻塞式启动（main/play.py 使用）：
run_server(provider=my_provider, host="127.0.0.1", port=8000, open_browser=True)
# 签名：run_server(provider=None, host="127.0.0.1", port=8000, open_browser=False, *, seed=None, quiet=False, static_dir=None) -> int

# 可嵌入 / 可测试（绑定但尚未 serve）：
server = create_app(provider=my_provider, static_dir=None, host="127.0.0.1", port=0, seed=None, quiet=False)
# 签名：create_app(provider=None, static_dir=None, host="127.0.0.1", port=8000, *, seed=None, quiet=False) -> GameHTTPServer
port = server.server_address[1]
server.app                      # GameApplication（可直接驱动，便于单测）
server.serve_forever()          # 另一线程调用 server.shutdown() / server.server_close() 停止
```

服务端行为约定：
- 仅调用 `list_models()`、`select_model(model_id)`、`choose_action(game)`；不读取 provider 的其他属性。
- 首次访问 `/api/models` 或 `/api/auto/step` 且尚未选择模型时自动选择第一个模型；若 `select_model` 抛错，`/api/models` 返回 `available:true, selected:null, warning`，自动模式提示选择失败。
- `game.over` 时**不会**调用 `choose_action`，`/api/auto/step` 返回 `409 game_over`；若 provider 仍抛异常，服务端捕获并返回 `500 provider_error`，状态不被破坏。
- `choose_action` 收到 `game.copy()`；即使 provider 修改传入对象也不会污染服务端状态。
- 返回非法但合法枚举方向时，服务端回退到第一个合法动作并在响应中 `fallback:true`；返回 `None`/非法值 → `500 provider_error`。
- `provider=None`：纯手动模式；自动页显示「未检测到 RL 模型」空状态（含接入说明与「重新检测」）。
- 运行时也可 `server.app.set_provider(provider)` / `set_provider(None)` 热插拔。

## 5. 游戏核心 API（`GAME/game2048.py`）

```python
from GAME.game2048 import Action, Board, Game2048, possible_next_states
```

- `Action(IntEnum)`：`UP=0, RIGHT=1, DOWN=2, LEFT=3`，`.label` 为 `"up"|"right"|"down"|"left"`；`action_from_name` / `action_to_name`。
- `Board(grid=None)`：4×4 方块值（`0` 或 ≥2 的 2 的幂；非法值/形状抛 `ValueError`）。
  - `.grid`（4×4 `list[list[int]]`，只读约定）、`.copy()`、`Board.from_exponents(exp)` / `.to_exponents()`、`Board.from_flat(vals)`、`.flatten()`。
  - `.empty_cells() -> [(r,c)]`（行优先）、`.empty_count()`、`.max_tile()`、`.is_terminal()`、`.legal_actions() -> list[Action]`（枚举顺序 UP,RIGHT,DOWN,LEFT，仅合法且唯一）。
  - `.afterstate(action) -> (Board, reward)`：**纯函数**，不修改 `self`；无变化方向返回等值副本与 `reward=0`。
  - `.possible_next_states() -> [(prob, Board)]`（等价于模块函数 `possible_next_states(afterstate)`：每个空格按行优先产生 2（`0.9/e`）与 4（`0.1/e`），共 `2e` 项）。
- `Game2048(seed=None)`：`.board`、`.score`、`.moves`、`.won`（≥2048 后锁存）、`.over`、`.rng`、`.tile_ids`（UI 用稳定方块身份）、`.seed`。
  - `.reset(seed=None)`：`seed=k` 用 `Random(k)` 重新播种并复现同一局；`seed=None` **沿用当前 RNG 流**（重复 reset 不同；已设种子时保持确定性延续）；返回 `self`。
  - `.move(action) -> MoveOutcome`：接受 `Action`/整数/字符串；成功时同步落子、合并、生成随机方块并更新分数/步数/胜负，返回新 `Board`（旧 `Board` 对象不被修改）；非法或无变化方向为 no-op（不消耗 RNG、不计步数、`moved=False`）。
    `MoveOutcome` 字段：`action, moved, reward, score, moves, board, transitions, merges, new_tile, won, won_now, over, max_tile`，`.to_dict()` 可 JSON 序列化。
    `transitions: [{tile_id, value, from:[r,c], to:[r,c], moved, merged, merge_id}]`（移动前每个方块恰好一条）；`merges: [{tile_id, value, row, col, source_ids}]`；`new_tile: {tile_id, value, row, col}`。
  - `.snapshot() -> dict`（`board, tile_ids, score, moves, won, over, max_tile, legal_actions, next_tile_id, seed`）。
  - `.possible_next_states(afterstate)`、`.afterstate(action)`、`.legal_actions()`、`.is_terminal()`、`.empty_cells()`、`.max_tile()`、`.copy()`。
  - `Game2048.from_board(grid, *, score=0, moves=0, won=None, seed=None)`：从任意棋盘构造（测试/演示/恢复）；`over` 由棋盘推导，`won` 默认按是否已有 2048。
- 规则与参考 Java 实现 `2048-master/.../State2048.java` 完全一致：从边缘向内的顺序合并、每步每个方块最多合并一次、奖励=合并所得方块值之和、初始 2 个方块、新方块 90% 为 2 / 10% 为 4 且均匀落入空格、2048 获胜后可继续、无合法移动时结束。单测中以 Java `rotateBoard`/`moveUp` 的逐行移植作为独立参考进行 1600+ 随机对拍。

## 6. HTTP API

所有 API 返回 UTF-8 JSON；错误统一 `{ok:false, error, message, ...}`。静态文件来自 `GAME/static/`（`/` → `index.html`，路径穿越被拒绝）。

| 方法与路径 | 请求 | 响应 / 说明 |
| --- | --- | --- |
| `GET /api/health` | — | `{ok, service, version, provider: bool, game_id, static_ok}` |
| `GET /api/state` | — | 快照（顶层）：`board, tile_ids, score, moves, won, over, max_tile, legal_actions, game_id, seed, ok` |
| `POST /api/new` | `{seed?: int}` | 新游戏快照（`game_id` 递增；无 seed 时按 `--seed` 主 RNG 确定性派生或随机） |
| `POST /api/move` | `{action: "up"\|"right"\|"down"\|"left"}`（亦接受 `0..3`/大写） | 快照顶层字段 + `snapshot` + `outcome` + 便捷别名 `changed, moved, reward, won_now, new_tile, merged, transitions, action`；非法方向为 200 no-op；未知动作 400 `invalid_action` |
| `GET /api/models` | — | `{ok, available, provider, models: [...], selected: id\|null, message?, warning?, error?}` |
| `POST /api/select-model` | `{model: id}`（或 `model_id`） | `{ok, selected, model, models}`；未知 404 `unknown_model`；无 provider 409 `no_provider` |
| `POST /api/auto/step` | 空 body | 移动响应 + `{action, requested_action, fallback, model, model_id, models}`；409 `game_over` / `no_provider` / `no_models`；500 `provider_error` |

其它行为：`HEAD` 支持静态文件与 `/api/health`；`OPTIONS` 返回 204；API 响应 `Cache-Control: no-store`，静态 html/js/css `no-cache`；`X-Content-Type-Options: nosniff`；请求体上限 64KB；未知 `/api/*` 404，方法不符 405；服务端用 `RLock` 串行化游戏状态变更（`ThreadingHTTPServer` 并发读安全）。

## 7. 测试

```bash
# Python 单元测试：131 项（核心 72 + 服务端/Provider/CLI 59）
python -m unittest discover -s GAME/tests -t .

# 浏览器 E2E：72 项检查（无头 Chrome，真实前后端交互）
powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1

# 重新生成 outputs/figures/ui/ 截图（MockProvider 场景 / 真实 RL 模型场景）
powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1 -Mode screenshots
powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1 -Mode real
```

- 核心单测覆盖：`[2,2,4]`、`[2,2,2,2]`、`[4,4,8]`、`[4,2,2,4]`、`[2,2,4,4]` 等刁钻合并、四方向、满盘合并、终止判定、概率模型、RNG 语义、胜利后继续、终局、`MoveOutcome` 全量不变量（随机对局中校验 transitions/merges/tile_ids 与 afterstate 重建一致）、Java 参考实现随机对拍。
- 服务端单测覆盖：静态文件/路径穿越、错误码、种子确定性、`/api/models` 自动选型、越界动作回退、Provider 抛错/非法返回/篡改副本、自动对弈至终局、胜利流程、CLI `--help`/端口占用/跨工作目录启动。
- E2E 覆盖：见 `GAME/tests/ui/README.md`（T1–T9，共 72 项，全部通过，控制台/网络零错误）。

## 8. 截图（`outputs/figures/ui/`）

见 `outputs/figures/ui/README.md`。共 12 张：`desktop-light`、`desktop-dark`、`midgame`、`auto-mode`、`auto-mode-dark`、`win`、`gameover`、`narrow`、`narrow-auto`、`reduced-motion`、`low-perf`、`no-models`。

- 模型相关截图（`desktop-light/dark`、`auto-mode`、`auto-mode-dark`、`narrow-auto`）已用 **真实提升后的检查点**（`outputs/checkpoints/{q-learning,td-state,td-afterstate}.npz`，经 `main/play.py` → `RLModelProvider`）重拍：卡片显示真实 `500k 局 · 评估 1k 局`、胜率与均分（最终提升：Q-Learning run13 51.50% / TD-State run1 96.20% / TD-Afterstate run29 92.40%；5 张模型相关图已于 2026-12-16 00:06 用最终检查点重拍）。TD-State 高于 TD-Afterstate 是本复现的真实结果（终端处理差异，报告中有讨论），UI 不做任何美化或伪造。
- 若最终最佳 run 提升后 metadata 变化，重新执行 `run-e2e.ps1 -Mode real` 即可同步截图；`-Mode screenshots` 仅重拍预置场景（不覆盖模型相关图，除非显式需要 mock 预览）。
- 注意：当前根目录 `.gitignore` 忽略 `outputs/figures/*`，因此截图是工作区交付物；若需纳入 git 由 Lead 调整 `.gitignore`。

## 9. 设计与实现备注 / 已知限制

- **前后端一致性**：前端不做任何 2048 规则计算；每次落子由服务端提交最终状态并返回逐方块 transition，前端据此播放滑动/合并/新方块动画，并在同一帧提交最终 DOM 状态；下一次输入提前到来时直接把未完成动画快进到终态，因此 8× 自动对弈与快速连按都不会错位。
- **自动对弈循环**：由浏览器按滑条间隔驱动 `POST /api/auto/step`；服务端每次只决策一步，便于随时暂停/切换模型/调速。切换模型无需重启循环（服务端下一次 step 使用新模型）；模式切换/新游戏时用 token/epoch 丢弃在途旧响应，避免状态回退。
- **RNG 与确定性**：`--seed` 同时固定初始局与后续新游戏（主 RNG 派生）；`Game2048.reset(seed=None)` 延续当前流；provider 拿到的是克隆 `Game2048`，不会消耗服务端 RNG。
- **本地存储**：`rl2048.best`（最佳分）、`rl2048.theme`（显式主题）、`rl2048.perf`（性能模式）、`rl2048.speed`（速度滑条）；清除站点数据即恢复默认。
- **性能**：背景 Canvas ≤30fps 且 `document.hidden` 时跳过；合并粒子仅在存活期间开 rAF；动画仅 `transform`/`opacity`；无 `filter: blur()` 于大区域（毛玻璃由 `backdrop-filter` 承担，性能模式关闭）；E2E 在 8× 自动对弈期间实测 rAF 平均 >150fps（无头 Chrome，无 long task）。
- **浏览器要求**：现代 Chromium/Safari/Firefox（`backdrop-filter`、CSS 自定义属性、ES Modules、`ResizeObserver`、`Intl.NumberFormat`）；不依赖构建工具或外部字体/网络资源。
- **已知限制**：未实现音效（需求为可选/默认关闭）；棋盘尺寸固定 4×4；单页面单局（本地单人）；自动模式依赖浏览器轮询 `/api/auto/step`（非服务端推送）；`MockPolicyProvider` 的 500k 局/胜率/均分是演示用假数据，真实数值来自 `RLModelProvider`。
- **模型卡片**：显示 `name`（Q-Learning / TD-State / TD-Afterstate）、`trained_games`、`eval_games`、`win_rate`、`mean_score`；有 `algorithm_label`/`algorithm` 且与名称不同时额外显示；悬停/读屏含 provider `description`；多 run 时 provider 自动在名称后附加 `(run xx, N games)`，列表可滚动。

## 10. 故障排查

- `error: cannot listen on 127.0.0.1:PORT`：端口被占用，换 `--port` 或加 `--port 0`。
- 自动页显示「未检测到 RL 模型」：独立运行时属预期；用 `main/play.py` 或 `create_app(provider=...)` 注入；确认 `outputs/checkpoints/*.npz` 存在且 provider 的 `list_models()` 非空。
- 刷新后出现旧状态：游戏状态保存在服务端进程内，重启服务即新局；`/api/new` 可随时重开。
- 页面样式异常（无毛玻璃/无背景）：确认浏览器支持 `backdrop-filter` 且未开启性能模式；`outputs/figures/ui/` 中的截图来自 Chrome 157 无头模式。
