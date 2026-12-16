# GAME UI — headless-Chrome E2E & screenshot harness

This folder contains the browser-level verification for the standalone 2048 UI.
Everything is driven by **real headless Chrome** through `puppeteer-core`; no
`node_modules` is ever installed inside the repository.

## Files

| File | Purpose |
| --- | --- |
| `harness.mjs` | Spawns fresh GAME servers on ephemeral ports (`standalone`, `mock`, `real`, preloaded scenes), opens Chrome pages with emulated color scheme / reduced motion / viewport / touch, snapshots the UI and compares it with `/api/state`. |
| `e2e.mjs` | 72 behavioral checks (T1–T9): manual play, transition/DOM↔server consistency, persistence, themes, no-models state, game over, real auto-play to game over, 2048 win flow, keyboard accessibility, model selector, speed slider, frame pacing, reduced motion, performance mode, narrow viewport + touch swipe. |
| `capture-screenshots.mjs` | Regenerates the curated deliverables in `outputs/figures/ui/` (mock provider for the auto shots + preloaded boards for midgame/gameover/win/reduced). |
| `capture-real-provider.mjs` | Re-captures `desktop-light.png`, `desktop-dark.png`, `auto-mode.png`, `auto-mode-dark.png`, `narrow-auto.png` with the **real** `RLModelProvider` via `main/play.py` (needs checkpoints in `outputs/checkpoints/`). |
| `run-e2e.ps1` | One-command runner: copies `*.mjs` to `%TEMP%\rl2048-ui-harness`, installs `puppeteer-core` there if missing, runs the chosen mode. |

## Prerequisites

- Node.js ≥ 18 (tested with v26) and npm.
- Google Chrome at `C:\Program Files\Google\Chrome\Application\chrome.exe` (override with `CHROME_PATH`).
- Python env `rl` at `D:\ProgramData\miniconda3\envs\rl\python.exe` (override with `GAME_PYTHON`).
- `puppeteer-core` is installed **outside the repo** (the runner handles it in `%TEMP%\rl2048-ui-harness`).

## Run

From the project root (Windows PowerShell 5.1 / PowerShell 7):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1                    # full E2E (72 checks)
powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1 -Mode screenshots  # regenerate outputs/figures/ui/*.png (mock scenes)
powershell -NoProfile -ExecutionPolicy Bypass -File GAME/tests/ui/run-e2e.ps1 -Mode real         # re-capture model-facing shots with real RL checkpoints
```

Manual equivalent (no PowerShell):

```powershell
$work = "$env:TEMP\rl2048-ui-harness"; New-Item -ItemType Directory -Force $work | Out-Null
Copy-Item GAME/tests/ui/*.mjs $work -Force; Set-Location $work
npm init -y; npm install puppeteer-core@24 --no-audit --no-fund
$env:GAME_ROOT = (Resolve-Path "D:\code\deepseek-harness-projects\RL-2048Game").Path
node e2e.mjs                 # or: node capture-screenshots.mjs
```

Environment overrides: `GAME_ROOT`, `GAME_PYTHON`, `CHROME_PATH`, `OUT_DIR`
(E2E preview screenshots; defaults to `%TEMP%\rl2048-ui-e2e\e2e`),
`SCREENSHOT_DIR` (deliverable directory; defaults to `outputs/figures/ui`).

## What E2E covers (72 checks, 0 console/page/network errors expected)

- **T1 standalone**: initial state, arrows + WASD, DOM↔server tile/score/best/moves parity, illegal-move nudge, rapid key queue, mouse swipe, new-game button, `R` shortcut, best-score & theme persistence across reload, no-models auto tab, a11y semantics (named buttons, `aria-hidden` canvases, dialog/application roles, live region), no horizontal overflow.
- **T2 game-over scene**: auto-open overlay, record best, focus management, `查看棋盘` dismiss, keyboard re-open, `Escape` dismiss, `再来一局` restart.
- **T3 real auto-play to game over** (`MockPolicyProvider`, 8×): loop runs, reaches terminal state, overlay + status + mode chip update, loop stops, board matches server, `再来一局` resets and auto-resumes.
- **T4 win flow in auto mode**: reaches 2048, win overlay opens, loop pauses in `waiting`, `继续游戏` resumes without re-triggering the overlay.
- **T5 midgame + keyboard controls**: preloaded board, tablist roving focus/arrows, model cards with name/algorithm/trained_games/win_rate/mean_score, speed slider endpoints (0.5×/800ms ↔ 8.0×/50ms + `aria-valuetext`), model radiogroup arrow navigation, rAF frame pacing during 8× auto (headless sample: >150 fps, 0 long tasks), pause/resume on mode switch.
- **T6 reduced motion**: aurora/canvas/grain/particles/transitions disabled, win flow instant, no animation residue.
- **T7 prefers-color-scheme**: initial dark, live light↔dark changes, explicit toggle override persisted.
- **T8 performance mode**: blur/canvas/aurora animation disabled, opaque glass + readable digits, toast, persistence across reload, full restoration on toggle off.
- **T9 narrow (390px) + touch**: no horizontal overflow, touch swipe moves board, auto panel fits.

## Screenshot deliverables (`outputs/figures/ui/`)

| File | Content | Provider |
| --- | --- | --- |
| `desktop-light.png` / `desktop-dark.png` | Initial board, light/dark, 1440×900 | standalone first, then overwritten by `-Mode real` (auto badge `3`) |
| `midgame.png` | Preloaded mid-game board, 1440×900 | preloaded scene (`ui_scene_server.py`) + demo provider |
| `auto-mode.png` / `auto-mode-dark.png` | Auto mode: TD-Afterstate selected, 0.5×/800 ms, real auto-play, 1440×900 | `MockPolicyProvider` first pass, then overwritten by `-Mode real` (`RLModelProvider`) |
| `win.png` | 2048 reached, win overlay with `继续游戏` | preloaded near-win scene |
| `gameover.png` | Terminal board + game-over overlay | preloaded terminal scene |
| `narrow.png` / `narrow-auto.png` | 390×1200 @2x mobile, manual + auto | preloaded midgame scene; `narrow-auto` overwritten by `-Mode real` |
| `reduced-motion.png` | Static glass, instant merge, no particles | reduced scene + `prefers-reduced-motion: reduce` |
| `low-perf.png` | Performance mode on (no blur/canvas/aurora animation) | preloaded scene |
| `no-models.png` | Standalone auto tab with friendly "no RL models" state | standalone (no provider) |

## Notes

- The UI exposes `window.__game2048` (the `Game2048App` instance) for debugging and tests only; game rules are never implemented client-side.
- `MockPolicyProvider` metadata (`500k` games, win rates, mean scores) is illustrative demo data for the UI; real values come from `RLModelProvider` when `main/play.py` is used.
- The harness itself is deterministic where possible: servers are seeded, scenes preloaded, and localStorage is seeded once per tab so reload-persistence tests observe app-saved values.
