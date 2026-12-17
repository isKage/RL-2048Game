// Shared headless-Chrome helpers for the GAME UI E2E / screenshot suite.
// Spawns a fresh server process per scenario on an ephemeral port and cleans it up.
//
// Server kinds:
//   "standalone"  -> GAME/run.py (manual only, no provider)
//   "mock"        -> GAME/tests/mock_provider.py (deterministic demo heuristics)
//   "real"        -> main/play.py (unified provider with checkpoints in outputs/checkpoints/{reproduce,deep-rl}/)
//   anything else -> GAME/tests/ui_scene_server.py --scene <kind> (preloaded boards)
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

// Resolve the repository root: works when run from GAME/tests/ui/ directly and
// when the scripts are copied into a temp dir (pass GAME_ROOT explicitly).
const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
export const ROOT = process.env.GAME_ROOT || path.resolve(SCRIPT_DIR, "../../..");
export const PYTHON = process.env.GAME_PYTHON || "D:/ProgramData/miniconda3/envs/rl/python.exe";
export const CHROME = process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe";
// Preview screenshots from the E2E run land in the OS temp dir (not in the repo).
export const OUT_DIR = process.env.OUT_DIR || path.join(os.tmpdir(), "rl2048-ui-e2e");

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export async function startServer(kind, { seed = 7 } = {}) {
  let args;
  if (kind === "standalone") args = ["GAME/run.py", "--port", "0", "--seed", String(seed), "--quiet"];
  else if (kind === "mock") args = ["GAME/tests/mock_provider.py", "--port", "0", "--seed", String(seed), "--quiet"];
  else if (kind === "real") {
    args = ["main/play.py", "--port", "0", "--seed", String(seed), "--quiet"];
    if (process.env.GAME_CHECKPOINT_DIR) args.push("--checkpoint-dir", process.env.GAME_CHECKPOINT_DIR);
  }
  else args = ["GAME/tests/ui_scene_server.py", "--scene", kind, "--port", "0", "--seed", String(seed)];
  const child = spawn(PYTHON, args, { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] });
  let stderr = "";
  child.stderr.on("data", (chunk) => { stderr += chunk.toString(); });
  const url = await new Promise((resolve, reject) => {
    let buffer = "";
    const timer = setTimeout(() => reject(new Error(`server ${kind} did not start: ${stderr}`)), 25000);
    child.stdout.on("data", (chunk) => {
      buffer += chunk.toString();
      const match = buffer.match(/http:\/\/127\.0\.0\.1:\d+\//);
      if (match) { clearTimeout(timer); resolve(match[0]); }
    });
    child.once("exit", (code) => { clearTimeout(timer); reject(new Error(`server ${kind} exited (${code}): ${stderr}`)); });
  });
  return {
    url,
    child,
    stop: async () => {
      try { child.kill(); } catch (error) { /* ignore */ }
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 1500);
        child.once("exit", () => { clearTimeout(timer); resolve(); });
      });
    },
  };
}

export async function launchBrowser(puppeteer) {
  return puppeteer.launch({
    executablePath: CHROME,
    headless: true,
    args: ["--no-sandbox", "--force-color-profile=srgb", "--hide-scrollbars"],
  });
}

export async function openPage(browser, {
  url,
  width = 1440,
  height = 900,
  dpr = 1,
  theme = "light",
  reduced = false,
  best = null,
  clearStorage = true,
  touch = false,
  extraInit = null,
}) {
  const page = await browser.newPage();
  const logs = [];
  page.on("console", (message) => logs.push(`[${message.type()}] ${message.text()}`));
  page.on("pageerror", (error) => logs.push(`[pageerror] ${error.message}`));
  page.on("requestfailed", (request) => logs.push(`[requestfailed] ${request.url()} ${request.failure()?.errorText}`));
  await page.setViewport({ width, height, deviceScaleFactor: dpr, isMobile: touch, hasTouch: touch });
  await page.emulateMediaFeatures([
    { name: "prefers-color-scheme", value: theme },
    { name: "prefers-reduced-motion", value: reduced ? "reduce" : "no-preference" },
  ]);
  await page.evaluateOnNewDocument(({ clear, bestValue, extra }) => {
    try {
      // Only seed once per tab: sessionStorage survives reloads, so persistence
      // checks (best score, theme, perf mode) observe what the app actually saved.
      if (sessionStorage.getItem("__e2e_booted") !== "1") {
        if (clear) localStorage.clear();
        if (bestValue !== null && bestValue !== undefined) localStorage.setItem("rl2048.best", String(bestValue));
        if (extra) { for (const [key, value] of Object.entries(extra)) localStorage.setItem(key, String(value)); }
        sessionStorage.setItem("__e2e_booted", "1");
      }
    } catch (error) { /* ignore */ }
  }, { clear: clearStorage, bestValue: best, extra: extraInit });
  await page.goto(url, { waitUntil: "networkidle0", timeout: 30000 });
  await page.waitForFunction(() => window.__game2048 && window.__game2048.state && window.__game2048.modelsLoaded !== undefined, { timeout: 15000 });
  await sleep(950);
  page._logs = logs;
  return page;
}

export async function fetchState(page) {
  return page.evaluate(async () => {
    const response = await fetch("/api/state", { cache: "no-store" });
    return response.json();
  });
}

export async function uiSnapshot(page) {
  return page.evaluate(() => {
    const app = window.__game2048;
    const s = app.state;
    return {
      state: { moves: s.moves, score: s.score, maxTile: s.maxTile, over: s.over, won: s.won, gameId: s.gameId, board: s.board, tileIds: s.tileIds },
      tiles: [...document.querySelectorAll(".tile")].map((el) => ({
        id: Number(el.dataset.id),
        value: Number(el.querySelector(".tile-value").textContent),
        row: Number(el.style.getPropertyValue("--row")),
        col: Number(el.style.getPropertyValue("--col")),
      })),
      scoreText: document.getElementById("score-value").textContent,
      bestText: document.getElementById("best-value").textContent,
      movesText: document.getElementById("moves-value").textContent,
      maxText: document.getElementById("max-tile-value").textContent,
      goal: document.getElementById("goal-fill").style.getPropertyValue("--goal"),
      mode: app.mode,
      autoRunning: app.autoRunning,
      autoPaused: app.autoPaused,
      autoLoopActive: app.autoLoopActive,
      autoPauseHidden: document.getElementById("auto-pause-btn").hidden,
      autoPauseText: document.getElementById("auto-pause-label").textContent,
      overlayOpen: app.overlayOpen,
      overlayHidden: document.getElementById("overlay").hidden,
      overlayKind: document.getElementById("overlay").dataset.kind,
      overlayTitle: document.getElementById("overlay-title").textContent,
      autoStatus: document.getElementById("auto-status").dataset.state,
      autoStatusText: document.getElementById("auto-status-text").textContent,
      selectedModel: app.selectedModelId,
      modelsAvailable: app.modelsAvailable,
      bestStored: localStorage.getItem("rl2048.best"),
      theme: document.documentElement.dataset.theme,
      perf: document.documentElement.dataset.perf,
    };
  });
}

/** Compare DOM tile layer + score/best/moves against the authoritative server state. */
export function assertUiMatchesState(ui, server, { best = null } = {}) {
  const problems = [];
  if (ui.state.moves !== server.moves) problems.push(`moves ui=${ui.state.moves} server=${server.moves}`);
  if (ui.state.score !== server.score) problems.push(`score ui=${ui.state.score} server=${server.score}`);
  if (ui.state.over !== server.over) problems.push(`over ui=${ui.state.over} server=${server.over}`);
  if (ui.state.won !== server.won) problems.push(`won ui=${ui.state.won} server=${server.won}`);
  const expectedTiles = [];
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      if (server.board[r][c]) expectedTiles.push({ id: server.tile_ids[r][c], value: server.board[r][c], row: r, col: c });
    }
  }
  const sortTiles = (list) => [...list].sort((a, b) => a.id - b.id);
  const domTiles = sortTiles(ui.tiles);
  const srvTiles = sortTiles(expectedTiles);
  if (JSON.stringify(domTiles) !== JSON.stringify(srvTiles)) problems.push(`tiles dom=${JSON.stringify(domTiles)} server=${JSON.stringify(srvTiles)}`);
  const expectedBest = best === null ? Math.max(server.score, Number(ui.bestStored ? ui.bestStored.replace(/,/g, "") : 0)) : best;
  if (ui.bestText.replace(/,/g, "") !== String(expectedBest)) problems.push(`best ui=${ui.bestText} expected=${expectedBest}`);
  return problems;
}
