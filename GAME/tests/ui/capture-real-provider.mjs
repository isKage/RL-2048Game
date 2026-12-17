/**
 * Re-capture the model-facing screenshots with the REAL RL provider.
 *
 * Starts `main/play.py` (which injects the unified five-model RL provider with the
 * checkpoints in outputs/checkpoints/{reproduce,deep-rl}/), then captures:
 *   desktop-light.png, desktop-dark.png  (initial board; auto tab shows real models)
 *   auto-mode.png, auto-mode-dark.png    (TD-Afterstate auto-playing a real game)
 *   narrow-auto.png                      (mobile auto panel with real model cards)
 *
 * Preconditions: outputs/checkpoints/reproduce/{q-learning,td-state,td-afterstate}.npz
 * and outputs/checkpoints/deep-rl/{fc_cnn_td_afterstate,fc_cnn_double_dqn}/final.pt
 * (or at least 3 usable models) must exist.  If fewer than 3 models are found
 * the script aborts without overwriting existing screenshots.
 *
 * Usage: node capture-real-provider.mjs   (or: powershell -File GAME/tests/ui/run-e2e.ps1 -Mode real)
 */
import puppeteer from "puppeteer-core";
import fs from "node:fs";
import path from "node:path";
import { ROOT, sleep, startServer, launchBrowser, openPage } from "./harness.mjs";

const FINAL = process.env.SCREENSHOT_DIR || path.join(ROOT, "outputs", "figures", "ui");
fs.mkdirSync(FINAL, { recursive: true });
const browser = await launchBrowser(puppeteer);
let failed = false;

async function withRealServer(seed, run) {
  const srv = await startServer("real", { seed });
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 15000);
    let payload;
    try {
      const response = await fetch(srv.url + "api/models", { signal: ctrl.signal });
      payload = await response.json();
    } finally { clearTimeout(timer); }
    if (!payload || !payload.available || !Array.isArray(payload.models) || payload.models.length < 3) {
      console.log("[real] fewer than 3 RL models available; aborting. /api/models =", JSON.stringify(payload));
      failed = true;
      return;
    }
    console.log("[real] models:", payload.models.map((m) => `${m.id}:${m.name}${m.win_rate != null ? ` (win ${(m.win_rate * 100).toFixed(1)}%)` : ""}`).join(" | "));
    await run(srv, payload);
  } finally {
    await srv.stop();
  }
}

const issues = (page, name) => {
  const bad = page._logs.filter((line) => !line.startsWith("[log]") && !line.startsWith("[info]") && !line.startsWith("[debug]"));
  if (bad.length) { console.log("  !! console issues for", name, JSON.stringify(bad)); failed = true; }
};

/* 1. desktop-light / desktop-dark: initial board, real models visible in auto tab */
for (const [theme, name] of [["light", "desktop-light.png"], ["dark", "desktop-dark.png"]]) {
  await withRealServer(theme === "light" ? 2024 : 7, async (srv) => {
    const page = await openPage(browser, { url: srv.url, theme, best: 2048 });
    await page.waitForFunction(() => window.__game2048.modelsAvailable === true, { timeout: 12000 });
    await sleep(750);
    const info = await page.evaluate(() => ({ models: window.__game2048.models.map((m) => m.id), badge: document.getElementById("auto-badge").textContent, badgeHidden: document.getElementById("auto-badge").hidden, selected: window.__game2048.selectedModelId, theme: document.documentElement.dataset.theme }));
    console.log(`  ${name}:`, JSON.stringify(info));
    if (!(info.models.length >= 3 && !info.badgeHidden && info.badge === String(info.models.length))) { console.log("  !! model badge/state mismatch"); failed = true; }
    await page.screenshot({ path: path.join(FINAL, name) });
    console.log("saved", name);
    issues(page, name);
    await page.close();
  });
}

/* 2. auto-mode: let the real TD-Afterstate model build a board, then capture a settled frame */
const AFTERSTATE_RE = /afterstate/i;
async function captureAuto(theme, name, { width = 1440, height = 900, dpr = 1, touch = false } = {}) {
  await withRealServer(theme === "light" ? 11 : 13, async (srv) => {
    const page = await openPage(browser, { url: srv.url, theme, best: 9216, width, height, dpr, touch });
    await page.click("#tab-auto");
    await page.waitForFunction(() => window.__game2048.modelsAvailable === true && document.querySelectorAll(".model-card").length >= 3, { timeout: 12000 });
    const targetId = await page.evaluate((pattern) => {
      const re = new RegExp(pattern, "i");
      const card = [...document.querySelectorAll(".model-card")].find((c) => re.test(c.dataset.modelId) || re.test(c.textContent));
      return card ? card.dataset.modelId : null;
    }, AFTERSTATE_RE.source);
    if (!targetId) { console.log("  !! no afterstate model card found"); failed = true; return; }
    await page.click(`.model-card[data-model-id="${targetId}"]`);
    await page.waitForFunction((id) => window.__game2048.selectedModelId === id && window.__game2048.autoRunning === true, { timeout: 10000 }, targetId);
    // Play at 8x until the board is interesting (max tile >= 256 or ~280 moves;
    // narrow capture stops earlier to keep the mobile shot snappy).
    const targetTile = width < 500 ? 128 : 256;
    const targetMoves = width < 500 ? 150 : 280;
    await page.evaluate(() => { const s = document.getElementById("speed-slider"); s.value = "100"; s.dispatchEvent(new Event("input", { bubbles: true })); });
    try {
      await page.waitForFunction(({ tile, moves }) => window.__game2048.state && !window.__game2048.state.over && (window.__game2048.state.maxTile >= tile || window.__game2048.state.moves >= moves), { timeout: 60000, polling: 150 }, { tile: targetTile, moves: targetMoves });
    } catch (error) {
      console.log("  (board-build wait timed out; capturing current state)");
    }
    // Slow down to 0.5x and capture a settled frame after the next two moves.
    await page.evaluate(() => { const s = document.getElementById("speed-slider"); s.value = "0"; s.dispatchEvent(new Event("input", { bubbles: true })); });
    const baseMoves = await page.evaluate(() => window.__game2048.state.moves);
    try {
      await page.waitForFunction((base) => window.__game2048.state.moves >= base + 2 || window.__game2048.state.over, { timeout: 12000 }, baseMoves);
    } catch (error) { /* capture anyway */ }
    // Wait for slide (140ms) + merge pop (190ms) to finish; tall mobile screenshots
    // take longer, so start them a little earlier to stay inside the 800ms step.
    await sleep(width < 500 ? 340 : 480);
    const info = await page.evaluate(() => ({ running: window.__game2048.autoRunning, selected: window.__game2048.selectedModelId, modelName: document.querySelector('.model-card[aria-checked="true"] .model-name')?.textContent, status: document.getElementById("auto-status").dataset.state, statusText: document.getElementById("auto-status-text").textContent, readout: document.getElementById("speed-readout").textContent, moves: window.__game2048.state.moves, score: window.__game2048.state.score, maxTile: window.__game2048.state.maxTile, over: window.__game2048.state.over, cards: [...document.querySelectorAll(".model-card")].map((c) => ({ id: c.dataset.modelId, name: c.querySelector(".model-name").textContent, sub: c.querySelector(".model-sub").textContent, win: c.querySelector(".model-win")?.textContent || null, score: c.querySelector(".model-score")?.textContent || null })) }));
    console.log(`  ${name}:`, JSON.stringify(info));
    const size = await page.evaluate(() => ({ w: innerWidth, h: innerHeight, pageH: document.documentElement.scrollHeight }));
    if (width < 500) {
      const tall = Math.max(size.pageH, height);
      await page.setViewport({ width, height: tall, deviceScaleFactor: dpr, isMobile: touch, hasTouch: touch });
      await sleep(500);
    }
    if (!(info.running && info.status === "running" && info.selected === targetId && info.cards.length >= 3)) { console.log("  !! auto state mismatch"); failed = true; }
    await page.screenshot({ path: path.join(FINAL, name) });
    console.log("saved", name);
    issues(page, name);
    await page.close();
  });
}
await captureAuto("light", "auto-mode.png");
await captureAuto("dark", "auto-mode-dark.png");
await captureAuto("light", "narrow-auto.png", { width: 390, height: 1200, dpr: 2, touch: true });

await browser.close();
if (failed) { console.log("\nReal-provider capture finished WITH ERRORS (see above)."); process.exitCode = 1; }
else { console.log("\nReal-provider capture complete."); }
