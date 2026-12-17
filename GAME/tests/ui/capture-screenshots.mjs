/**
 * Curated deliverable screenshots for outputs/figures/ui/ (headless Chrome).
 *
 * Each shot gets a fresh server on an ephemeral port; scenes use preloaded
 * boards (GAME/tests/ui_scene_server.py) so captures are deterministic.
 *
 * Provider policy: when the real checkpoints exist in outputs/checkpoints/{reproduce,deep-rl}/, the
 * model-facing shots (desktop-light/dark, auto-mode, auto-mode-dark, narrow-auto)
 * are OWNED by capture-real-provider.mjs (-Mode real) and are skipped here so
 * this script can never replace real model metadata with MockPolicyProvider data.
 * On a checkout without checkpoints it captures those shots with the mock/demo
 * provider as a fallback so the full screenshot set is always available.
 *
 * Usage (from a temp dir with puppeteer-core installed, scripts copied in):
 *   node capture-screenshots.mjs
 */
import puppeteer from "puppeteer-core";
import fs from "node:fs";
import path from "node:path";
import { ROOT, sleep, startServer, launchBrowser, openPage, fetchState } from "./harness.mjs";

const FINAL = process.env.SCREENSHOT_DIR || path.join(ROOT, "outputs", "figures", "ui");
fs.mkdirSync(FINAL, { recursive: true });
const browser = await launchBrowser(puppeteer);

async function withServer(kind, opts, run) {
  const srv = await startServer(kind, opts);
  try { await run(srv); } finally { await srv.stop(); }
}

async function shot(page, name) {
  const file = path.join(FINAL, name);
  await page.screenshot({ path: file });
  console.log("saved", name);
}

const logIssues = (page, name) => {
  const bad = page._logs.filter((line) => !line.startsWith("[log]") && !line.startsWith("[info]") && !line.startsWith("[debug]"));
  if (bad.length) console.log("  !! console issues for", name, JSON.stringify(bad));
  return bad.length === 0;
};
let allClean = true;

// Real promoted checkpoints take ownership of the model-facing shots: -Mode real
// recaptures desktop-light/dark, auto-mode(+dark) and narrow-auto with real
// metadata; this script must not overwrite them with demo mock data.
const CHECKPOINT_ROOT = path.join(ROOT, "outputs", "checkpoints");
const REAL_CHECKPOINTS = [
  path.join("reproduce", "q-learning.npz"),
  path.join("reproduce", "td-state.npz"),
  path.join("reproduce", "td-afterstate.npz"),
  path.join("deep-rl", "fc_cnn_td_afterstate", "final.pt"),
  path.join("deep-rl", "fc_cnn_double_dqn", "final.pt"),
].every((relative) => fs.existsSync(path.join(CHECKPOINT_ROOT, relative)));
const SKIP_REAL = "promoted RL checkpoints present -> owned by -Mode real (skipped)";

/* 1+2. desktop-light / desktop-dark ---------------------------------------- */
if (REAL_CHECKPOINTS) {
  console.log("skip desktop-light.png, desktop-dark.png:", SKIP_REAL);
} else {
  await withServer("standalone", { seed: 2024 }, async (srv) => {
    const page = await openPage(browser, { url: srv.url, theme: "light", best: 2048 });
    await sleep(700);
    await shot(page, "desktop-light.png");
    allClean = logIssues(page, "desktop-light") && allClean;
    await page.close();
  });
  await withServer("standalone", { seed: 7 }, async (srv) => {
    const page = await openPage(browser, { url: srv.url, theme: "dark", best: 2048 });
    await sleep(700);
    await shot(page, "desktop-dark.png");
    allClean = logIssues(page, "desktop-dark") && allClean;
    await page.close();
  });
}

/* 3. midgame: curated mid-game board, light, manual mode ------------------- */
await withServer("midgame", { seed: 7 }, async (srv) => {
  const page = await openPage(browser, { url: srv.url, theme: "light", best: 9216 });
  await sleep(500);
  await shot(page, "midgame.png");
  allClean = logIssues(page, "midgame") && allClean;
  await page.close();
});

/* 4. auto-mode: real auto loop with TD-Afterstate, slow speed, settled frame  */
async function captureAuto(theme, name) {
  await withServer("midgame", { seed: 7 }, async (srv) => {
    const page = await openPage(browser, { url: srv.url, theme, best: 9216 });
    await page.click("#tab-auto");
    await page.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 3, { timeout: 8000 });
    await page.click('.model-card[data-model-id="td_afterstate"]');
    await page.waitForFunction(() => window.__game2048.selectedModelId === "td_afterstate" && window.__game2048.autoRunning === true, { timeout: 6000 });
    // Slowest speed (0.5x, 800ms/step) so the capture lands on a settled frame.
    await page.evaluate(() => { const slider = document.getElementById("speed-slider"); slider.value = "0"; slider.dispatchEvent(new Event("input", { bubbles: true })); });
    const moves0 = await page.evaluate(() => window.__game2048.state.moves);
    await page.waitForFunction((base) => window.__game2048.state.moves >= base + 2, { timeout: 9000 }, moves0);
    await sleep(480);
    const info = await page.evaluate(() => ({ running: window.__game2048.autoRunning, selected: window.__game2048.selectedModelId, status: document.getElementById("auto-status").dataset.state, statusText: document.getElementById("auto-status-text").textContent, readout: document.getElementById("speed-readout").textContent, moves: window.__game2048.state.moves, score: window.__game2048.state.score, styled: getComputedStyle(document.querySelector(".model-card[aria-checked=\"true\"]")).borderColor }));
    console.log("  auto capture", name, JSON.stringify(info));
    await shot(page, name);
    allClean = logIssues(page, name) && allClean;
    await page.close();
  });
}
if (REAL_CHECKPOINTS) {
  console.log("skip auto-mode.png, auto-mode-dark.png:", SKIP_REAL);
} else {
  await captureAuto("light", "auto-mode.png");
  await captureAuto("dark", "auto-mode-dark.png");
}

/* 5. win: reach 2048 via LEFT merge on a near-win board -------------------- */
await withServer("win", { seed: 11 }, async (srv) => {
  const page = await openPage(browser, { url: srv.url, theme: "light", best: 8192 });
  await page.keyboard.press("ArrowLeft");
  await page.waitForFunction(() => window.__game2048.overlayOpen === "win", { timeout: 6000 });
  await sleep(650);
  await shot(page, "win.png");
  allClean = logIssues(page, "win") && allClean;
  await page.close();
});

/* 6. gameover: terminal board, overlay auto-opens -------------------------- */
await withServer("gameover", { seed: 7 }, async (srv) => {
  const page = await openPage(browser, { url: srv.url, theme: "light", best: 8192 });
  await page.waitForFunction(() => window.__game2048.overlayOpen === "over", { timeout: 8000 });
  await sleep(700);
  await shot(page, "gameover.png");
  allClean = logIssues(page, "gameover") && allClean;
  await page.close();
});

/* 7. narrow: 390px mobile — tall viewport (fixed aurora/canvas covers it fully, no fullPage seams) */
await withServer("midgame", { seed: 7 }, async (srv) => {
  const page = await openPage(browser, { url: srv.url, theme: "light", best: 9216, width: 390, height: 1200, dpr: 2, touch: true });
  await sleep(500);
  await page.screenshot({ path: path.join(FINAL, "narrow.png") });
  console.log("saved narrow.png");
  const dims = await page.evaluate(() => ({ pageH: document.documentElement.scrollHeight, scrollW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth, clientH: document.documentElement.clientHeight }));
  console.log("  narrow dims:", JSON.stringify(dims));
  allClean = logIssues(page, "narrow") && allClean;
  await page.close();
});
if (REAL_CHECKPOINTS) {
  console.log("skip narrow-auto.png:", SKIP_REAL);
} else {
  await withServer("midgame", { seed: 7 }, async (srv) => {
    const page = await openPage(browser, { url: srv.url, theme: "light", best: 9216, width: 390, height: 1200, dpr: 2, touch: true });
    await page.click("#tab-auto");
    await page.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 3, { timeout: 8000 });
    await page.click('.model-card[data-model-id="td_afterstate"]');
    await page.waitForFunction(() => window.__game2048.selectedModelId === "td_afterstate" && window.__game2048.autoRunning === true, { timeout: 6000 });
    await page.evaluate(() => { const slider = document.getElementById("speed-slider"); slider.value = "0"; slider.dispatchEvent(new Event("input", { bubbles: true })); });
    const moves0 = await page.evaluate(() => window.__game2048.state.moves);
    await page.waitForFunction((base) => window.__game2048.state.moves >= base + 1, { timeout: 9000 }, moves0);
    await sleep(420);
    await page.screenshot({ path: path.join(FINAL, "narrow-auto.png") });
    console.log("saved narrow-auto.png");
    const dims = await page.evaluate(() => ({ pageH: document.documentElement.scrollHeight, scrollW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth, clientH: document.documentElement.clientHeight }));
    console.log("  narrow-auto dims:", JSON.stringify(dims));
    allClean = logIssues(page, "narrow-auto") && allClean;
    await page.close();
  });
}

/* 8. reduced-motion: static glass; a LEFT merge snaps without particles ----- */
await withServer("reduced", { seed: 7 }, async (srv) => {
  const page = await openPage(browser, { url: srv.url, theme: "light", best: 6144, reduced: true });
  await page.keyboard.press("ArrowLeft");
  await sleep(400);
  const info = await page.evaluate(() => ({ reduced: window.__game2048.reducedMotion, moves: window.__game2048.state.moves, score: window.__game2048.state.score, max: window.__game2048.state.maxTile, particles: window.__game2048.fx.particles.length, blobAnim: getComputedStyle(document.querySelector(".blob-a")).animationName }));
  console.log("  reduced capture:", JSON.stringify(info));
  await shot(page, "reduced-motion.png");
  allClean = logIssues(page, "reduced-motion") && allClean;
  await page.close();
});

/* 9. low-perf: performance mode on, toast dismissed, static aurora ---------- */
await withServer("midgame", { seed: 7 }, async (srv) => {
  const page = await openPage(browser, { url: srv.url, theme: "light", best: 9216 });
  await page.click("#perf-toggle");
  await sleep(3300);
  const info = await page.evaluate(() => ({ perf: document.documentElement.dataset.perf, pressed: document.getElementById("perf-toggle").getAttribute("aria-pressed"), filter: getComputedStyle(document.getElementById("board-card")).backdropFilter, ambient: getComputedStyle(document.getElementById("ambient-canvas")).display, toastHidden: document.getElementById("toast").hidden }));
  console.log("  low-perf capture:", JSON.stringify(info));
  await shot(page, "low-perf.png");
  allClean = logIssues(page, "low-perf") && allClean;
  await page.close();
});

/* 10. empty-auto: standalone no-models friendly state ----------------------- */
await withServer("standalone", { seed: 2024 }, async (srv) => {
  const page = await openPage(browser, { url: srv.url, theme: "light", best: 0 });
  await page.click("#tab-auto");
  await sleep(750);
  await shot(page, "no-models.png");
  allClean = logIssues(page, "no-models") && allClean;
  await page.close();
});

await browser.close();
console.log(allClean ? "\nAll captures clean (no console errors)." : "\nWARNING: console issues detected.");
if (!allClean) process.exitCode = 1;
