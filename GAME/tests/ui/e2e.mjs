/**
 * Comprehensive headless-Chrome E2E for the GAME 2048 UI.
 *
 * Spawns fresh servers on ephemeral ports per scenario, drives the real UI with
 * keyboard / mouse / touch, compares the DOM tile layer against the authoritative
 * server state, and asserts console/network cleanliness.  Screenshots land in
 * OUT_DIR/e2e/ (previews; the curated deliverables are captured separately).
 */
import puppeteer from "puppeteer-core";
import fs from "node:fs";
import path from "node:path";
import {
  OUT_DIR, sleep, startServer, launchBrowser, openPage, fetchState, uiSnapshot, assertUiMatchesState,
} from "./harness.mjs";

const OUT = path.join(OUT_DIR, "e2e");
fs.mkdirSync(OUT, { recursive: true });

const results = [];
function check(name, condition, detail = null) {
  const ok = Boolean(condition);
  results.push({ name, ok });
  if (ok) console.log(`PASS  ${name}`);
  else console.log(`FAIL  ${name}  ::  ${typeof detail === "string" ? detail : JSON.stringify(detail)}`);
}
function section(title) { console.log(`\n=== ${title} ===`); }
const logNoise = (page) => page._logs.filter((line) => !line.startsWith("[log]") && !line.startsWith("[info]") && !line.startsWith("[debug]"));
const noLogs = (page, label) => { const bad = logNoise(page); check(`${label}: no console/page/network errors`, bad.length === 0, bad); };

/* Shared helpers for the grouped-selector / availability / pause suites (T10-T13). */
async function installAutoStepSpy(page) {
  await page.evaluate(() => {
    const app = window.__game2048;
    if (window.__autoStepSpy) return;
    window.__autoStepCalls = 0;
    window.__autoStepTimes = [];
    window.__autoStepBase = app.api.autoStep.bind(app.api);
    window.__autoStepSpy = (...args) => {
      window.__autoStepCalls += 1;
      window.__autoStepTimes.push(performance.now());
      return window.__autoStepBase(...args);
    };
    app.api.autoStep = window.__autoStepSpy;
  });
}

async function pauseSnapshot(page) {
  return page.evaluate(() => {
    const app = window.__game2048;
    const s = app.state;
    return {
      gameId: s.gameId,
      moves: s.moves,
      score: s.score,
      maxTile: s.maxTile,
      board: JSON.stringify(s.board),
      tileIds: JSON.stringify(s.tileIds),
      selected: app.selectedModelId,
      scoreText: document.getElementById("score-value").textContent,
      movesText: document.getElementById("moves-value").textContent,
    };
  });
}

const browser = await launchBrowser(puppeteer);
const servers = [];
async function server(kind, opts) { const s = await startServer(kind, opts); servers.push(s); return s; }

/* ====================================================================== */
/* T1: standalone manual play, keyboard, swipe, persistence, empty auto    */
/* ====================================================================== */
section("T1 standalone manual play, keyboard/swipe, persistence, no-models state, a11y");
{
  const srv = await server("standalone", { seed: 2024 });
  const page = await openPage(browser, { url: srv.url, best: 0 });
  let ui = await uiSnapshot(page);
  let st = await fetchState(page);
  check("T1 initial: 2 tiles, score 0, moves 0, UI matches server", ui.tiles.length === 2 && ui.state.moves === 0 && ui.state.score === 0 && assertUiMatchesState(ui, st, { best: 0 }).length === 0, assertUiMatchesState(ui, st, { best: 0 }));
  check("T1 no provider: models unavailable, no model cards rendered", ui.modelsAvailable === false && (await page.$(".model-card")) === null);
  for (const key of ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown", "w", "a", "s", "d"]) { await page.keyboard.press(key); await sleep(280); }
  await sleep(250);
  ui = await uiSnapshot(page); st = await fetchState(page);
  check("T1 keyboard arrows+WASD advanced the game", ui.state.moves > 0 && ui.state.moves === st.moves, { moves: ui.state.moves, serverMoves: st.moves });
  const mismatch = assertUiMatchesState(ui, st);
  check("T1 after 8 key presses: DOM tiles/score/best/moves exactly match server", mismatch.length === 0, mismatch);
  const bestAfterKeys = Number(ui.bestStored);
  check("T1 best score persisted to localStorage & shown", bestAfterKeys === ui.state.score && Number(ui.bestText.replace(/,/g, "")) === bestAfterKeys, { bestAfterKeys, score: ui.state.score, bestText: ui.bestText });
  const illegal = ["up", "right", "down", "left"].find((action) => !st.legal_actions.includes(action));
  if (illegal) {
    const before = await uiSnapshot(page);
    const keys = { up: "ArrowUp", right: "ArrowRight", down: "ArrowDown", left: "ArrowLeft" };
    await page.keyboard.press(keys[illegal]);
    await sleep(60);
    const nudging = await page.evaluate((direction) => document.getElementById("playfield").classList.contains(`is-nudge-${direction}`), illegal);
    await sleep(340);
    const after = await uiSnapshot(page);
    check(`T1 illegal move (${illegal}) nudges board and changes nothing`, nudging && after.state.moves === before.state.moves && JSON.stringify(after.tiles) === JSON.stringify(before.tiles), { nudging });
  } else {
    check("T1 illegal move test (all directions legal in this state; skipped)", true);
  }
  // Rapid input is queued and never desynchronises the board.
  await page.keyboard.press("ArrowLeft"); await sleep(18);
  await page.keyboard.press("ArrowUp"); await sleep(18);
  await page.keyboard.press("ArrowRight");
  await sleep(950);
  ui = await uiSnapshot(page); st = await fetchState(page);
  const rapidMismatch = assertUiMatchesState(ui, st);
  check("T1 rapid queued key presses stay consistent with server", rapidMismatch.length === 0, rapidMismatch);
  // Mouse swipe.
  st = await fetchState(page);
  const swipeAction = st.legal_actions[0];
  const movesBeforeSwipe = st.moves;
  const rect = await page.evaluate(() => { const r = document.getElementById("playfield").getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });
  const cx = rect.x + rect.w / 2; const cy = rect.y + rect.h / 2; const dist = Math.min(rect.w, rect.h) * 0.28;
  const vector = { up: [0, -dist], right: [dist, 0], down: [0, dist], left: [-dist, 0] }[swipeAction];
  await page.mouse.move(cx, cy); await page.mouse.down(); await page.mouse.move(cx + vector[0], cy + vector[1], { steps: 8 }); await page.mouse.up();
  await sleep(550);
  ui = await uiSnapshot(page); st = await fetchState(page);
  check(`T1 mouse swipe (${swipeAction}) performs one move & syncs`, st.moves === movesBeforeSwipe + 1 && assertUiMatchesState(ui, st).length === 0, { before: movesBeforeSwipe, after: st.moves, uiMoves: ui.state.moves });
  // New game button.
  const beforeNew = ui.state;
  const bestBeforeNew = Number(ui.bestStored);
  await page.click("#new-game-btn"); await sleep(850);
  ui = await uiSnapshot(page); st = await fetchState(page);
  check("T1 new-game button starts fresh game (gameId+1, 2 tiles, score 0)", ui.state.gameId === beforeNew.gameId + 1 && ui.state.moves === 0 && ui.state.score === 0 && ui.tiles.length === 2 && ui.overlayHidden === true, { before: beforeNew.gameId, after: ui.state.gameId, tiles: ui.tiles.length });
  check("T1 best score retained across new game", Number(ui.bestStored) === bestBeforeNew && Number(ui.bestText.replace(/,/g, "")) === bestBeforeNew, { bestBeforeNew, bestText: ui.bestText });
  // R shortcut.
  const gid = ui.state.gameId;
  await page.keyboard.press("r"); await sleep(850);
  ui = await uiSnapshot(page);
  check("T1 R key starts a new game", ui.state.gameId === gid + 1 && ui.state.moves === 0 && ui.tiles.length === 2, { gid, newGid: ui.state.gameId });
  // Reload persistence.
  await page.reload({ waitUntil: "networkidle0" }); await sleep(1000);
  ui = await uiSnapshot(page);
  check("T1 best score persists across reload", Number(ui.bestText.replace(/,/g, "")) === bestBeforeNew && Number(ui.bestStored) === bestBeforeNew, { bestText: ui.bestText, bestStored: ui.bestStored });
  check("T1 reload restores fresh server state & hides overlay", ui.tiles.length === 2 && ui.state.moves === 0 && ui.overlayHidden === true);
  // Theme toggle + persistence.
  check("T1 starts light from prefers-color-scheme", ui.theme === "light");
  await page.click("#theme-toggle"); await sleep(400);
  ui = await uiSnapshot(page);
  const storedTheme = await page.evaluate(() => localStorage.getItem("rl2048.theme"));
  const themeLabel = await page.evaluate(() => document.getElementById("theme-toggle").getAttribute("aria-label"));
  check("T1 theme toggle -> dark, persisted, aria-label updated", ui.theme === "dark" && storedTheme === "dark" && themeLabel === "切换到浅色模式", { theme: ui.theme, storedTheme, themeLabel });
  await page.reload({ waitUntil: "networkidle0" }); await sleep(900);
  check("T1 explicit dark theme beats system light after reload", (await uiSnapshot(page)).theme === "dark");
  await page.click("#theme-toggle"); await sleep(400);
  check("T1 theme toggle back -> light", (await uiSnapshot(page)).theme === "light");
  // No-models auto tab.
  await page.click("#tab-auto"); await sleep(700);
  const empty = await page.evaluate(() => ({ title: document.querySelector(".model-empty-title")?.textContent, text: document.querySelector(".model-empty-text")?.textContent, controlsHidden: document.getElementById("auto-controls").hidden, badgeHidden: document.getElementById("auto-badge").hidden, running: window.__game2048.autoRunning, mode: window.__game2048.mode, box: Boolean(document.querySelector(".model-empty")), retry: Boolean(document.querySelector(".model-empty-retry")) }));
  check("T1 auto tab without provider shows friendly empty state & hides auto controls", empty.box && empty.retry && empty.title === "未检测到 RL 模型" && empty.text.includes("PolicyProvider") && empty.controlsHidden === true && empty.badgeHidden === true && empty.running === false && empty.mode === "auto", empty);
  await page.click("#tab-manual"); await sleep(500);
  await page.focus("#playfield");
  const manualState = await fetchState(page);
  const manualAction = manualState.legal_actions[0];
  const manualKey = { up: "ArrowUp", right: "ArrowRight", down: "ArrowDown", left: "ArrowLeft" }[manualAction];
  const movesBeforeManual = manualState.moves;
  await page.keyboard.press(manualKey); await sleep(600);
  const manualAfter = await uiSnapshot(page);
  check("T1 manual play still works on a legal direction after visiting empty auto tab", manualAfter.mode === "manual" && manualAfter.state.moves === movesBeforeManual + 1, { action: manualAction, movesBeforeManual, movesAfterManual: manualAfter.state.moves, mode: manualAfter.mode });
  // Accessibility semantics.
  const a11y = await page.evaluate(() => {
    const buttons = [...document.querySelectorAll("button")];
    const unnamed = buttons.filter((b) => !(b.textContent || "").trim() && !b.getAttribute("aria-label")).map((b) => b.id || b.className);
    return {
      unnamed,
      canvasesHidden: [...document.querySelectorAll("canvas")].every((c) => c.getAttribute("aria-hidden") === "true"),
      playfieldRole: document.getElementById("playfield").getAttribute("role"),
      playfieldTab: document.getElementById("playfield").getAttribute("tabindex"),
      overlayRole: document.getElementById("overlay").getAttribute("role"),
      overlayModal: document.getElementById("overlay").getAttribute("aria-modal"),
      liveRole: document.getElementById("live-region").getAttribute("role"),
      lang: document.documentElement.lang,
      title: document.title,
      noOverflow: document.documentElement.scrollWidth <= document.documentElement.clientWidth,
    };
  });
  check("T1 a11y semantics: named buttons, aria-hidden canvases, dialog/application roles, zh-CN, no overflow", a11y.unnamed.length === 0 && a11y.canvasesHidden && a11y.playfieldRole === "application" && a11y.playfieldTab === "0" && a11y.overlayRole === "dialog" && a11y.overlayModal === "true" && a11y.liveRole === "status" && a11y.lang === "zh-CN" && a11y.noOverflow, a11y);
  await sleep(150);
  const live = await page.evaluate(() => document.getElementById("live-region").textContent);
  check("T1 screen-reader live region announces the last move", typeof live === "string" && live.length > 0, live);
  noLogs(page, "T1");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T2: game-over scene overlay + dismiss + restart                         */
/* ====================================================================== */
section("T2 game-over overlay: content, focus, dismiss, restart");
{
  const srv = await server("gameover", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, best: 8192 });
  await page.waitForFunction(() => window.__game2048.overlayOpen === "over", { timeout: 8000 });
  await sleep(700);
  const ui = await uiSnapshot(page);
  const detail = await page.evaluate(() => ({ desc: document.getElementById("overlay-desc").textContent, eyebrow: document.getElementById("overlay-eyebrow").textContent, primary: document.getElementById("overlay-primary").textContent, secondary: document.getElementById("overlay-secondary").textContent, active: document.activeElement?.id, tiles: document.querySelectorAll(".tile").length, goalComplete: document.getElementById("goal-strip").classList.contains("is-complete"), score: document.getElementById("score-value").textContent, best: document.getElementById("best-value").textContent, kind: document.getElementById("overlay").dataset.kind }));
  check("T2 game-over overlay auto-opens for terminal state", ui.overlayOpen === "over" && ui.overlayHidden === false && ui.overlayTitle === "游戏结束" && ui.state.over === true, { overlayOpen: ui.overlayOpen, hidden: ui.overlayHidden });
  check("T2 game-over content, focus on primary, record best, 16 tiles (max 512 => goal not complete)", detail.eyebrow === "GAME OVER" && detail.desc.includes("11,860") && detail.desc.includes("512") && detail.primary === "再来一局" && detail.secondary === "查看棋盘" && detail.active === "overlay-primary" && detail.tiles === 16 && detail.score === "11,860" && detail.best === "11,860" && detail.goalComplete === false, detail);
  await page.screenshot({ path: path.join(OUT, "t2-gameover.png") });
  await page.click("#overlay-secondary"); await sleep(550);
  check("T2 查看棋盘 dismisses overlay and focuses playfield", (await uiSnapshot(page)).overlayHidden === true && (await page.evaluate(() => document.activeElement?.id)) === "playfield");
  await page.keyboard.press("ArrowLeft"); await sleep(550);
  check("T2 arrow key on finished game re-opens game-over overlay", (await uiSnapshot(page)).overlayOpen === "over");
  await page.keyboard.press("Escape"); await sleep(550);
  check("T2 Escape dismisses game-over overlay", (await uiSnapshot(page)).overlayHidden === true && (await page.evaluate(() => window.__game2048.overlayOpen)) === null);
  await page.keyboard.press("ArrowLeft"); await sleep(550);
  const gidBefore = (await uiSnapshot(page)).state.gameId;
  await page.click("#overlay-primary"); await sleep(1000);
  const after = await uiSnapshot(page);
  check("T2 再来一局 starts a fresh game", after.overlayHidden === true && after.state.over === false && after.state.moves === 0 && after.tiles.length === 2 && after.state.gameId === gidBefore + 1, { gidBefore, gidAfter: after.state.gameId, over: after.state.over, tiles: after.tiles.length });
  check("T2 new game keeps the record best score", Number(after.bestStored) === 11860 && Number(after.bestText.replace(/,/g, "")) === 11860, { bestStored: after.bestStored, bestText: after.bestText });
  noLogs(page, "T2");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T3: real auto play to game over, auto loop stops, restart resumes       */
/* ====================================================================== */
section("T3 real auto play to game over (fresh mock provider, 8x speed)");
{
  const srv = await server("mock", { seed: 9001 });
  const page = await openPage(browser, { url: srv.url, best: 0 });
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 3, { timeout: 8000 });
  await page.evaluate(() => { const slider = document.getElementById("speed-slider"); slider.value = "100"; slider.dispatchEvent(new Event("input", { bubbles: true })); });
  await page.waitForFunction(() => window.__game2048.autoRunning === true, { timeout: 6000 });
  const started = await page.evaluate(() => ({ running: window.__game2048.autoRunning, mode: window.__game2048.mode, status: document.getElementById("auto-status").dataset.state, readout: document.getElementById("speed-readout").textContent }));
  check("T3 auto mode starts running at 8.0x with Q-Learning", started.running && started.mode === "auto" && started.status === "running" && started.readout.includes("8.0×"), started);
  await page.waitForFunction(() => window.__game2048.state && window.__game2048.state.over === true, { timeout: 70000, polling: 120 });
  await page.waitForFunction(() => window.__game2048.overlayOpen === "over", { timeout: 6000 });
  await sleep(700);
  const ui = await uiSnapshot(page);
  const detail = await page.evaluate(() => ({ chip: document.getElementById("mode-chip-text").textContent, status: document.getElementById("auto-status").dataset.state, statusText: document.getElementById("auto-status-text").textContent, autoRunning: window.__game2048.autoRunning, primary: document.getElementById("overlay-primary").textContent, title: document.getElementById("overlay-title").textContent, moves: window.__game2048.state.moves, score: window.__game2048.state.score }));
  check("T3 auto play reaches game over: overlay + status + chip, loop stopped", ui.overlayOpen === "over" && ui.overlayHidden === false && ui.overlayTitle === "游戏结束" && detail.status === "over" && detail.autoRunning === false && detail.chip.includes("已结束") && detail.primary === "再来一局" && detail.moves > 20, detail);
  const pauseAtOver = await page.evaluate(() => ({ autoPaused: window.__game2048.autoPaused, loop: window.__game2048.autoLoopActive, hidden: document.getElementById("auto-pause-btn").hidden }));
  check("T3 game over clears pause state & hides the Pause control", pauseAtOver.autoPaused === false && pauseAtOver.loop === 0 && pauseAtOver.hidden === true, pauseAtOver);
  const st = await fetchState(page);
  check("T3 game-over DOM board/score matches server", assertUiMatchesState(ui, st).length === 0, assertUiMatchesState(ui, st));
  const movesAtOver = ui.state.moves;
  await sleep(800);
  check("T3 auto loop stays stopped after game over", (await uiSnapshot(page)).state.moves === movesAtOver);
  await page.screenshot({ path: path.join(OUT, "t3-auto-gameover.png") });
  await page.click("#overlay-primary");
  await page.waitForFunction(() => window.__game2048.state && window.__game2048.state.gameId === 2 && window.__game2048.state.moves >= 2, { timeout: 15000 });
  await sleep(500);
  const after = await uiSnapshot(page);
  check("T3 再来一局 in auto mode resets, hides overlay and resumes auto play", after.overlayHidden === true && after.autoRunning === true && after.state.gameId === 2 && after.state.moves >= 2 && after.state.over === false, { gameId: after.state.gameId, moves: after.state.moves, autoRunning: after.autoRunning });
  check("T3 再来一局 after game over restores a visible Pause control (not stuck paused)", after.autoPaused === false && after.autoLoopActive === 1 && after.autoPauseHidden === false && after.autoPauseText === "暂停", { autoPaused: after.autoPaused, loop: after.autoLoopActive, hidden: after.autoPauseHidden, text: after.autoPauseText });
  noLogs(page, "T3");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T4: win at 2048 in auto mode -> paused -> continue resumes              */
/* ====================================================================== */
section("T4 auto play reaches 2048: win overlay, pause, continue resumes");
{
  const srv = await server("auto-win", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, best: 8192 });
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.overlayOpen === "win", { timeout: 12000 });
  await sleep(700);
  const ui = await uiSnapshot(page);
  const detail = await page.evaluate(() => ({ primary: document.getElementById("overlay-primary").textContent, secondary: document.getElementById("overlay-secondary").textContent, desc: document.getElementById("overlay-desc").textContent, eyebrow: document.getElementById("overlay-eyebrow").textContent, chip: document.getElementById("mode-chip-text").textContent, goalComplete: document.getElementById("goal-strip").classList.contains("is-complete"), active: document.activeElement?.id, status: document.getElementById("auto-status").dataset.state, statusText: document.getElementById("auto-status-text").textContent }));
  check("T4 auto play reaches 2048: win overlay opens, loop pauses in waiting state", ui.overlayOpen === "win" && ui.overlayTitle === "达成 2048" && ui.state.won === true && ui.state.maxTile === 2048 && ui.autoRunning === false && detail.status === "waiting" && detail.statusText.includes("已达成 2048"), { autoStatus: detail.status, autoStatusText: detail.statusText, autoRunning: ui.autoRunning });
  check("T4 win overlay content + focus + goal complete", detail.eyebrow === "GOAL REACHED" && detail.primary === "继续游戏" && detail.secondary === "新游戏" && detail.desc.includes("22,048") && detail.desc.includes("继续挑战 4096") && detail.goalComplete && detail.active === "overlay-primary" && detail.chip.includes("待继续"), detail);
  const winPause = await page.evaluate(() => ({ autoPaused: window.__game2048.autoPaused, hidden: document.getElementById("auto-pause-btn").hidden, loop: window.__game2048.autoLoopActive }));
  check("T4 win overlay clears pause state & hides the Pause control", winPause.autoPaused === false && winPause.hidden === true && winPause.loop === 0, winPause);
  const movesAtWin = ui.state.moves;
  await sleep(800);
  check("T4 auto loop stays paused while win overlay is open", (await uiSnapshot(page)).state.moves === movesAtWin);
  await page.screenshot({ path: path.join(OUT, "t4-auto-win.png") });
  // Slow the auto loop so we can observe a single post-win move and pause cleanly.
  await page.evaluate(() => { const slider = document.getElementById("speed-slider"); slider.value = "0"; slider.dispatchEvent(new Event("input", { bubbles: true })); });
  await page.click("#overlay-primary");
  await page.waitForFunction((prevMoves) => window.__game2048.autoRunning === true && window.__game2048.overlayOpen === null && window.__game2048.state.moves > prevMoves, { timeout: 8000 }, movesAtWin);
  await sleep(300);
  const after = await uiSnapshot(page);
  check("T4 继续游戏 closes win overlay and resumes auto play", after.overlayHidden === true && after.autoRunning === true && after.autoStatus === "running" && after.state.moves > movesAtWin && after.state.won === true, { movesAtWin, movesAfter: after.state.moves, autoRunning: after.autoRunning, status: after.autoStatus });
  check("T4 继续游戏 restores the Pause control for the resumed loop", after.autoPaused === false && after.autoPauseHidden === false && after.autoPauseText === "暂停" && after.autoLoopActive === 1, { autoPaused: after.autoPaused, hidden: after.autoPauseHidden, text: after.autoPauseText, loop: after.autoLoopActive });
  // Pause immediately so the demo policy cannot fill the board; the win overlay must not come back.
  await page.click("#tab-manual");
  await sleep(900);
  check("T4 win overlay never re-triggers after continuing", (await uiSnapshot(page)).overlayHidden === true && (await page.evaluate(() => window.__game2048.overlayOpen)) === null && (await uiSnapshot(page)).state.won === true);
  const manualPause = await page.evaluate(() => ({ autoPaused: window.__game2048.autoPaused, hidden: document.getElementById("auto-pause-btn").hidden, panelHidden: document.getElementById("panel-auto").hidden }));
  check("T4 switching to manual hides the Pause control and clears paused state", manualPause.autoPaused === false && manualPause.hidden === true && manualPause.panelHidden === true, manualPause);
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.autoRunning === true, { timeout: 6000 });
  check("T4 switching back to auto after a won game continues playing without another win overlay", await page.evaluate(() => window.__game2048.overlayOpen === null && window.__game2048.autoRunning === true));
  check("T4 switching back to auto after a won game shows the Pause control again", await page.evaluate(() => { const app = window.__game2048; return app.autoPaused === false && app.autoLoopActive === 1 && document.getElementById("auto-pause-btn").hidden === false && document.getElementById("auto-pause-label").textContent === "暂停"; }));
  noLogs(page, "T4");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T5: midgame scene, keyboard tabs/models/slider, 8x performance          */
/* ====================================================================== */
section("T5 midgame scene, keyboard controls (tabs/models/slider), 8x performance");
{
  const srv = await server("midgame", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, best: 9216 });
  const ui0 = await uiSnapshot(page);
  const initial = await page.evaluate(() => ({ tiles: document.querySelectorAll(".tile").length, tier256: document.querySelector('.tile[data-tier="256"]') !== null, badge: document.getElementById("auto-badge").textContent, badgeHidden: document.getElementById("auto-badge").hidden, cards: document.querySelectorAll(".model-card").length, tipsVisible: getComputedStyle(document.querySelector(".tips-panel")).display !== "none", goalComplete: document.getElementById("goal-strip").classList.contains("is-complete") }));
  check("T5 midgame preloaded board rendered (15 tiles, tier/len attrs, goal 70%, 3 models)", ui0.tiles.length === 15 && initial.tiles === 15 && initial.tier256 && ui0.scoreText === "6,480" && ui0.bestText === "9,216" && ui0.movesText === "214" && ui0.goal === "70.0%" && initial.badge === "3" && !initial.badgeHidden && initial.cards === 3 && initial.tipsVisible && !initial.goalComplete, { ...initial, score: ui0.scoreText, best: ui0.bestText, moves: ui0.movesText, goal: ui0.goal });
  await page.screenshot({ path: path.join(OUT, "t5-midgame.png") });
  // Keyboard tablist switch.
  await page.focus("#tab-manual");
  await page.keyboard.press("ArrowRight"); await sleep(850);
  let ui = await uiSnapshot(page);
  const tabState = await page.evaluate(() => ({ active: document.activeElement?.id, manualSelected: document.getElementById("tab-manual").getAttribute("aria-selected"), autoSelected: document.getElementById("tab-auto").getAttribute("aria-selected"), manualHidden: document.getElementById("panel-manual").hidden, autoHidden: document.getElementById("panel-auto").hidden, tips: getComputedStyle(document.querySelector(".tips-panel")).display, status: document.getElementById("auto-status").dataset.state, statusText: document.getElementById("auto-status-text").textContent }));
  check("T5 tablist ArrowRight -> auto mode, roving focus, panels & tips toggled", ui.mode === "auto" && tabState.active === "tab-auto" && tabState.manualSelected === "false" && tabState.autoSelected === "true" && tabState.manualHidden === true && tabState.autoHidden === false && tabState.tips === "none" && ui.autoRunning === true && tabState.status === "running", tabState);
  const cardsInfo = await page.evaluate(() => [...document.querySelectorAll(".model-card")].map((card) => ({ id: card.dataset.modelId, checked: card.getAttribute("aria-checked"), name: card.querySelector(".model-name").textContent, sub: card.querySelector(".model-sub").textContent, win: card.querySelector(".model-win")?.textContent, score: card.querySelector(".model-score")?.textContent, glyph: card.querySelector(".model-glyph").textContent, kind: card.querySelector(".model-glyph").dataset.kind, label: card.getAttribute("aria-label") })));
  check("T5 model cards show name, algorithm, trained_games, win_rate, mean_score", cardsInfo.length === 3 && cardsInfo[0].name === "Q-Learning" && cardsInfo[1].name === "TD-State" && cardsInfo[2].name === "TD-Afterstate" && cardsInfo[2].sub.includes("TD(0) afterstate") && cardsInfo[2].sub.includes("500k 局") && cardsInfo[2].win === "胜率 93.80%" && cardsInfo[2].score === "均分 18.4k" && cardsInfo[0].glyph === "Q" && cardsInfo[1].glyph === "S" && cardsInfo[2].glyph === "A" && cardsInfo[0].label.includes("训练 500,000 局") && cardsInfo[0].label.includes("胜率 74.20%"), cardsInfo);
  // Slider keyboard.
  await page.focus("#speed-slider");
  await page.keyboard.press("Home"); await sleep(260);
  const slow = await page.evaluate(() => ({ readout: document.getElementById("speed-readout").textContent, value: document.getElementById("speed-slider").value, valuetext: document.getElementById("speed-slider").getAttribute("aria-valuetext"), interval: window.__game2048._intervalMs(), fill: document.getElementById("speed-slider").style.getPropertyValue("--fill") }));
  await page.keyboard.press("End"); await sleep(260);
  const fast = await page.evaluate(() => ({ readout: document.getElementById("speed-readout").textContent, value: document.getElementById("speed-slider").value, valuetext: document.getElementById("speed-slider").getAttribute("aria-valuetext"), interval: window.__game2048._intervalMs(), fill: document.getElementById("speed-slider").style.getPropertyValue("--fill") }));
  check("T5 speed slider endpoints: 0.5x/800ms and 8.0x/50ms with aria-valuetext", slow.interval === 800 && slow.readout.includes("0.5×") && slow.readout.includes("800 ms") && slow.valuetext.includes("0.5 倍速") && fast.interval === 50 && fast.readout.includes("8.0×") && fast.readout.includes("50 ms") && fast.valuetext.includes("8.0 倍速") && fast.fill === "100%", { slow, fast });
  // Model radiogroup keyboard navigation.
  await page.focus('.model-card[data-model-id="q_learning"]');
  await page.keyboard.press("ArrowDown"); await sleep(700);
  let sel = await page.evaluate(() => ({ selected: window.__game2048.selectedModelId, active: document.activeElement?.dataset?.modelId, checked: document.querySelector('.model-card[aria-checked="true"]')?.dataset.modelId, status: document.getElementById("auto-status-text").textContent, running: window.__game2048.autoRunning }));
  check("T5 model radiogroup: ArrowDown selects TD-State, focus follows, auto keeps running", sel.selected === "td_state" && sel.checked === "td_state" && sel.active === "td_state" && sel.status.includes("TD-State") && sel.running === true, sel);
  await page.keyboard.press("ArrowDown"); await sleep(750);
  sel = await page.evaluate(() => ({ selected: window.__game2048.selectedModelId, active: document.activeElement?.dataset?.modelId, checked: document.querySelector('.model-card[aria-checked="true"]')?.dataset.modelId, status: document.getElementById("auto-status-text").textContent, count: document.getElementById("auto-step-count").textContent, running: window.__game2048.autoRunning }));
  check("T5 ArrowDown again selects TD-Afterstate; status & count update", sel.selected === "td_afterstate" && sel.checked === "td_afterstate" && sel.active === "td_afterstate" && sel.status.includes("TD-Afterstate") && /步/.test(sel.count) && sel.running === true, sel);
  // Frame pacing during 8x auto play.
  const perf = await page.evaluate(() => new Promise((resolve) => {
    const deltas = []; let last = performance.now(); let longTasks = 0;
    try { new PerformanceObserver((list) => { longTasks += list.getEntries().length; }).observe({ entryTypes: ["longtask"] }); } catch (error) { /* unsupported */ }
    const start = performance.now();
    function tick(now) {
      deltas.push(now - last); last = now;
      if (now - start < 2600) { requestAnimationFrame(tick); return; }
      deltas.shift();
      const sorted = [...deltas].sort((a, b) => a - b);
      const avg = deltas.reduce((a, b) => a + b, 0) / deltas.length;
      resolve({ frames: deltas.length, fps: +(1000 / avg).toFixed(1), p95: +sorted[Math.floor(sorted.length * 0.95)].toFixed(1), max: +sorted[sorted.length - 1].toFixed(1), longTasks, moves: window.__game2048.state.moves });
    }
    requestAnimationFrame(tick);
  }));
  console.log("  T5 frame sample during 8x auto:", JSON.stringify(perf));
  check("T5 rAF frame pacing during 8x auto play (avg >= 45fps, long tasks <= 3)", perf.fps >= 45 && perf.longTasks <= 3, perf);
  // Tablist ArrowLeft back to manual pauses the loop.
  await page.focus("#tab-auto");
  await page.keyboard.press("ArrowLeft"); await sleep(650);
  ui = await uiSnapshot(page);
  const pausedAt = ui.state.moves;
  await sleep(750);
  const paused = await uiSnapshot(page);
  check("T5 tablist ArrowLeft -> manual, auto paused & loop stopped, focus on tab-manual", ui.mode === "manual" && ui.autoRunning === false && paused.state.moves === pausedAt && (await page.evaluate(() => document.activeElement?.id)) === "tab-manual", { mode: ui.mode, autoRunning: ui.autoRunning, pausedAt, after: paused.state.moves });
  // Manual move after pausing keeps working.
  await page.keyboard.press("ArrowLeft"); await sleep(500);
  const afterManual = await uiSnapshot(page);
  check("T5 manual play resumes cleanly after switching back from auto", afterManual.state.moves >= pausedAt, { pausedAt, after: afterManual.state.moves });
  noLogs(page, "T5");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T6: reduced motion win flow                                             */
/* ====================================================================== */
section("T6 reduced-motion: static glass, instant transitions, win still clear");
{
  const srv = await server("win", { seed: 11 });
  const page = await openPage(browser, { url: srv.url, best: 8192, reduced: true });
  const css = await page.evaluate(() => ({ reduced: window.__game2048.reducedMotion, blobAnim: getComputedStyle(document.querySelector(".blob-a")).animationName, ambient: getComputedStyle(document.getElementById("ambient-canvas")).display, grain: getComputedStyle(document.querySelector(".grain")).display, fx: getComputedStyle(document.getElementById("fx-canvas")).display, tileTransition: getComputedStyle(document.querySelector(".tile")).transitionDuration, overlayTransition: getComputedStyle(document.getElementById("overlay")).transitionDuration }));
  check("T6 reduced-motion CSS disables aurora flow, canvas, grain, particles & transitions", css.reduced === true && css.blobAnim === "none" && css.ambient === "none" && css.grain === "none" && css.fx === "none" && css.tileTransition === "0s" && css.overlayTransition === "0s", css);
  await page.keyboard.press("ArrowLeft");
  await page.waitForFunction(() => window.__game2048.overlayOpen === "win", { timeout: 2500 });
  await sleep(240);
  const detail = await page.evaluate(() => ({ title: document.getElementById("overlay-title").textContent, kind: document.getElementById("overlay").dataset.kind, open: document.getElementById("overlay").classList.contains("is-open"), hidden: document.getElementById("overlay").hidden, particles: window.__game2048.fx.particles.length, tiles: [...document.querySelectorAll(".tile")].map((t) => ({ v: t.querySelector(".tile-value").textContent, cls: t.className })), moves: window.__game2048.state.moves, score: document.getElementById("score-value").textContent, max: document.getElementById("max-tile-value").textContent, goalComplete: document.getElementById("goal-strip").classList.contains("is-complete"), active: document.activeElement?.id }));
  check("T6 reduced-motion win: overlay visible, no particles/classes, board & goal synced", detail.kind === "win" && detail.open && !detail.hidden && detail.title === "达成 2048" && detail.particles === 0 && detail.tiles.every((t) => t.cls === "tile") && detail.tiles.some((t) => t.v === "2048") && detail.moves === 413 && detail.score === "22,048" && detail.max === "2,048" && detail.goalComplete && detail.active === "overlay-primary", detail);
  await page.screenshot({ path: path.join(OUT, "t6-reduced-win.png") });
  await page.click("#overlay-primary"); await sleep(320);
  await page.keyboard.press("ArrowRight"); await sleep(380);
  const after = await page.evaluate(() => ({ open: window.__game2048.overlayOpen, hidden: document.getElementById("overlay").hidden, moves: window.__game2048.state.moves, particles: window.__game2048.fx.particles.length, tiles: [...document.querySelectorAll(".tile")].map((t) => ({ v: t.querySelector(".tile-value").textContent, row: Number(t.style.getPropertyValue("--row")), col: Number(t.style.getPropertyValue("--col")), cls: t.className })) }));
  const st = await fetchState(page);
  const expectedTiles = []; for (let r = 0; r < 4; r += 1) for (let c = 0; c < 4; c += 1) if (st.board[r][c]) expectedTiles.push({ v: String(st.board[r][c]), row: r, col: c });
  const domTiles = after.tiles.map((t) => ({ v: t.v, row: t.row, col: t.col })).sort((a, b) => a.row - b.row || a.col - b.col);
  expectedTiles.sort((a, b) => a.row - b.row || a.col - b.col);
  check("T6 reduced-motion continue + move: instant sync, no animation residue/particles", after.open === null && after.hidden === true && after.moves > 413 && after.particles === 0 && after.tiles.every((t) => t.cls === "tile") && JSON.stringify(domTiles) === JSON.stringify(expectedTiles), { moves: after.moves, dom: domTiles.length, expected: expectedTiles.length });
  noLogs(page, "T6");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T7: prefers-color-scheme live changes + explicit override               */
/* ====================================================================== */
section("T7 prefers-color-scheme emulation + theme override");
{
  const srv = await server("standalone", { seed: 5 });
  const page = await openPage(browser, { url: srv.url, theme: "dark", best: 0 });
  check("T7 starts dark when prefers-color-scheme=dark and no stored pref", (await uiSnapshot(page)).theme === "dark");
  await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: "light" }]); await sleep(450);
  check("T7 system scheme change dark -> light updates live", (await uiSnapshot(page)).theme === "light");
  await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: "dark" }]); await sleep(450);
  check("T7 system scheme change light -> dark updates live", (await uiSnapshot(page)).theme === "dark");
  await page.screenshot({ path: path.join(OUT, "t7-system-dark.png") });
  await page.click("#theme-toggle"); await sleep(400);
  const explicit = await page.evaluate(() => ({ theme: document.documentElement.dataset.theme, stored: localStorage.getItem("rl2048.theme") }));
  check("T7 explicit toggle to light persists preference", explicit.theme === "light" && explicit.stored === "light", explicit);
  await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: "dark" }]); await sleep(450);
  check("T7 explicit light preference wins over system dark", (await uiSnapshot(page)).theme === "light");
  noLogs(page, "T7");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T8: performance mode toggle, persistence, restoration                   */
/* ====================================================================== */
section("T8 performance mode: toggle, persistence, restoration");
{
  const srv = await server("midgame", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, best: 9216 });
  await page.click("#perf-toggle"); await sleep(500);
  const on = await page.evaluate(() => ({ perf: document.documentElement.dataset.perf, pressed: document.getElementById("perf-toggle").getAttribute("aria-pressed"), stored: localStorage.getItem("rl2048.perf"), boardFilter: getComputedStyle(document.getElementById("board-card")).backdropFilter, panelFilter: getComputedStyle(document.querySelector(".control-panel")).backdropFilter, ambient: getComputedStyle(document.getElementById("ambient-canvas")).display, fx: getComputedStyle(document.getElementById("fx-canvas")).display, grain: getComputedStyle(document.querySelector(".grain")).display, blobAnim: getComputedStyle(document.querySelector(".blob-a")).animationName, cardBg: getComputedStyle(document.getElementById("board-card")).backgroundColor, tileFont: parseFloat(getComputedStyle(document.querySelector('.tile[data-tier="256"] .tile-value')).fontSize), tileColor: getComputedStyle(document.querySelector('.tile[data-tier="256"] .tile-value')).color, toast: document.getElementById("toast").textContent }));
  check("T8 performance mode kills blur/canvas/aurora animation, keeps opaque glass + readable digits", on.perf === "true" && on.pressed === "true" && on.stored === "1" && on.boardFilter === "none" && on.panelFilter === "none" && on.ambient === "none" && on.fx === "none" && on.grain === "none" && on.blobAnim === "none" && on.tileFont > 20 && on.tileColor === "rgb(255, 255, 255)" && on.toast.includes("性能模式已开启"), on);
  await sleep(2900);
  check("T8 performance-mode toast auto-dismisses", (await page.evaluate(() => document.getElementById("toast").hidden)) === true);
  await page.screenshot({ path: path.join(OUT, "t8-low-perf.png") });
  await page.reload({ waitUntil: "networkidle0" }); await sleep(950);
  const persisted = await page.evaluate(() => ({ perf: document.documentElement.dataset.perf, pressed: document.getElementById("perf-toggle").getAttribute("aria-pressed"), ambient: getComputedStyle(document.getElementById("ambient-canvas")).display, filter: getComputedStyle(document.getElementById("board-card")).backdropFilter }));
  check("T8 performance mode persists across reload", persisted.perf === "true" && persisted.pressed === "true" && persisted.ambient === "none" && persisted.filter === "none", persisted);
  await page.click("#perf-toggle"); await sleep(600);
  const off = await page.evaluate(() => ({ perf: document.documentElement.dataset.perf, pressed: document.getElementById("perf-toggle").getAttribute("aria-pressed"), stored: localStorage.getItem("rl2048.perf"), filter: getComputedStyle(document.getElementById("board-card")).backdropFilter, ambient: getComputedStyle(document.getElementById("ambient-canvas")).display }));
  check("T8 turning performance mode off restores blur + ambient canvas", off.perf === "false" && off.pressed === "false" && off.stored === "0" && off.filter.includes("blur(20px)") && off.ambient === "block", off);
  noLogs(page, "T8");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* T9: narrow viewport + touch swipe + narrow auto panel                   */
/* ====================================================================== */
section("T9 narrow viewport (390px) + touch swipe + narrow auto panel");
{
  const srv = await server("midgame", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, width: 390, height: 844, dpr: 2, touch: true, best: 9216 });
  const m = await page.evaluate(() => ({ scrollW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth, boardW: Math.round(document.getElementById("board-card").getBoundingClientRect().width), tiles: document.querySelectorAll(".tile").length, cellFont: parseFloat(getComputedStyle(document.querySelector('.tile[data-tier="256"] .tile-value')).fontSize), overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth }));
  check("T9 narrow 390px: no horizontal overflow, board fits, 15 tiles readable", !m.overflow && m.scrollW === m.clientW && m.boardW <= 390 && m.tiles === 15 && m.cellFont >= 24, m);
  // Touch swipe.
  const legal = (await fetchState(page)).legal_actions[0];
  const beforeMoves = (await fetchState(page)).moves;
  const rect = await page.evaluate(() => { const r = document.getElementById("playfield").getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });
  const sx = rect.x + rect.w / 2; const sy = rect.y + rect.h / 2;
  const dx = legal === "right" ? 70 : legal === "left" ? -70 : 0;
  const dy = legal === "down" ? 70 : legal === "up" ? -70 : 0;
  await page.touchscreen.touchStart(sx, sy);
  await page.touchscreen.touchMove(sx + dx * 0.5, sy + dy * 0.5);
  await page.touchscreen.touchMove(sx + dx, sy + dy);
  await page.touchscreen.touchEnd();
  await sleep(650);
  const afterSwipe = await uiSnapshot(page); const st = await fetchState(page);
  check(`T9 touch swipe (${legal}) moves board once and UI stays synced`, st.moves === beforeMoves + 1 && afterSwipe.state.moves === st.moves && assertUiMatchesState(afterSwipe, st).length === 0, { beforeMoves, serverMoves: st.moves, uiMoves: afterSwipe.state.moves });
  await page.click("#tab-auto"); await sleep(900);
  const m2 = await page.evaluate(() => ({ scrollW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth, cards: document.querySelectorAll(".model-card").length, cardW: Math.round(document.querySelector(".model-card").getBoundingClientRect().width), controlsHidden: document.getElementById("auto-controls").hidden, speedVisible: document.getElementById("speed-slider").getBoundingClientRect().width > 100 }));
  check("T9 narrow auto panel: 3 model cards + speed slider fit without overflow", m2.cards === 3 && m2.cardW <= 360 && m2.controlsHidden === false && m2.speedVisible && m2.scrollW === m2.clientW, m2);
  await page.screenshot({ path: path.join(OUT, "t9-narrow-auto.png"), fullPage: true });
  noLogs(page, "T9");
  await page.close(); await srv.stop();
}

/* ===================================================================== */
/* T10 grouped selector                                                   */
/* ===================================================================== */
section("T10 grouped five-model selector: Reproduce (2014) / Deep RL");
{
  const srv = await server("grouped", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, best: 0 });
  await page.evaluate(() => { const s = document.getElementById("speed-slider"); s.value = "0"; s.dispatchEvent(new Event("input", { bubbles: true })); });
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 5, { timeout: 8000 });
  await sleep(200);
  const info = await page.evaluate(() => {
    const groups = [...document.querySelectorAll("#model-area .model-group")].map((g) => ({
      title: g.querySelector(".model-group-title")?.textContent ?? null,
      role: g.getAttribute("role"),
      labelledby: g.getAttribute("aria-labelledby"),
      labelledText: g.getAttribute("aria-labelledby") ? document.getElementById(g.getAttribute("aria-labelledby"))?.textContent : null,
      ids: [...g.querySelectorAll(".model-card")].map((c) => c.dataset.modelId),
      names: [...g.querySelectorAll(".model-name")].map((n) => n.textContent),
    }));
    const cards = [...document.querySelectorAll("#model-area .model-card")].map((c) => ({
      id: c.dataset.modelId,
      name: c.querySelector(".model-name").textContent,
      checked: c.getAttribute("aria-checked"),
      role: c.getAttribute("role"),
      group: c.closest(".model-group")?.dataset.group ?? null,
      label: c.getAttribute("aria-label"),
      tab: c.getAttribute("tabindex"),
    }));
    const radios = [...document.querySelectorAll('#model-area [role="radio"]')];
    const radiogroups = [...document.querySelectorAll('#model-area [role="radiogroup"]')];
    return {
      groups, cards, radioCount: radios.length, radiogroupCount: radiogroups.length,
      radiogroupCards: radiogroups[0] ? radiogroups[0].querySelectorAll(".model-card").length : 0,
      radiosInRadiogroup: radiogroups[0] ? radiogroups[0].querySelectorAll('[role="radio"]').length : 0,
      selected: window.__game2048.selectedModelId,
      checkedCount: cards.filter((c) => c.checked === "true").length,
      tabStops: cards.filter((c) => c.tab === "0").map((c) => c.id),
      modelCount: window.__game2048.models.length,
    };
  });
  const expectedGroups = ["Reproduce (2014)", "Deep RL"];
  check("T10 two group titles in group_order, aria-labelled group roles, 3 + 2 cards",
    JSON.stringify(info.groups.map((g) => g.title)) === JSON.stringify(expectedGroups)
    && info.groups.every((g) => g.role === "group" && g.title === g.labelledText && g.labelledby)
    && JSON.stringify(info.groups[0].ids) === JSON.stringify(["q-learning", "td-state", "td-afterstate"])
    && JSON.stringify(info.groups[1].ids) === JSON.stringify(["fc_cnn_td_afterstate", "fc_cnn_double_dqn"]),
    info.groups);
  check("T10 five radio cards in one radiogroup (role=radio, one checked, one tab stop)",
    info.modelCount === 5 && info.cards.length === 5 && info.cards.every((c) => c.role === "radio")
    && info.radioCount === 5 && info.radiogroupCount === 1 && info.radiogroupCards === 5 && info.radiosInRadiogroup === 5
    && info.checkedCount === 1 && info.tabStops.length === 1
    && info.cards.find((c) => c.checked === "true")?.id === "fc_cnn_td_afterstate"
    && info.selected === "fc_cnn_td_afterstate",
    { ...info, cards: undefined });
  const tdCards = info.cards.filter((c) => c.name.includes("TD-Afterstate"));
  check("T10 the two TD-afterstate methods sit in different groups with distinct display names",
    tdCards.length === 2
    && new Set(tdCards.map((c) => c.group)).size === 2
    && tdCards.some((c) => c.group === "Reproduce (2014)" && c.name === "TD-Afterstate")
    && tdCards.some((c) => c.group === "Deep RL" && c.name === "FC-CNN+TD-Afterstate")
    && tdCards.every((c) => c.label.includes(c.group) && c.label.includes(c.name)),
    tdCards);
  check("T10 grouped cards carry their group in the accessible name (group + display name)",
    info.cards.every((c) => c.label.startsWith(c.group + "，") && c.label.includes(c.name)),
    info.cards.map((c) => c.label));

  await page.focus('.model-card[data-model-id="q-learning"]');
  const visited = [];
  for (const expected of ["td-state", "td-afterstate", "fc_cnn_td_afterstate", "fc_cnn_double_dqn", "q-learning"]) {
    await page.keyboard.press("ArrowDown");
    await page.waitForFunction((id) => window.__game2048.selectedModelId === id, { timeout: 3000 }, expected);
    visited.push(await page.evaluate(() => document.activeElement?.dataset?.modelId));
  }
  check("T10 ArrowDown navigates all five grouped cards in order (with wrap-around) and selects each",
    JSON.stringify(visited) === JSON.stringify(["td-state", "td-afterstate", "fc_cnn_td_afterstate", "fc_cnn_double_dqn", "q-learning"])
      && (await page.evaluate(() => document.querySelector('.model-card[aria-checked="true"]')?.dataset.modelId)) === "q-learning",
    visited);
  noLogs(page, "T10 grouped");
  await page.close(); await srv.stop();

  const srvNo = await server("grouped-noorder", { seed: 7 });
  const pageNo = await openPage(browser, { url: srvNo.url, best: 0 });
  await pageNo.evaluate(() => { const s = document.getElementById("speed-slider"); s.value = "0"; s.dispatchEvent(new Event("input", { bubbles: true })); });
  await pageNo.click("#tab-auto");
  await pageNo.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 5, { timeout: 8000 });
  const noOrder = await pageNo.evaluate(() => [...document.querySelectorAll(".model-group-title")].map((x) => x.textContent));
  check("T10 missing group_order falls back to first-appearance group order (Deep RL before Reproduce (2014))",
    JSON.stringify(noOrder) === JSON.stringify(["Deep RL", "Reproduce (2014)"]), noOrder);
  noLogs(pageNo, "T10 noorder");
  await pageNo.close(); await srvNo.stop();

  const srvFlat = await server("mock", { seed: 7 });
  const pageFlat = await openPage(browser, { url: srvFlat.url, best: 0 });
  await pageFlat.evaluate(() => { const s = document.getElementById("speed-slider"); s.value = "0"; s.dispatchEvent(new Event("input", { bubbles: true })); });
  await pageFlat.click("#tab-auto");
  await pageFlat.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 3, { timeout: 8000 });
  const flat = await pageFlat.evaluate(() => ({
    groups: document.querySelectorAll(".model-group").length,
    groupTitles: document.querySelectorAll(".model-group-title").length,
    directCards: document.querySelectorAll(".model-list > .model-card").length,
    cards: document.querySelectorAll(".model-card").length,
    radiogroups: document.querySelectorAll('#model-area [role="radiogroup"]').length,
    radios: document.querySelectorAll('#model-area [role="radio"]').length,
    labels: [...document.querySelectorAll(".model-card")].map((c) => c.getAttribute("aria-label")),
  }));
  check("T10 flat fallback: providers without group keep the legacy flat radiogroup (no headings)",
    flat.groups === 0 && flat.groupTitles === 0 && flat.directCards === 3 && flat.cards === 3 && flat.radiogroups === 1 && flat.radios === 3
      && !flat.labels.some((l) => l.startsWith("Reproduce")),
    flat);
  noLogs(pageFlat, "T10 flat");
  await pageFlat.close(); await srvFlat.stop();
}

/* ===================================================================== */
/* T11 availability                                                      */
/* ===================================================================== */
section("T11 unavailable model cards: disabled, reason shown, auto-selection skips");
{
  const srv = await server("grouped-unavailable", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, best: 0 });
  await page.evaluate(() => {
    const app = window.__game2048;
    window.__selectCalls = 0;
    const original = app.api.selectModel.bind(app.api);
    app.api.selectModel = (...args) => { window.__selectCalls += 1; return original(...args); };
    const s = document.getElementById("speed-slider"); s.value = "0"; s.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 5, { timeout: 8000 });
  await page.waitForFunction(() => window.__game2048.autoRunning === true, { timeout: 5000 });
  await sleep(300);
  const info = await page.evaluate(() => {
    const cards = [...document.querySelectorAll(".model-card")].map((c) => ({
      id: c.dataset.modelId,
      disabled: c.disabled,
      ariaDisabled: c.getAttribute("aria-disabled"),
      dataUnavailable: c.dataset.unavailable || null,
      tab: c.getAttribute("tabindex"),
      checked: c.getAttribute("aria-checked"),
      sub: c.querySelector(".model-sub").textContent,
      tag: c.querySelector(".model-unavailable-tag")?.textContent ?? null,
      title: c.getAttribute("title") || "",
      label: c.getAttribute("aria-label") || "",
    }));
    return {
      cards,
      selected: window.__game2048.selectedModelId,
      autoRunning: window.__game2048.autoRunning,
      checked: document.querySelector('.model-card[aria-checked="true"]')?.dataset.modelId ?? null,
      groupTitles: [...document.querySelectorAll(".model-group-title")].map((x) => x.textContent),
    };
  });
  const broken = info.cards.filter((c) => c.disabled);
  const okCards = info.cards.filter((c) => !c.disabled);
  check("T11 unavailable models render as disabled 不可用 cards with their error reason (text + title + aria)",
    JSON.stringify(broken.map((c) => c.id)) === JSON.stringify(["td-state", "fc_cnn_td_afterstate"])
      && broken.every((c) => c.disabled === true && c.ariaDisabled === "true" && c.dataUnavailable === "true" && c.tag === "不可用"
        && c.tab === "-1" && c.checked === "false" && c.sub.length > 0
        && c.title.includes("不可用") && c.title.includes(c.sub) && c.label.includes("不可用") && c.label.includes(c.sub)),
    broken);
  check("T11 server auto-selection skips unavailable entries and picks the first selectable model (q-learning)",
    info.selected === "q-learning" && info.checked === "q-learning" && info.autoRunning === true
      && okCards.length === 3 && info.groupTitles.join("|") === "Reproduce (2014)|Deep RL",
    { selected: info.selected, autoRunning: info.autoRunning, okIds: okCards.map((c) => c.id) });

  await page.evaluate(() => document.querySelector('.model-card[data-model-id="td-state"]').click());
  await page.evaluate(() => window.__game2048._handleModelSelect("td-state"));
  await sleep(250);
  const afterBlockedClick = await page.evaluate(() => ({ selected: window.__game2048.selectedModelId, selectCalls: window.__selectCalls, checked: document.querySelector('.model-card[aria-checked="true"]')?.dataset.modelId }));
  check("T11 clicking an unavailable card (or calling the handler directly) never changes selection; no select request sent",
    afterBlockedClick.selected === "q-learning" && afterBlockedClick.checked === "q-learning" && afterBlockedClick.selectCalls === 0,
    afterBlockedClick);

  await page.focus('.model-card[data-model-id="q-learning"]');
  const visited = [];
  for (const expected of ["td-afterstate", "fc_cnn_double_dqn", "q-learning"]) {
    await page.keyboard.press("ArrowDown");
    await page.waitForFunction((id) => window.__game2048.selectedModelId === id, { timeout: 3000 }, expected);
    visited.push(await page.evaluate(() => document.activeElement?.dataset?.modelId));
  }
  check("T11 arrow-key navigation skips the disabled cards and roams the three selectable cards",
    JSON.stringify(visited) === JSON.stringify(["td-afterstate", "fc_cnn_double_dqn", "q-learning"]), visited);
  noLogs(page, "T11 partial");
  await page.close(); await srv.stop();

  const srvAll = await server("grouped-all-unavailable", { seed: 7 });
  const pageAll = await openPage(browser, { url: srvAll.url, best: 0 });
  await pageAll.click("#tab-auto");
  await pageAll.waitForFunction(() => window.__game2048.modelsAvailable && document.querySelectorAll(".model-card").length === 5, { timeout: 8000 });
  await sleep(500);
  const all = await pageAll.evaluate(() => ({
    selected: window.__game2048.selectedModelId,
    autoRunning: window.__game2048.autoRunning,
    autoPaused: window.__game2048.autoPaused,
    loop: window.__game2048.autoLoopActive,
    cards: document.querySelectorAll(".model-card").length,
    disabled: document.querySelectorAll(".model-card:disabled").length,
    tags: [...document.querySelectorAll(".model-unavailable-tag")].map((x) => x.textContent),
    status: document.getElementById("auto-status").dataset.state,
    statusText: document.getElementById("auto-status-text").textContent,
    warningShownInText: document.getElementById("auto-status-text").textContent.includes("no available models"),
    pauseHidden: document.getElementById("auto-pause-btn").hidden,
  }));
  check("T11 all models unavailable: 5 disabled cards shown with reasons, no selection, clear error, loop not started",
    all.cards === 5 && all.disabled === 5 && all.tags.length === 5 && all.selected === null
      && all.autoRunning === false && all.autoPaused === false && all.loop === 0
      && all.status === "error" && all.warningShownInText === true && all.pauseHidden === true,
    all);
  await pageAll.evaluate(() => window.__game2048._handleModelSelect("q-learning"));
  await sleep(200);
  check("T11 all unavailable: direct select attempt is ignored (selected stays null, no loop)",
    (await pageAll.evaluate(() => window.__game2048.selectedModelId)) === null
      && (await pageAll.evaluate(() => window.__game2048.autoRunning)) === false);
  noLogs(pageAll, "T11 all");
  await pageAll.close(); await srvAll.stop();
}

/* ===================================================================== */
/* T12 Pause / Resume                                                    */
/* ===================================================================== */
section("T12 RL auto-play Pause / Resume: freeze, resume, single loop, cleanup");
{
  const srv = await server("mock", { seed: 31337 });
  const page = await openPage(browser, { url: srv.url, best: 0 });
  await installAutoStepSpy(page);

  const manual0 = await page.evaluate(() => ({
    hidden: document.getElementById("auto-pause-btn").hidden,
    display: getComputedStyle(document.getElementById("auto-pause-btn")).display,
    panelHidden: document.getElementById("panel-auto").hidden,
    paused: window.__game2048.autoPaused,
    running: window.__game2048.autoRunning,
  }));
  const st0 = await fetchState(page);
  const keyMap = { up: "ArrowUp", right: "ArrowRight", down: "ArrowDown", left: "ArrowLeft" };
  await page.keyboard.press(keyMap[st0.legal_actions[0]]); await sleep(500);
  const st1 = await fetchState(page);
  check("T12 manual mode: Pause control hidden, autoPaused false, manual move unaffected",
    manual0.hidden === true && manual0.display === "none" && manual0.panelHidden === true
      && manual0.paused === false && manual0.running === false && st1.moves === st0.moves + 1,
    { manual0, before: st0.moves, after: st1.moves });

  await page.evaluate(() => { const s = document.getElementById("speed-slider"); s.value = "0"; s.dispatchEvent(new Event("input", { bubbles: true })); });
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048.autoLoopActive === 1, { timeout: 8000 });
  await page.waitForFunction(() => window.__game2048._autoSleepCancel !== null, { timeout: 5000 });
  await sleep(60);
  const running = await page.evaluate(() => ({
    hidden: document.getElementById("auto-pause-btn").hidden,
    disabled: document.getElementById("auto-pause-btn").disabled,
    label: document.getElementById("auto-pause-label").textContent,
    aria: document.getElementById("auto-pause-btn").getAttribute("aria-label"),
    dataPaused: document.getElementById("auto-pause-btn").dataset.paused,
    status: document.getElementById("auto-status").dataset.state,
    chip: document.getElementById("mode-chip-text").textContent,
    loop: window.__game2048.autoLoopActive,
    running: window.__game2048.autoRunning,
    paused: window.__game2048.autoPaused,
  }));
  check("T12 auto running: Pause control visible/enabled labelled 暂停, status running, one loop",
    running.hidden === false && running.disabled === false && running.label === "暂停"
      && /Pause/.test(running.aria) && running.dataPaused === "false" && running.status === "running"
      && running.chip.includes("对弈中") && running.loop === 1 && running.running === true && running.paused === false,
    running);

  const beforePause = await pauseSnapshot(page);
  const callsBeforePause = await page.evaluate(() => window.__autoStepCalls);
  await page.click("#auto-pause-btn");
  await page.waitForFunction(() => window.__game2048.autoPaused === true, { timeout: 2000 });
  await page.waitForFunction(() => window.__game2048.autoLoopActive === 0, { timeout: 3000 });
  const pausedUI = await page.evaluate(() => ({
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    autoLoopActive: window.__game2048.autoLoopActive,
    status: document.getElementById("auto-status").dataset.state,
    statusText: document.getElementById("auto-status-text").textContent,
    chip: document.getElementById("mode-chip-text").textContent,
    label: document.getElementById("auto-pause-label").textContent,
    aria: document.getElementById("auto-pause-btn").getAttribute("aria-label"),
    hidden: document.getElementById("auto-pause-btn").hidden,
    disabled: document.getElementById("auto-pause-btn").disabled,
    dataPaused: document.getElementById("auto-pause-btn").dataset.paused,
    appPaused: document.getElementById("app").dataset.autoPaused,
  }));
  check("T12 Pause: loop stops, paused status text + mode chip + Resume label agree",
    pausedUI.autoPaused === true && pausedUI.autoRunning === false && pausedUI.autoLoopActive === 0
      && pausedUI.status === "paused" && pausedUI.statusText === "自动对弈已暂停"
      && pausedUI.chip === "自动 · 已暂停" && pausedUI.label === "继续"
      && /Resume/.test(pausedUI.aria) && pausedUI.hidden === false && pausedUI.disabled === false
      && pausedUI.dataPaused === "true" && pausedUI.appPaused === "true",
    pausedUI);
  const pausedAt = await pauseSnapshot(page);
  const callsAtPause = await page.evaluate(() => window.__autoStepCalls);
  await sleep(2500);
  const frozen = await pauseSnapshot(page);
  const callsFrozen = await page.evaluate(() => window.__autoStepCalls);
  const frozenServer = await fetchState(page);
  check("T12 paused for 3+ autoplay intervals: board/score/moves/gameId/selected model unchanged, zero autoStep requests",
    JSON.stringify(frozen) === JSON.stringify(pausedAt) && callsFrozen === callsAtPause
      && frozenServer.moves === pausedAt.moves && frozenServer.score === pausedAt.score
      && JSON.stringify(frozenServer.board) === pausedAt.board,
    { pausedAt, frozen, callsAtPause, callsFrozen, serverMoves: frozenServer.moves });

  const callsBeforeResume = await page.evaluate(() => window.__autoStepCalls);
  const tokenBeforeResume = await page.evaluate(() => window.__game2048.autoToken);
  await page.click("#auto-pause-btn");
  await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048.autoPaused === false, { timeout: 3000 });
  await page.waitForFunction((prev) => window.__game2048.state.moves > prev, { timeout: 5000 }, pausedAt.moves);
  const resumed = await page.evaluate(() => ({
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    autoLoopActive: window.__game2048.autoLoopActive,
    token: window.__game2048.autoToken,
    label: document.getElementById("auto-pause-label").textContent,
    status: document.getElementById("auto-status").dataset.state,
    chip: document.getElementById("mode-chip-text").textContent,
    hidden: document.getElementById("auto-pause-btn").hidden,
  }));
  const resumedSnap = await pauseSnapshot(page);
  check("T12 Resume: one loop continues from the paused board (same gameId/model, moves +1), running state restored",
    resumed.autoPaused === false && resumed.autoRunning === true && resumed.autoLoopActive === 1
      && resumed.token > tokenBeforeResume && resumed.label === "暂停" && resumed.status === "running"
      && resumed.chip === "自动 · 对弈中" && resumed.hidden === false
      && resumedSnap.gameId === pausedAt.gameId && resumedSnap.selected === pausedAt.selected
      && resumedSnap.moves === pausedAt.moves + 1,
    { resumed, resumedSnap, pausedAt });

  const measureStart = await page.evaluate(() => ({ calls: window.__autoStepCalls, times: window.__autoStepTimes.length }));
  await sleep(2400);
  const measure = await page.evaluate(() => ({
    calls: window.__autoStepCalls,
    times: window.__autoStepTimes.slice(),
    token: window.__game2048.autoToken,
    loop: window.__game2048.autoLoopActive,
    running: window.__game2048.autoRunning,
    paused: window.__game2048.autoPaused,
    moves: window.__game2048.state.moves,
  }));
  const callsInWindow = measure.calls - measureStart.calls;
  const newTimes = measure.times.slice(measureStart.times);
  const gaps = newTimes.slice(1).map((t, i) => Math.round(t - newTimes[i]));
  const minGap = gaps.length ? Math.min(...gaps) : 0;
  check("T12 no accelerated / duplicate autoplay after Resume (800ms interval): ~3 steps in 2.4s, gaps >= 500ms, one loop",
    callsInWindow >= 2 && callsInWindow <= 5 && gaps.length >= 1 && minGap >= 500
      && measure.loop === 1 && measure.token === resumed.token
      && measure.running === true && measure.paused === false,
    { callsInWindow, gaps, minGap, loop: measure.loop, tokenEq: measure.token === resumed.token });

  let cycleOk = true;
  const cycleDetails = [];
  for (let i = 1; i <= 3; i += 1) {
    await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048.autoPaused === false && window.__game2048._autoSleepCancel !== null, { timeout: 5000 });
    const b = await page.evaluate(() => ({ moves: window.__game2048.state.moves, calls: window.__autoStepCalls }));
    await page.click("#auto-pause-btn");
    await page.waitForFunction(() => window.__game2048.autoPaused === true && window.__game2048.autoLoopActive === 0, { timeout: 2500 });
    await sleep(300);
    const f = await page.evaluate(() => ({ moves: window.__game2048.state.moves, calls: window.__autoStepCalls, paused: window.__game2048.autoPaused, status: document.getElementById("auto-status").dataset.state, text: document.getElementById("auto-status-text").textContent, label: document.getElementById("auto-pause-label").textContent }));
    const okPause = f.moves === b.moves && f.calls === b.calls && f.paused === true && f.status === "paused" && f.text === "自动对弈已暂停" && f.label === "继续";
    await page.click("#auto-pause-btn");
    await page.waitForFunction((prev) => window.__game2048.autoRunning === true && window.__game2048.state.moves > prev, { timeout: 5000 }, b.moves);
    const r = await page.evaluate(() => ({ loop: window.__game2048.autoLoopActive, paused: window.__game2048.autoPaused, label: document.getElementById("auto-pause-label").textContent, status: document.getElementById("auto-status").dataset.state }));
    const okResume = r.loop === 1 && r.paused === false && r.label === "暂停" && r.status === "running";
    if (!(okPause && okResume)) cycleOk = false;
    cycleDetails.push({ i, b, f, r });
  }
  check("T12 Pause -> Resume -> Pause x3: every cycle freezes then resumes from the same board with one loop", cycleOk, cycleDetails);

  await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048._autoSleepCancel !== null, { timeout: 5000 });
  await page.click("#auto-pause-btn");
  await page.waitForFunction(() => window.__game2048.autoPaused === true && window.__game2048.autoLoopActive === 0, { timeout: 2500 });
  const beforeManual = await pauseSnapshot(page);
  await page.click("#tab-manual");
  await page.waitForFunction(() => window.__game2048.mode === "manual" && window.__game2048.autoLoopActive === 0, { timeout: 3000 });
  await sleep(250);
  const afterManual = await page.evaluate(() => ({
    mode: window.__game2048.mode,
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    hidden: document.getElementById("auto-pause-btn").hidden,
    btnDisplay: getComputedStyle(document.getElementById("auto-pause-btn")).display,
    panelHidden: document.getElementById("panel-auto").hidden,
    chip: document.getElementById("mode-chip-text").textContent,
    statusText: document.getElementById("auto-status-text").textContent,
    appPaused: document.getElementById("app").dataset.autoPaused,
  }));
  const afterManualSnap = await pauseSnapshot(page);
  await sleep(400);
  const afterManualSnap2 = await pauseSnapshot(page);
  check("T12 leaving auto mode while paused clears pause state/loop and hides the control; board stays frozen",
    afterManual.mode === "manual" && afterManual.autoPaused === false && afterManual.autoRunning === false
      && afterManual.hidden === true && afterManual.btnDisplay === "none" && afterManual.panelHidden === true
      && afterManual.chip === "手动" && afterManual.appPaused === "false"
      && afterManual.statusText !== "自动对弈已暂停" && afterManual.statusText.includes("切换到自动模式")
      && afterManualSnap.moves === beforeManual.moves && afterManualSnap2.moves === beforeManual.moves,
    afterManual);

  const manualAgain = await fetchState(page);
  await page.keyboard.press(keyMap[manualAgain.legal_actions[0]]); await sleep(450);
  const manualAgainAfter = await fetchState(page);
  check("T12 after leaving paused auto mode, manual play works normally", manualAgainAfter.moves === manualAgain.moves + 1, { before: manualAgain.moves, after: manualAgainAfter.moves });

  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048.autoLoopActive === 1, { timeout: 8000 });
  const backAuto = await page.evaluate(() => ({ paused: window.__game2048.autoPaused, loop: window.__game2048.autoLoopActive, hidden: document.getElementById("auto-pause-btn").hidden, label: document.getElementById("auto-pause-label").textContent }));
  check("T12 returning to auto after leaving while paused starts one fresh loop (not stuck paused)",
    backAuto.paused === false && backAuto.loop === 1 && backAuto.hidden === false && backAuto.label === "暂停", backAuto);

  await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048._autoSleepCancel !== null, { timeout: 5000 });
  await page.click("#auto-pause-btn");
  await page.waitForFunction(() => window.__game2048.autoPaused === true && window.__game2048.autoLoopActive === 0, { timeout: 2500 });
  const preNew = await page.evaluate(() => ({ gameId: window.__game2048.state.gameId, selected: window.__game2048.selectedModelId }));
  await page.click("#new-game-btn");
  await page.waitForFunction((gid) => window.__game2048.state.gameId === gid + 1 && window.__game2048.autoRunning === true, { timeout: 8000 }, preNew.gameId);
  await page.waitForFunction((gid) => window.__game2048.state.gameId === gid && window.__game2048.state.moves >= 1, { timeout: 6000 }, preNew.gameId + 1);
  const postNew = await page.evaluate(() => ({
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    loop: window.__game2048.autoLoopActive,
    label: document.getElementById("auto-pause-label").textContent,
    hidden: document.getElementById("auto-pause-btn").hidden,
    status: document.getElementById("auto-status").dataset.state,
    chip: document.getElementById("mode-chip-text").textContent,
    gameId: window.__game2048.state.gameId,
    moves: window.__game2048.state.moves,
    selected: window.__game2048.selectedModelId,
  }));
  check("T12 new game while paused clears pause and restarts one auto loop (new gameId, same selected model)",
    postNew.autoPaused === false && postNew.autoRunning === true && postNew.loop === 1
      && postNew.label === "暂停" && postNew.hidden === false && postNew.status === "running"
      && postNew.chip.includes("对弈中") && postNew.gameId === preNew.gameId + 1
      && postNew.moves >= 1 && postNew.selected === preNew.selected,
    { preNew, postNew });

  await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048._autoSleepCancel !== null, { timeout: 5000 });
  await page.click("#auto-pause-btn");
  await page.waitForFunction(() => window.__game2048.autoPaused === true && window.__game2048.autoLoopActive === 0, { timeout: 2500 });
  const preSwitch = await page.evaluate(() => ({
    gameId: window.__game2048.state.gameId, moves: window.__game2048.state.moves,
    selected: window.__game2048.selectedModelId,
    other: [...document.querySelectorAll(".model-card")].map((c) => c.dataset.modelId).find((id) => id !== window.__game2048.selectedModelId),
  }));
  await page.click('.model-card[data-model-id="' + preSwitch.other + '"]');
  await page.waitForFunction((id) => window.__game2048.selectedModelId === id && window.__game2048.autoRunning === true, { timeout: 5000 }, preSwitch.other);
  await page.waitForFunction((prev) => window.__game2048.state.moves > prev, { timeout: 5000 }, preSwitch.moves);
  const postSwitch = await page.evaluate(() => ({
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    loop: window.__game2048.autoLoopActive,
    label: document.getElementById("auto-pause-label").textContent,
    status: document.getElementById("auto-status").dataset.state,
    statusText: document.getElementById("auto-status-text").textContent,
    chip: document.getElementById("mode-chip-text").textContent,
    gameId: window.__game2048.state.gameId,
    moves: window.__game2048.state.moves,
    selected: window.__game2048.selectedModelId,
  }));
  check("T12 switching model while paused clears pause and resumes auto with the new model (same game/board)",
    postSwitch.autoPaused === false && postSwitch.autoRunning === true && postSwitch.loop === 1
      && postSwitch.label === "暂停" && postSwitch.status === "running"
      && postSwitch.chip.includes("对弈中") && postSwitch.gameId === preSwitch.gameId
      && postSwitch.moves > preSwitch.moves && postSwitch.selected === preSwitch.other
      && postSwitch.statusText.includes("自动对弈中"),
    { preSwitch, postSwitch });

  // In-flight autoStep: pause, then let the committed response arrive late.
  await page.waitForFunction(() => window.__game2048.autoRunning === true && window.__game2048._autoSleepCancel !== null, { timeout: 5000 });
  await page.evaluate(() => {
    const app = window.__game2048;
    window.__gateArmed = false;
    window.__gateRelease = null;
    app.api.autoStep = (...args) => window.__autoStepSpy(...args).then((data) => new Promise((resolve) => {
      window.__gateArmed = true;
      window.__gateRelease = () => { window.__gateRelease = null; resolve(data); };
    }));
  });
  await page.waitForFunction(() => window.__gateArmed === true, { timeout: 5000 });
  const midFlight = await page.evaluate(() => ({ moves: window.__game2048.state.moves, loop: window.__game2048.autoLoopActive, running: window.__game2048.autoRunning }));
  const midServer = await fetchState(page);
  await page.click("#auto-pause-btn");
  await page.waitForFunction(() => window.__game2048.autoPaused === true, { timeout: 2000 });
  const held = await page.evaluate(() => ({
    moves: window.__game2048.state.moves, autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning, loop: window.__game2048.autoLoopActive,
    statusText: document.getElementById("auto-status-text").textContent, chip: document.getElementById("mode-chip-text").textContent,
  }));
  check("T12 in-flight autoStep: pause is immediate while the server-committed response is held; UI still on the old board",
    held.autoPaused === true && held.autoRunning === false && held.moves === midFlight.moves
      && held.statusText === "自动对弈已暂停" && held.chip === "自动 · 已暂停" && held.loop === 1
      && midServer.moves === midFlight.moves + 1,
    { midFlight, held, serverMoves: midServer.moves });
  await page.evaluate(() => window.__gateRelease && window.__gateRelease());
  await page.waitForFunction((prev) => window.__game2048.state.moves === prev + 1, { timeout: 3000 }, midFlight.moves);
  await page.waitForFunction(() => window.__game2048.autoLoopActive === 0, { timeout: 2000 });
  const afterLate = await page.evaluate(() => ({
    moves: window.__game2048.state.moves,
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    loop: window.__game2048.autoLoopActive,
    status: document.getElementById("auto-status").dataset.state,
    statusText: document.getElementById("auto-status-text").textContent,
    chip: document.getElementById("mode-chip-text").textContent,
    label: document.getElementById("auto-pause-label").textContent,
    hidden: document.getElementById("auto-pause-btn").hidden,
  }));
  check("T12 late in-flight callback applies the committed move once but stays paused (no next step scheduled)",
    afterLate.moves === midFlight.moves + 1 && afterLate.autoPaused === true && afterLate.autoRunning === false
      && afterLate.loop === 0 && afterLate.status === "paused" && afterLate.statusText === "自动对弈已暂停"
      && afterLate.chip === "自动 · 已暂停" && afterLate.label === "继续" && afterLate.hidden === false,
    afterLate);
  const callsAfterLate = await page.evaluate(() => window.__autoStepCalls);
  await sleep(1800);
  const later = await page.evaluate(() => ({ moves: window.__game2048.state.moves, calls: window.__autoStepCalls, loop: window.__game2048.autoLoopActive, paused: window.__game2048.autoPaused }));
  check("T12 after the late in-flight response: frozen for 2+ intervals, no extra autoStep request",
    later.moves === afterLate.moves && later.calls === callsAfterLate && later.loop === 0 && later.paused === true, later);

  await page.evaluate(() => { window.__game2048.api.autoStep = window.__autoStepSpy; });
  await page.click("#auto-pause-btn");
  await page.waitForFunction((prev) => window.__game2048.autoRunning === true && window.__game2048.state.moves > prev, { timeout: 5000 }, afterLate.moves);
  const resumedAfterLate = await page.evaluate(() => ({ loop: window.__game2048.autoLoopActive, paused: window.__game2048.autoPaused, label: document.getElementById("auto-pause-label").textContent }));
  check("T12 Resume after the late in-flight step continues from that same board with one loop",
    resumedAfterLate.loop === 1 && resumedAfterLate.paused === false && resumedAfterLate.label === "暂停", resumedAfterLate);
  noLogs(page, "T12");
  await page.close(); await srv.stop();
}

/* ===================================================================== */
/* T13 pause + in-flight game over                                       */
/* ===================================================================== */
section("T13 Pause + in-flight autoStep ends the game: pause state cleaned, loop stopped, restart works");
{
  const srv = await server("auto-lose", { seed: 7 });
  const page = await openPage(browser, { url: srv.url, best: 0 });
  await installAutoStepSpy(page);
  const start = await uiSnapshot(page);
  check("T13 auto-lose scene preloads a near-terminal board (300 moves, one LEFT move from over)",
    start.state.moves === 300 && start.state.over === false && start.autoRunning === false && start.overlayHidden === true,
    { moves: start.state.moves, over: start.state.over, gameId: start.state.gameId });
  await page.evaluate(() => {
    const app = window.__game2048;
    window.__gateArmed = false;
    window.__gateRelease = null;
    app.api.autoStep = (...args) => window.__autoStepSpy(...args).then((data) => new Promise((resolve) => {
      window.__gateArmed = true;
      window.__gateRelease = () => { window.__gateRelease = null; resolve(data); };
    }));
  });
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__gateArmed === true, { timeout: 8000 });
  const armed = await uiSnapshot(page);
  check("T13 auto play is waiting on the in-flight step (response held, UI not yet over)",
    armed.autoRunning === true && armed.state.over === false && armed.state.moves === 300 && armed.autoPaused === false,
    { autoRunning: armed.autoRunning, moves: armed.state.moves, over: armed.state.over });
  await page.click("#auto-pause-btn");
  await page.waitForFunction(() => window.__game2048.autoPaused === true, { timeout: 2000 });
  await page.evaluate(() => window.__gateRelease());
  await page.waitForFunction(() => window.__game2048.state.over === true, { timeout: 3000 });
  await page.waitForFunction(() => window.__game2048.overlayOpen === "over", { timeout: 4000 });
  await sleep(400);
  const over = await page.evaluate(() => ({
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    loop: window.__game2048.autoLoopActive,
    status: document.getElementById("auto-status").dataset.state,
    statusText: document.getElementById("auto-status-text").textContent,
    chip: document.getElementById("mode-chip-text").textContent,
    hidden: document.getElementById("auto-pause-btn").hidden,
    appPaused: document.getElementById("app").dataset.autoPaused,
    overlayOpen: window.__game2048.overlayOpen,
    moves: window.__game2048.state.moves,
    over: window.__game2048.state.over,
    calls: window.__autoStepCalls,
  }));
  check("T13 in-flight step ends the game: pause cleared, status/chip over, Pause hidden, loop stopped",
    over.autoPaused === false && over.autoRunning === false && over.loop === 0
      && over.status === "over" && over.statusText === "对局结束，可开始新游戏"
      && over.chip === "自动 · 已结束" && over.hidden === true && over.appPaused === "false"
      && over.overlayOpen === "over" && over.moves === 301 && over.over === true && over.calls === 1,
    over);
  await sleep(1000);
  const overLater = await page.evaluate(() => ({ moves: window.__game2048.state.moves, calls: window.__autoStepCalls, loop: window.__game2048.autoLoopActive, paused: window.__game2048.autoPaused }));
  check("T13 after game over: no further auto steps / loop / pause state",
    overLater.moves === 301 && overLater.calls === 1 && overLater.loop === 0 && overLater.paused === false, overLater);

  const gameIdAtOver = start.state.gameId;
  await page.click("#overlay-primary");
  await page.waitForFunction((gid) => window.__game2048.state.gameId === gid + 1 && window.__game2048.autoRunning === true, { timeout: 8000 }, gameIdAtOver);
  const restart = await page.evaluate(() => ({
    autoPaused: window.__game2048.autoPaused,
    autoRunning: window.__game2048.autoRunning,
    loop: window.__game2048.autoLoopActive,
    hidden: document.getElementById("auto-pause-btn").hidden,
    label: document.getElementById("auto-pause-label").textContent,
    status: document.getElementById("auto-status").dataset.state,
    overlayOpen: window.__game2048.overlayOpen,
    gameId: window.__game2048.state.gameId,
    over: window.__game2048.state.over,
  }));
  check("T13 再来一局 after the paused game over clears the state and resumes auto with a visible Pause control",
    restart.autoPaused === false && restart.autoRunning === true && restart.loop === 1
      && restart.hidden === false && restart.label === "暂停" && restart.status === "running"
      && restart.overlayOpen === null && restart.gameId === gameIdAtOver + 1 && restart.over === false,
    restart);
  noLogs(page, "T13");
  await page.close(); await srv.stop();
}

/* ====================================================================== */
/* Summary                                                                 */
/* ====================================================================== */
await browser.close();
for (const s of servers) { try { await s.stop(); } catch (error) { /* already stopped */ } }
const failed = results.filter((r) => !r.ok);
console.log(`\n===== E2E SUMMARY: ${results.length - failed.length}/${results.length} checks passed =====`);
if (failed.length) {
  console.log("FAILED CHECKS:");
  for (const f of failed) console.log(" - " + f.name);
  process.exitCode = 1;
}
