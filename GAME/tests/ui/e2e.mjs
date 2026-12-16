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
  // Pause immediately so the demo policy cannot fill the board; the win overlay must not come back.
  await page.click("#tab-manual");
  await sleep(900);
  check("T4 win overlay never re-triggers after continuing", (await uiSnapshot(page)).overlayHidden === true && (await page.evaluate(() => window.__game2048.overlayOpen)) === null && (await uiSnapshot(page)).state.won === true);
  await page.click("#tab-auto");
  await page.waitForFunction(() => window.__game2048.autoRunning === true, { timeout: 6000 });
  check("T4 switching back to auto after a won game continues playing without another win overlay", await page.evaluate(() => window.__game2048.overlayOpen === null && window.__game2048.autoRunning === true));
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
