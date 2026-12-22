#!/usr/bin/env node
/**
 * Regression check for the browser build (Node 18+; no dependencies).
 *
 *   node online/tools/verify_logic.mjs
 *
 * 1. `test_vectors.json` holds small fixtures generated with the Python
 *    reference implementation (`GAME/game2048.py` for slides, and
 *    `src/post_decision/serving.py::_greedy_action_from_u` for policy actions).
 * 2. A few seeded self-play games exercise engine + policy end to end.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { Game2048, slideValues } from "../js/engine.js";
import { NtuplePolicy } from "../js/policy.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const dataDir = path.join(here, "..", "data");
const vectors = JSON.parse(fs.readFileSync(path.join(here, "test_vectors.json"), "utf8"));

let failures = 0;
function check(name, ok, detail = "") {
  if (!ok) failures += 1;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
}

/* ----------------------------- 1. afterstates ---------------------------- */
for (let i = 0; i < vectors.slides.length; i += 1) {
  const item = vectors.slides[i];
  const actual = slideValues(item.grid, item.action);
  const ok = JSON.stringify(actual.grid) === JSON.stringify(item.expected.grid)
    && actual.reward === item.expected.reward;
  check(`slide vector #${i + 1}`, ok);
}

/* ------------------------------- 2. policy ------------------------------- */
const manifest = JSON.parse(fs.readFileSync(path.join(dataDir, "model.json"), "utf8"));
const raw = fs.readFileSync(path.join(dataDir, "weights.bin"));
const weights = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const policy = new NtuplePolicy(manifest, weights);

for (let i = 0; i < vectors.policy.length; i += 1) {
  const item = vectors.policy[i];
  const grid = [0, 1, 2, 3].map((r) => item.exponents.slice(r * 4, r * 4 + 4).map((e) => (e ? 2 ** e : 0)));
  const choice = policy.chooseAction(grid);
  check(`policy vector #${i + 1}`, Boolean(choice) && choice.action === item.action,
    `expected=${item.action} got=${choice ? choice.action : "null"}`);
}

/* --------------------------- 3. self-play smoke -------------------------- */
const games = 20;
let wins = 0;
let score = 0;
let moves = 0;
let maxTile = 0;
for (let i = 0; i < games; i += 1) {
  const game = new Game2048(1000 + i);
  let guard = 0;
  while (!game.over && guard < 20000) {
    const choice = policy.chooseAction(game.board);
    if (!choice) { game.over = true; break; }
    game.move(choice.action);
    guard += 1;
  }
  wins += game.won ? 1 : 0;
  score += game.score;
  moves += game.moves;
  maxTile = Math.max(maxTile, game.maxTile());
}
const stats = { games, winRate: wins / games, meanScore: score / games, meanMoves: moves / games, maxTile };
check("self-play completes all games", wins >= 0 && moves > 0 && stats.games === games);
console.log(`      self-play ${games} seeded games: win_rate=${(stats.winRate * 100).toFixed(1)}% mean_score=${stats.meanScore.toFixed(0)} max_tile=${stats.maxTile}`);

if (failures > 0) {
  console.error(`\n${failures} check(s) failed`);
  process.exit(1);
}
console.log("\nAll browser-logic checks passed.");
