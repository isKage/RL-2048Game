/**
 * Local 2048 game engine for the static GitHub Pages build.
 *
 * This is a faithful JavaScript port of the rules used by GAME/game2048.py:
 * same action codes (0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT), same slide/merge
 * semantics, same per-tile transition / merge / spawn trace that the UI needs
 * for its animation choreography.  It has no dependencies and runs entirely
 * in the browser -- there is no server in the static build.
 */

export const BOARD_SIZE = 4;
export const WIN_TILE = 2048;
export const NUM_INITIAL_TILES = 2;
export const RANDOM_FOUR_PROB = 0.1;

/** Labels indexed by action code (matches GAME.game2048.Action). */
export const ACTION_NAMES = ["up", "right", "down", "left"];
const ACTION_BY_LABEL = Object.fromEntries(ACTION_NAMES.map((name, index) => [name, index]));

/**
 * The four lines of the board for each action, each listed from the edge the
 * tiles slide towards (the same geometry as GAME/game2048.py `_LINES`).
 * @returns {Array<Array<Array<[number, number]>>>}
 */
function buildLines() {
  const board = BOARD_SIZE;
  const left = [];
  const right = [];
  const up = [];
  const down = [];
  for (let r = 0; r < board; r += 1) {
    const rowLeft = [];
    const rowRight = [];
    for (let c = 0; c < board; c += 1) {
      rowLeft.push([r, c]);
      rowRight.push([r, board - 1 - c]);
    }
    left.push(rowLeft);
    right.push(rowRight);
  }
  for (let c = 0; c < board; c += 1) {
    const colUp = [];
    const colDown = [];
    for (let r = 0; r < board; r += 1) {
      colUp.push([r, c]);
      colDown.push([board - 1 - r, c]);
    }
    up.push(colUp);
    down.push(colDown);
  }
  // Indexed by action code: 0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT.
  return [up, right, down, left];
}

const LINES = buildLines();

function emptyGrid() {
  return Array.from({ length: BOARD_SIZE }, () => new Array(BOARD_SIZE).fill(0));
}

export function gridEquals(a, b) {
  for (let r = 0; r < BOARD_SIZE; r += 1) {
    for (let c = 0; c < BOARD_SIZE; c += 1) {
      if (a[r][c] !== b[r][c]) return false;
    }
  }
  return true;
}

function copyGrid(grid) {
  return grid.map((row) => row.slice());
}

/** Coerce a label / integer code into the canonical action code (0..3). */
export function coerceAction(action) {
  if (typeof action === "number" && Number.isInteger(action) && action >= 0 && action < 4) {
    return action;
  }
  if (typeof action === "string") {
    const key = action.trim().toLowerCase();
    if (Object.prototype.hasOwnProperty.call(ACTION_BY_LABEL, key)) return ACTION_BY_LABEL[key];
  }
  throw new Error(`Invalid action: ${String(action)}`);
}

/** Whether a line (edge-ordered values) changes when slid towards its first cell. */
function lineCanMove(values) {
  const nz = values.filter(Boolean);
  if (!nz.length) return false;
  for (let i = 0; i < nz.length; i += 1) {
    if (values[i] !== nz[i]) return true;
  }
  for (let i = 0; i + 1 < nz.length; i += 1) {
    if (nz[i] === nz[i + 1]) return true;
  }
  return false;
}

/**
 * Deterministic afterstate for one action (no random tile spawned).
 * Returns a fresh 4x4 value grid and the merge reward.
 * @returns {Object} {grid, reward}
 */
export function slideValues(grid, action) {
  const act = coerceAction(action);
  const newGrid = emptyGrid();
  let reward = 0;
  for (const line of LINES[act]) {
    const nz = [];
    for (const [r, c] of line) {
      const value = grid[r][c];
      if (value) nz.push(value);
    }
    let outIndex = 0;
    let i = 0;
    while (i < nz.length) {
      const [tr, tc] = line[outIndex];
      if (i + 1 < nz.length && nz[i] === nz[i + 1]) {
        const merged = nz[i] * 2;
        reward += merged;
        newGrid[tr][tc] = merged;
        i += 2;
      } else {
        newGrid[tr][tc] = nz[i];
        i += 1;
      }
      outIndex += 1;
    }
  }
  return { grid: newGrid, reward };
}

/**
 * Slide + merge while tracking tile identities and per-tile transitions.
 * Mirrors GAME/game2048.py `_slide_with_trace` exactly.
 */
function slideWithTrace(grid, tileIds, action, allocateId) {
  const newGrid = emptyGrid();
  const newIds = emptyGrid();
  let reward = 0;
  const transitions = [];
  const merges = [];
  for (const line of LINES[action]) {
    const tiles = [];
    for (const [r, c] of line) {
      const value = grid[r][c];
      if (value) tiles.push({ r, c, value, id: tileIds[r][c] });
    }
    let outIndex = 0;
    let i = 0;
    while (i < tiles.length) {
      const first = tiles[i];
      const [tr, tc] = line[outIndex];
      const second = i + 1 < tiles.length ? tiles[i + 1] : null;
      if (second && second.value === first.value) {
        const mergedValue = first.value * 2;
        const mergedId = allocateId();
        reward += mergedValue;
        newGrid[tr][tc] = mergedValue;
        newIds[tr][tc] = mergedId;
        transitions.push({
          tile_id: first.id,
          value: first.value,
          from: [first.r, first.c],
          to: [tr, tc],
          moved: first.r !== tr || first.c !== tc,
          merged: true,
          merge_id: mergedId,
        });
        transitions.push({
          tile_id: second.id,
          value: second.value,
          from: [second.r, second.c],
          to: [tr, tc],
          moved: second.r !== tr || second.c !== tc,
          merged: true,
          merge_id: mergedId,
        });
        merges.push({
          tile_id: mergedId,
          value: mergedValue,
          row: tr,
          col: tc,
          source_ids: [first.id, second.id],
        });
        i += 2;
      } else {
        newGrid[tr][tc] = first.value;
        newIds[tr][tc] = first.id;
        transitions.push({
          tile_id: first.id,
          value: first.value,
          from: [first.r, first.c],
          to: [tr, tc],
          moved: first.r !== tr || first.c !== tc,
          merged: false,
          merge_id: null,
        });
        i += 1;
      }
      outIndex += 1;
    }
  }
  return { grid: newGrid, ids: newIds, reward, transitions, merges };
}

/** Small deterministic 32-bit PRNG (Mulberry32); uniform in [0, 1). */
function mulberry32(seed) {
  let state = seed >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A fresh 32-bit seed from the browser CSPRNG (falls back to Math.random). */
export function randomSeed() {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      const buffer = new Uint32Array(1);
      crypto.getRandomValues(buffer);
      return buffer[0] >>> 0;
    }
  } catch (error) {
    /* fall through */
  }
  return Math.floor(Math.random() * 0x100000000) >>> 0;
}

export class Game2048 {
  /**
   * @param {number|null} [seed] explicit seed => fully deterministic game.
   */
  constructor(seed = null) {
    this.seed = null;
    this._rng = null;
    this.board = emptyGrid();
    this.tileIds = emptyGrid();
    this._nextTileId = 1;
    this.score = 0;
    this.moves = 0;
    this.won = false;
    this.over = false;
    this.reset(seed);
  }

  /** Start a new game.  A seed (re)seeds the PRNG; null keeps the stream. */
  reset(seed = null) {
    if (seed !== null && seed !== undefined) {
      this.seed = Number(seed) >>> 0;
      this._rng = mulberry32(this.seed);
    } else if (!this._rng) {
      this.seed = randomSeed();
      this._rng = mulberry32(this.seed);
    }
    this.board = emptyGrid();
    this.tileIds = emptyGrid();
    this._nextTileId = 1;
    this.score = 0;
    this.moves = 0;
    this.won = false;
    this.over = false;
    for (let i = 0; i < NUM_INITIAL_TILES; i += 1) this._spawnRandomTile();
    this.won = this.maxTile() >= WIN_TILE;
    this.over = this.isTerminal();
    return this;
  }

  maxTile() {
    let best = 0;
    for (const row of this.board) {
      for (const value of row) if (value > best) best = value;
    }
    return best;
  }

  emptyCells() {
    const cells = [];
    for (let r = 0; r < BOARD_SIZE; r += 1) {
      for (let c = 0; c < BOARD_SIZE; c += 1) {
        if (this.board[r][c] === 0) cells.push([r, c]);
      }
    }
    return cells;
  }

  isTerminal() {
    for (let r = 0; r < BOARD_SIZE; r += 1) {
      for (let c = 0; c < BOARD_SIZE; c += 1) {
        const value = this.board[r][c];
        if (value === 0) return false;
        if (c + 1 < BOARD_SIZE && this.board[r][c + 1] === value) return false;
        if (r + 1 < BOARD_SIZE && this.board[r + 1][c] === value) return false;
      }
    }
    return true;
  }

  /** Numeric action codes (0..3) that change the board, in canonical order. */
  legalActions() {
    const actions = [];
    for (let action = 0; action < 4; action += 1) {
      for (const line of LINES[action]) {
        const values = [];
        for (const [r, c] of line) values.push(this.board[r][c]);
        if (lineCanMove(values)) {
          actions.push(action);
          break;
        }
      }
    }
    return actions;
  }

  /** Plain snapshot mirroring GAME/game2048.py `Game2048.snapshot()`. */
  snapshot() {
    return {
      board: copyGrid(this.board),
      tile_ids: copyGrid(this.tileIds),
      score: this.score,
      moves: this.moves,
      won: this.won,
      over: this.over,
      max_tile: this.maxTile(),
      legal_actions: this.legalActions().map((action) => ACTION_NAMES[action]),
      next_tile_id: this._nextTileId,
      seed: this.seed,
    };
  }

  /** Place one random tile (2 with p=0.9, 4 with p=0.1) in a random empty cell. */
  _spawnRandomTile() {
    const empties = this.emptyCells();
    if (!empties.length) return null;
    const [row, col] = empties[Math.floor(this._rng() * empties.length)];
    const value = this._rng() < RANDOM_FOUR_PROB ? 4 : 2;
    const tileId = this._nextTileId;
    this._nextTileId += 1;
    this.board[row][col] = value;
    this.tileIds[row][col] = tileId;
    return { tile_id: tileId, value, row, col };
  }

  _noopOutcome(action) {
    return {
      action: ACTION_NAMES[action],
      moved: false,
      reward: 0,
      score: this.score,
      moves: this.moves,
      won: this.won,
      won_now: false,
      over: this.over,
      max_tile: this.maxTile(),
      new_tile: null,
      transitions: [],
      merges: [],
    };
  }

  /**
   * Apply one move.  Returns a JSON-friendly outcome identical in shape to
   * GAME/game2048.py `MoveOutcome.to_dict()`.
   */
  move(action) {
    const act = coerceAction(action);
    if (this.over) return this._noopOutcome(act);
    const prevWon = this.won;
    const result = slideWithTrace(this.board, this.tileIds, act, () => {
      const id = this._nextTileId;
      this._nextTileId += 1;
      return id;
    });
    if (gridEquals(result.grid, this.board)) {
      return this._noopOutcome(act);
    }
    this.board = result.grid;
    this.tileIds = result.ids;
    this.score += result.reward;
    this.moves += 1;
    const newTile = this._spawnRandomTile();
    const maxTile = this.maxTile();
    this.won = this.won || maxTile >= WIN_TILE;
    const wonNow = this.won && !prevWon;
    this.over = this.isTerminal();
    return {
      action: ACTION_NAMES[act],
      moved: true,
      reward: result.reward,
      score: this.score,
      moves: this.moves,
      won: this.won,
      won_now: wonNow,
      over: this.over,
      max_tile: maxTile,
      new_tile: newTile,
      transitions: result.transitions,
      merges: result.merges,
    };
  }
}
