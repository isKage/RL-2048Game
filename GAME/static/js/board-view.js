/**
 * BoardView — DOM tile layer + motion staging for the 2048 board.
 *
 * The server commits every move synchronously and returns per-tile transitions:
 *   transitions: [{tile_id, value, from, to, merged, moved, merge_id}]
 *   merges:      [{tile_id, value, row, col, source_ids}]
 *   new_tile:    {tile_id, value, row, col}
 * The view mirrors that state immediately (so rapid input / auto mode never
 * stalls) and stages the visual choreography: existing tiles slide via CSS
 * transitions; merged source tiles become fading ghosts; merged results pop in
 * with an elastic keyframe; the new tile fades/scales in; a soft particle burst
 * fires in the FX canvas.  Starting another move early simply snaps any pending
 * animation to its final state (flushPending), keeping everything consistent.
 */
const MAX_TIER = 4096;

function tierForValue(value) {
  const numeric = Number(value) || 0;
  return numeric >= MAX_TIER ? MAX_TIER : numeric;
}

function digitsForValue(value) {
  return Math.min(6, String(value).length);
}

export class BoardView {
  constructor({ playfield, cellsEl, tilesEl, fx = null }) {
    this.playfield = playfield;
    this.cellsEl = cellsEl;
    this.tilesEl = tilesEl;
    this.fx = fx;
    this.tileEls = new Map();
    this.ghosts = [];
    this.timers = new Set();
    this.reducedMotion = false;
    this.effectsEnabled = true;
    this.cell = 0;
    this.gap = 0;
    this.step = 0;
    this.timings = this._readTimings();
    this._nudgeTimer = null;
    this._buildCells();
    this._resizeObserver = new ResizeObserver(() => this.layout());
    this._resizeObserver.observe(this.playfield);
    this.layout();
  }

  _readTimings() {
    const styles = getComputedStyle(document.documentElement);
    const read = (name, fallback) => {
      const raw = parseFloat(styles.getPropertyValue(name));
      return Number.isFinite(raw) && raw > 0 ? raw : fallback;
    };
    return {
      slide: read("--slide-ms", 140),
      merge: read("--merge-ms", 190),
      newTile: read("--new-ms", 125),
    };
  }

  _buildCells() {
    const fragment = document.createDocumentFragment();
    for (let index = 0; index < 16; index += 1) {
      const cell = document.createElement("div");
      cell.className = "cell";
      fragment.appendChild(cell);
    }
    this.cellsEl.replaceChildren(fragment);
  }

  /** Recompute tile geometry (px) from the playfield width; CSS vars drive layout. */
  layout() {
    const width = this.playfield.clientWidth;
    if (!width) return;
    const gap = Math.max(6, Math.min(14, Math.round(width * 0.027)));
    const cell = (width - gap * 3) / 4;
    this.cell = cell;
    this.gap = gap;
    this.step = cell + gap;
    this.playfield.style.setProperty("--gap", `${gap}px`);
    this.playfield.style.setProperty("--cell", `${cell}px`);
    this.playfield.style.setProperty("--step", `${cell + gap}px`);
    this.playfield.style.setProperty("--tile-radius", `${Math.round(cell * 0.19)}px`);
  }

  /* ----------------------------- timer helpers ---------------------------- */

  _schedule(ms, callback) {
    const id = window.setTimeout(() => {
      this.timers.delete(id);
      callback();
    }, Math.max(0, ms));
    this.timers.add(id);
    return id;
  }

  _clearTimers() {
    for (const id of this.timers) window.clearTimeout(id);
    this.timers.clear();
  }

  _removeGhost(el) {
    el.remove();
    this.ghosts = this.ghosts.filter((ghost) => ghost !== el);
  }

  /** Snap every pending slide/pop/particle to its final state. */
  flushPending() {
    this._clearTimers();
    for (const ghost of this.ghosts) ghost.remove();
    this.ghosts = [];
    for (const tile of this.tileEls.values()) {
      tile.el.classList.remove("tile--ghost", "tile--merged", "tile--new", "tile--glow", "tile--spawn");
      tile.el.style.removeProperty("--spawn-index");
    }
    if (this._nudgeTimer) {
      window.clearTimeout(this._nudgeTimer);
      this._nudgeTimer = null;
    }
    this.playfield.classList.remove("is-nudge-left", "is-nudge-right", "is-nudge-up", "is-nudge-down");
  }

  /* ------------------------------ tile DOM -------------------------------- */

  _createTile({ tileId, value, row, col, spawnIndex = null }) {
    const el = document.createElement("div");
    el.className = "tile";
    el.dataset.id = String(tileId);
    el.dataset.tier = String(tierForValue(value));
    el.dataset.len = String(digitsForValue(value));
    if (value >= 2048) el.dataset.special = "true";
    el.style.setProperty("--row", String(row));
    el.style.setProperty("--col", String(col));

    const halo = document.createElement("div");
    halo.className = "tile-halo";
    const face = document.createElement("div");
    face.className = "tile-face";
    const label = document.createElement("span");
    label.className = "tile-value";
    label.textContent = String(value);
    face.appendChild(label);
    el.append(halo, face);

    if (spawnIndex !== null) {
      el.classList.add("tile--spawn");
      el.style.setProperty("--spawn-index", String(spawnIndex));
    }
    this.tilesEl.appendChild(el);
    const entry = { el, face, value, row, col };
    this.tileEls.set(tileId, entry);
    return entry;
  }

  _setPos(entry, row, col) {
    entry.row = row;
    entry.col = col;
    entry.el.style.setProperty("--row", String(row));
    entry.el.style.setProperty("--col", String(col));
  }

  _glowColor(el) {
    try {
      const value = getComputedStyle(el).getPropertyValue("--tile-glow").trim();
      if (value) return value;
    } catch (error) {
      /* fall through to default */
    }
    return "rgba(200, 190, 255, 0.95)";
  }

  /** Viewport-space centre of a cell (for the FX canvas). */
  cellCenter(row, col) {
    const rect = this.playfield.getBoundingClientRect();
    if (!rect.width || !this.cell) return null;
    return {
      x: rect.left + col * this.step + this.cell / 2,
      y: rect.top + row * this.step + this.cell / 2,
    };
  }

  /* ------------------------------ public API ------------------------------ */

  /** Rebuild the board from a server snapshot (initial load, new game, resync). */
  syncSnapshot(snapshot, { spawn = false } = {}) {
    this.flushPending();
    for (const tile of this.tileEls.values()) tile.el.remove();
    this.tileEls.clear();
    const board = (snapshot && snapshot.board) || [];
    const ids = (snapshot && snapshot.tile_ids) || [];
    let spawnIndex = 0;
    for (let row = 0; row < 4; row += 1) {
      for (let col = 0; col < 4; col += 1) {
        const value = Number(board[row] && board[row][col] ? board[row][col] : 0);
        if (!value) continue;
        const rawId = Number(ids[row] && ids[row][col] ? ids[row][col] : 0);
        const tileId = rawId || -(row * 4 + col + 1);
        this._createTile({
          tileId,
          value,
          row,
          col,
          spawnIndex: spawn ? spawnIndex : null,
        });
        if (spawn) spawnIndex += 1;
      }
    }
  }

  /**
   * Stage a move from the server outcome.  DOM state is committed immediately;
   * visual choreography runs as CSS animations / short timers.
   */
  applyOutcome(outcome, snapshot) {
    if (!outcome) return;
    this.flushPending();
    if (!outcome.moved) return;
    if (this.reducedMotion) {
      this.syncSnapshot(snapshot);
      return;
    }
    const slideMs = this.timings.slide;
    const effects = this.effectsEnabled && this.fx;

    // 1. Slide existing tiles; tiles that merge become fading ghosts at the target.
    for (const transition of outcome.transitions || []) {
      const tile = this.tileEls.get(transition.tile_id);
      if (!tile) continue;
      const target = transition.to || [tile.row, tile.col];
      this._setPos(tile, target[0], target[1]);
      if (transition.merged) {
        this.tileEls.delete(transition.tile_id);
        tile.el.classList.add("tile--ghost");
        this.ghosts.push(tile.el);
        const ghostEl = tile.el;
        this._schedule(slideMs + 130, () => this._removeGhost(ghostEl));
      }
    }

    // 2. Merged tiles pop in after the slide (elastic) + subtle halo / particles.
    for (const merge of outcome.merges || []) {
      const entry = this._createTile({
        tileId: merge.tile_id,
        value: merge.value,
        row: merge.row,
        col: merge.col,
      });
      entry.el.classList.add("tile--merged");
      if (effects) entry.el.classList.add("tile--glow");
      if (effects) {
        const { row, col, value } = merge;
        const targetEl = entry.el;
        this._schedule(slideMs + 20, () => {
          const position = this.cellCenter(row, col);
          if (!position) return;
          this.fx.burst(position.x, position.y, {
            color: this._glowColor(targetEl),
            count: 7,
            power: 0.95,
            special: value >= 2048,
          });
        });
      }
    }

    // 3. New random tile fades/scales in after the slide.
    if (outcome.new_tile) {
      const spawned = outcome.new_tile;
      const entry = this._createTile({
        tileId: spawned.tile_id,
        value: spawned.value,
        row: spawned.row,
        col: spawned.col,
      });
      entry.el.classList.add("tile--new");
    }
  }

  /** How long a manual move should hold the input lock (ms). */
  manualLockMs() {
    return this.reducedMotion ? 0 : this.timings.slide + 60;
  }

  /** Subtle directional shake when a move does not change the board. */
  nudge(direction) {
    if (this.reducedMotion) return;
    const all = ["is-nudge-left", "is-nudge-right", "is-nudge-up", "is-nudge-down"];
    this.playfield.classList.remove(...all);
    void this.playfield.offsetWidth;
    const cls = `is-nudge-${direction}`;
    this.playfield.classList.add(cls);
    if (this._nudgeTimer) window.clearTimeout(this._nudgeTimer);
    this._nudgeTimer = window.setTimeout(() => {
      this.playfield.classList.remove(cls);
      this._nudgeTimer = null;
    }, 220);
  }

  setReducedMotion(reduced) {
    this.reducedMotion = Boolean(reduced);
    if (this.reducedMotion) this.flushPending();
  }

  setEffectsEnabled(enabled) {
    this.effectsEnabled = Boolean(enabled);
  }
}
