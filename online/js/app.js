/**
 * 2048 · RL Playground — frontend application.
 *
 * Owns UI state and orchestrates: manual + auto play modes, the RL model
 * selector, speed slider, score/best rolling, win/game-over overlays, keyboard
 * + swipe input, theme toggle, performance mode, reduced-motion handling and
 * screen-reader announcements.  This GitHub Pages build runs the same game
 * rules and the TD-Afterstate n-tuple policy locally in the browser (see
 * engine.js / policy.js); the API layer below keeps the original payload shapes.
 */
import { GameApi, ApiError } from "./api.js";
import { AmbientScene, FxLayer } from "./ambient.js";
import { BoardView } from "./board-view.js";

const STORAGE = {
  best: "rl2048.best",
  theme: "rl2048.theme",
  perf: "rl2048.perf",
  speed: "rl2048.speed",
};

const DIRECTION_LABEL = { up: "上", right: "右", down: "下", left: "左" };
const KEY_TO_ACTION = {
  ArrowUp: "up", ArrowRight: "right", ArrowDown: "down", ArrowLeft: "left",
  w: "up", d: "right", s: "down", a: "left",
  W: "up", D: "right", S: "down", A: "left",
};
const OVERLAY_KINDS = new Set(["win", "over"]);

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const sleep = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms));
const intFormatter = new Intl.NumberFormat("en-US");

function formatInt(value) {
  return intFormatter.format(Math.max(0, Math.round(Number(value) || 0)));
}

function formatCompact(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "";
  if (numeric >= 1e6) return `${(numeric / 1e6).toFixed(numeric >= 1e7 ? 0 : 1).replace(/\.0$/, "")}M`;
  if (numeric >= 1e3) return `${(numeric / 1e3).toFixed(numeric >= 1e5 ? 0 : 1).replace(/\.0$/, "")}k`;
  return String(Math.round(numeric));
}

function formatGames(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "";
  return `${formatCompact(Number(value))} 局`;
}

function formatPercent(rate) {
  if (rate === null || rate === undefined || !Number.isFinite(Number(rate))) return "";
  // Two decimals keep the UI consistent with the paper/report tables
  // (e.g. Q-Learning 51.50%, TD-State 96.20%, TD-Afterstate 92.30%).
  return `${(Number(rate) * 100).toFixed(2)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function modelGlyphInfo(model) {
  const haystack = `${model.id || ""} ${model.algorithm || ""} ${model.name || ""}`.toLowerCase();
  if (haystack.includes("afterstate")) return { kind: "a", letter: "A" };
  if (haystack.includes("state")) return { kind: "s", letter: "S" };
  if (haystack.includes("q")) return { kind: "q", letter: "Q" };
  const name = String(model.name || model.id || "M").trim();
  return { kind: "m", letter: (name.charAt(0) || "M").toUpperCase() };
}

const UNGROUPED_MODEL_GROUP = "其他模型";

/** A provider may flag a registered checkpoint as unavailable (missing / load failure).
 *  Providers that do not send the optional `available` field are treated as available. */
function modelIsAvailable(model) {
  return !model || model.available !== false;
}

function modelUnavailableReason(model) {
  const raw = model ? model.error : "";
  const text = typeof raw === "string" ? raw.trim() : "";
  return text || "检查点缺失或加载失败";
}

class Game2048App {
  constructor() {
    this.api = new GameApi("");
    this.root = document.documentElement;
    this._cacheElements();

    // --- user preferences (resolved before first paint by the inline head script) ---
    this._motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    this._darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
    this.reducedMotion = this._motionQuery.matches;
    this.theme = this.root.dataset.theme === "dark" ? "dark" : "light";
    this.perfMode = this.root.dataset.perf === "true";
    this.effectsEnabled = !this.reducedMotion && !this.perfMode;
    this.speed = this._loadSpeed();
    this.best = this._loadBest();

    // --- runtime state ---
    this.state = null;
    this.mode = "manual";
    this.models = [];
    this.modelsAvailable = false;
    this.modelsLoaded = false;
    this.modelsLoading = false;
    this.modelsError = null;
    this.modelsWarning = null;
    this.selectedModelId = null;
    this._modelsPromise = null;
    this.autoRunning = false;
    this.autoPaused = false;
    this.autoLoopActive = 0;
    this.autoToken = 0;
    this.autoInFlight = null;
    this._autoSleepCancel = null;
    this._autoError = null;
    this.busy = false;
    this.queuedAction = null;
    this.manualInFlight = null;
    this.epoch = 0;
    this.overlayOpen = null;
    this._overlayTimer = null;
    this._overlayHideTimer = null;
    this._focusBeforeOverlay = null;
    this._winAcknowledged = false;
    this._newGameBusy = false;
    this._modelSelecting = false;
    this._refreshingModels = false;
    this._numberRafs = new WeakMap();
    this._toastTimer = null;
    this._toastHideTimer = null;
    this._deltaTimer = null;
    this._recordTimer = null;

    // --- visual layers ---
    this.ambient = new AmbientScene(this.el.ambientCanvas, {
      enabled: !this.perfMode,
      reducedMotion: this.reducedMotion,
    });
    this.fx = new FxLayer(this.el.fxCanvas, { enabled: this.effectsEnabled });
    this.board = new BoardView({
      playfield: this.el.playfield,
      cellsEl: this.el.cells,
      tilesEl: this.el.tiles,
      fx: this.fx,
    });
    this.board.setReducedMotion(this.reducedMotion);
    this.board.setEffectsEnabled(this.effectsEnabled);

    // --- initial chrome + events + data ---
    this._syncTabs();
    this._applyThemeUI();
    this._applyPerfUI();
    this._applySpeedUI();
    this._updateModeChip();
    this._syncAutoRunningUI();
    this._bindEvents();
    this._init().catch((error) => {
      console.warn("[2048] initialisation failed:", error);
      this._handleFatal(error);
    });
  }

  /* ====================================================================== */
  /*  DOM references                                                         */
  /* ====================================================================== */

  _cacheElements() {
    const byId = (id) => document.getElementById(id);
    this.el = {
      app: byId("app"),
      themeToggle: byId("theme-toggle"),
      perfToggle: byId("perf-toggle"),
      scoreCard: byId("score-card"),
      score: byId("score-value"),
      scoreDelta: byId("score-delta"),
      bestCard: byId("best-card"),
      best: byId("best-value"),
      movesCard: byId("moves-card"),
      moves: byId("moves-value"),
      playfield: byId("playfield"),
      cells: byId("cells"),
      tiles: byId("tiles"),
      overlay: byId("overlay"),
      overlayIcon: byId("overlay-icon"),
      overlayEyebrow: byId("overlay-eyebrow"),
      overlayTitle: byId("overlay-title"),
      overlayDesc: byId("overlay-desc"),
      overlayPrimary: byId("overlay-primary"),
      overlaySecondary: byId("overlay-secondary"),
      goalStrip: byId("goal-strip"),
      goalLabel: byId("goal-label"),
      goalBar: byId("goal-bar"),
      goalFill: byId("goal-fill"),
      maxTile: byId("max-tile-value"),
      modeSwitch: byId("mode-switch"),
      tabManual: byId("tab-manual"),
      tabAuto: byId("tab-auto"),
      autoBadge: byId("auto-badge"),
      panelManual: byId("panel-manual"),
      panelAuto: byId("panel-auto"),
      modeChipText: byId("mode-chip-text"),
      refreshModels: byId("refresh-models"),
      modelArea: byId("model-area"),
      autoControls: byId("auto-controls"),
      speedReadout: byId("speed-readout"),
      speedSlider: byId("speed-slider"),
      autoStatus: byId("auto-status"),
      autoStatusText: byId("auto-status-text"),
      autoStepCount: byId("auto-step-count"),
      autoPauseBtn: byId("auto-pause-btn"),
      autoPauseLabel: byId("auto-pause-label"),
      newGameBtn: byId("new-game-btn"),
      toast: byId("toast"),
      liveRegion: byId("live-region"),
      ambientCanvas: byId("ambient-canvas"),
      fxCanvas: byId("fx-canvas"),
    };
  }

  /* ====================================================================== */
  /*  Preferences & persistence                                              */
  /* ====================================================================== */

  _loadBest() {
    try {
      const raw = Number(window.localStorage.getItem(STORAGE.best));
      return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 0;
    } catch (error) {
      return 0;
    }
  }

  _saveBest(value) {
    try {
      window.localStorage.setItem(STORAGE.best, String(Math.floor(value)));
    } catch (error) {
      /* storage unavailable: best score stays in-memory */
    }
  }

  _loadSpeed() {
    try {
      const raw = Number(window.localStorage.getItem(STORAGE.speed));
      if (window.localStorage.getItem(STORAGE.speed) !== null && Number.isFinite(raw)) {
        return clamp(raw, 0, 100);
      }
    } catch (error) {
      /* ignore */
    }
    return 50;
  }

  _speedInfo(value = this.speed) {
    const slider = clamp(Number(value) || 0, 0, 100);
    const multiplier = 0.5 * Math.pow(2, (slider / 100) * 4); // 0.5x ... 8x
    const interval = Math.round(400 / multiplier); // 800ms ... 50ms
    return { slider, multiplier, interval };
  }

  _intervalMs() {
    return this._speedInfo().interval;
  }

  /* ====================================================================== */
  /*  Init                                                                   */
  /* ====================================================================== */

  async _init() {
    this._modelsPromise = this.api.getModels();
    this._modelsPromise.catch(() => {});
    let state;
    try {
      state = await this.api.getState();
    } catch (error) {
      this._handleFatal(error);
      this.modelsLoaded = true;
      this.modelsError = "游戏初始化失败";
      this._renderModels();
      this._refreshAutoControls();
      return;
    }
    this._resetFromSnapshot(state, { spawn: true });
    await this._ensureModels();
    this._refreshAutoControls();
    this._refreshAutoStatusDefault();
  }

  /* ====================================================================== */
  /*  State helpers                                                          */
  /* ====================================================================== */

  _normalizeSnapshot(snapshot) {
    const raw = snapshot || {};
    return {
      board: raw.board,
      tileIds: raw.tile_ids,
      score: Number(raw.score) || 0,
      moves: Number(raw.moves) || 0,
      won: Boolean(raw.won),
      over: Boolean(raw.over),
      maxTile: Number(raw.max_tile) || 0,
      legalActions: Array.isArray(raw.legal_actions) ? raw.legal_actions : [],
      gameId: raw.game_id === undefined ? 0 : Number(raw.game_id),
      seed: raw.seed === undefined ? null : raw.seed,
    };
  }

  _selectedModel() {
    return this.models.find((model) => model.id === this.selectedModelId) || null;
  }

  _countText() {
    return this.state ? `${formatInt(this.state.moves)} 步` : "";
  }

  _displayedNumber(el) {
    if (!el) return 0;
    const raw = Number(String(el.textContent || "").replace(/,/g, ""));
    return Number.isFinite(raw) ? raw : 0;
  }

  _setNumberImmediate(el, value) {
    if (!el) return;
    const raf = this._numberRafs.get(el);
    if (raf) {
      cancelAnimationFrame(raf);
      this._numberRafs.delete(el);
    }
    el.textContent = formatInt(value);
  }

  /* Roll a numeric element from its CURRENTLY DISPLAYED value to the target.
     Starting from what is on screen (not the previous target) keeps the number
     monotonic under fast auto-play where updates arrive faster than the roll. */
  _rollNumber(el, to, { duration = 420 } = {}) {
    if (!el) return;
    const from = this._displayedNumber(el);
    if (this.reducedMotion || from === to || duration <= 0) {
      this._setNumberImmediate(el, to);
      return;
    }
    const existing = this._numberRafs.get(el);
    if (existing) cancelAnimationFrame(existing);
    const started = performance.now();
    const tick = (now) => {
      const t = Math.min(1, (now - started) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = formatInt(from + (to - from) * eased);
      if (t < 1) {
        this._numberRafs.set(el, requestAnimationFrame(tick));
      } else {
        this._numberRafs.delete(el);
        el.textContent = formatInt(to);
      }
    };
    this._numberRafs.set(el, requestAnimationFrame(tick));
  }

  _updateGoal() {
    const maxTile = this.state ? this.state.maxTile : 0;
    const logValue = maxTile > 0 ? Math.log2(maxTile) : 0;
    const progress = clamp((logValue - 1) / 10, 0, 1); // 2 -> 0%, 2048 -> 100%
    const percent = Math.round(progress * 100);
    const complete = maxTile >= 2048;
    this.el.goalFill.style.setProperty("--goal", `${(progress * 100).toFixed(1)}%`);
    this.el.goalBar.setAttribute("aria-valuenow", String(percent));
    this.el.goalStrip.classList.toggle("is-complete", complete);
    this.el.maxTile.textContent = formatInt(maxTile);
    this.el.goalLabel.innerHTML = complete
      ? "目标 <strong>2048</strong> 已达成"
      : "目标 <strong>2048</strong>";
  }

  _bump(card, duration = 360) {
    if (!card || this.reducedMotion) return;
    card.classList.remove("is-bumping");
    void card.offsetWidth;
    card.classList.add("is-bumping");
    window.clearTimeout(card._bumpTimer);
    card._bumpTimer = window.setTimeout(() => card.classList.remove("is-bumping"), duration + 90);
  }

  _showDelta(amount) {
    if (!amount || this.reducedMotion) return;
    const el = this.el.scoreDelta;
    el.textContent = `+${formatInt(amount)}`;
    el.classList.remove("is-floating");
    void el.offsetWidth;
    el.classList.add("is-floating");
    window.clearTimeout(this._deltaTimer);
    this._deltaTimer = window.setTimeout(() => el.classList.remove("is-floating"), 960);
  }

  _flashRecord() {
    if (!this.el.bestCard || this.reducedMotion) return;
    const card = this.el.bestCard;
    card.classList.remove("is-record");
    void card.offsetWidth;
    card.classList.add("is-record");
    window.clearTimeout(this._recordTimer);
    this._recordTimer = window.setTimeout(() => card.classList.remove("is-record"), 1250);
  }

  /* ====================================================================== */
  /*  Reset / initial sync                                                   */
  /* ====================================================================== */

  _resetFromSnapshot(snapshot, { spawn = false } = {}) {
    this._cancelOverlayTimer();
    this._closeOverlay({ immediate: true, restoreFocus: false });
    this.epoch += 1;
    this.queuedAction = null;
    this.busy = false;
    this._autoError = null;
    this.autoPaused = false;
    this.state = this._normalizeSnapshot(snapshot);
    this._winAcknowledged = Boolean(this.state.won);
    if (this.state.score > this.best) {
      this.best = this.state.score;
      this._saveBest(this.best);
    }
    this._setNumberImmediate(this.el.score, this.state.score);
    this._setNumberImmediate(this.el.best, this.best);
    this._setNumberImmediate(this.el.moves, this.state.moves);
    this.el.scoreDelta.classList.remove("is-floating");
    this.el.scoreDelta.textContent = "";
    this.board.syncSnapshot(snapshot, { spawn });
    this._updateGoal();
    this._refreshAutoStatusDefault();
    this._syncAutoRunningUI();
    if (this.state.over) {
      this._scheduleOverlay("over", this.reducedMotion ? 0 : 240);
    }
  }

  /* ====================================================================== */
  /*  Move handling                                                          */
  /* ====================================================================== */

  async _applyMoveResponse(data, { source = "manual" } = {}) {
    if (!this.state || !data) return false;
    const raw = data.snapshot || data;
    const outcome = data.outcome || null;
    const gameId = raw.game_id === undefined ? undefined : Number(raw.game_id);
    if (gameId !== undefined && gameId !== this.state.gameId) return false;
    const nextMoves = Number(raw.moves) || 0;
    const nextScore = Number(raw.score) || 0;
    if (nextMoves < this.state.moves) return false; // stale response, never regress
    if (nextMoves === this.state.moves && !(outcome && outcome.moved)) {
      // No-op move (illegal direction or finished game): state identical.
      if (outcome && outcome.action && !this.state.over) this.board.nudge(outcome.action);
      this._announceOutcome(outcome);
      return false;
    }
    const prevScore = this.state.score;
    const prevBest = this.best;
    const prevMoves = this.state.moves;
    if (outcome && outcome.moved) {
      this.board.applyOutcome(outcome, raw);
    } else if (outcome && outcome.action) {
      this.board.nudge(outcome.action);
    }
    this.state = this._normalizeSnapshot(raw);
    if (this.state.over) this.autoPaused = false; // a terminal board can never stay paused
    this._rollNumber(this.el.score, this.state.score, { duration: 420 });
    if (this.state.score > prevScore) {
      this._bump(this.el.scoreCard);
      this._showDelta(this.state.score - prevScore);
    }
    if (this.state.score > this.best) {
      this.best = this.state.score;
      this._saveBest(this.best);
    }
    this._rollNumber(this.el.best, this.best, { duration: 500 });
    if (this.best > prevBest && prevBest > 0) this._flashRecord();
    if (this.state.moves !== prevMoves) {
      this._setNumberImmediate(this.el.moves, this.state.moves);
      this._bump(this.el.movesCard, 300);
    }
    this._updateGoal();
    this._announceOutcome(outcome);
    if (outcome && outcome.won_now && !this._winAcknowledged) {
      this._winAcknowledged = true;
      this._scheduleOverlay("win", this.reducedMotion ? 0 : 300);
    } else if (this.state.over) {
      this._scheduleOverlay("over", this.reducedMotion ? 0 : 360);
    }
    this._refreshAutoStatusDefault();
    this._syncAutoRunningUI();
    return true;
  }

  async _manualMove(action) {
    if (!this.state || !action) return;
    if (this.overlayOpen || this.state.over) {
      if (this.state.over && !this.overlayOpen) this._showOverlay("over");
      return;
    }
    if (this.mode !== "manual") return;
    if (this.busy) {
      this.queuedAction = action;
      return;
    }
    this.busy = true;
    const epoch = this.epoch;
    const started = performance.now();
    let lockMs = this.reducedMotion ? 0 : 45;
    let promise;
    promise = (async () => {
      try {
        const data = await this.api.move(action);
        if (epoch !== this.epoch) return;
        lockMs = data.changed
          ? this.board.manualLockMs()
          : (this.reducedMotion ? 0 : 45);
        await this._applyMoveResponse(data, { source: "manual" });
      } catch (error) {
        if (epoch === this.epoch) this._handleError(error, "移动失败");
      } finally {
        const elapsed = performance.now() - started;
        const wait = Math.max(0, lockMs - elapsed);
        if (wait > 0) await sleep(wait);
        this.busy = false;
        if (this.manualInFlight === promise) this.manualInFlight = null;
        if (epoch === this.epoch) {
          const next = this.queuedAction;
          this.queuedAction = null;
          if (next && this.mode === "manual" && !this.state.over && !this.overlayOpen) {
            this._manualMove(next);
          }
        }
      }
    })();
    this.manualInFlight = promise;
    await promise;
  }

  async _newGame() {
    if (this._newGameBusy) return;
    this._newGameBusy = true;
    this._stopAuto();
    this._cancelOverlayTimer();
    this.queuedAction = null;
    this.epoch += 1;
    try {
      await this._settleRequests();
      const snapshot = await this.api.newGame();
      this._resetFromSnapshot(snapshot, { spawn: true });
      this.el.playfield.focus({ preventScroll: true });
      if (this.mode === "auto" && this.modelsAvailable && this.selectedModelId && !this.state.over) {
        this._autoError = null;
        this._setAutoStatus("running", `自动对弈中 · ${this._selectedModel()?.name || this.selectedModelId}`, this._countText());
        this._startAuto({ initialDelay: 220 });
        this._syncAutoRunningUI();
      }
    } catch (error) {
      this._handleError(error, "无法开始新游戏");
    } finally {
      this._newGameBusy = false;
    }
  }

  async _settleRequests() {
    const pending = [this.manualInFlight, this.autoInFlight].filter(Boolean);
    if (pending.length) await Promise.allSettled(pending);
  }

  /* ====================================================================== */
  /*  Auto play                                                              */
  /* ====================================================================== */

  _autoSleep(ms) {
    return new Promise((resolve) => {
      const timer = window.setTimeout(() => {
        this._autoSleepCancel = null;
        resolve();
      }, Math.max(0, ms));
      this._autoSleepCancel = () => {
        window.clearTimeout(timer);
        this._autoSleepCancel = null;
        resolve();
      };
    });
  }

  _wakeAutoSleep() {
    const cancel = this._autoSleepCancel;
    if (cancel) cancel();
  }

  _startAuto({ initialDelay = 0 } = {}) {
    this._stopAuto();
    if (this.mode !== "auto" || !this.modelsAvailable || !this.selectedModelId) {
      this._syncAutoRunningUI();
      return;
    }
    if (this.state && this.state.over) { this._syncAutoRunningUI(); return; }
    if (this.overlayOpen) { this._syncAutoRunningUI(); return; }
    const token = this.autoToken + 1;
    this.autoToken = token;
    this.autoRunning = true;
    this._syncAutoRunningUI();
    this._autoLoop(token, initialDelay);
  }

  _stopAuto() {
    this.autoToken += 1;
    this.autoRunning = false;
    this.autoPaused = false;
    this._wakeAutoSleep();
    this._syncAutoRunningUI();
  }

  /* User-controlled Pause/Resume.  Pausing invalidates the loop token (so a
     sleeping loop wakes up and exits, and a late in-flight response is applied
     but can never schedule another step); resuming starts exactly one fresh
     loop from the same board/score/model without reloading anything. */
  _pauseAuto() {
    if (this.mode !== "auto" || !this.autoRunning || this.autoPaused) return;
    if (!this.state || this.state.over || this.overlayOpen) return;
    this.autoToken += 1;
    this.autoRunning = false;
    this._wakeAutoSleep();
    this.autoPaused = true;
    this._setAutoStatus("paused", "自动对弈已暂停", this._countText());
    this._syncAutoRunningUI();
    this._announce("自动对弈已暂停");
  }

  _resumeAuto() {
    if (!this.autoPaused) return;
    if (this.mode !== "auto" || !this.modelsAvailable || !this.selectedModelId
      || !this.state || this.state.over || this.overlayOpen) {
      this._stopAuto();
      this._refreshAutoStatusDefault();
      return;
    }
    const modelName = this._selectedModel()?.name || this.selectedModelId;
    this._autoError = null;
    this._setAutoStatus("running", `自动对弈中 · ${modelName}`, this._countText());
    this._startAuto({ initialDelay: 0 }); // clears autoPaused and starts exactly one loop
    this._syncAutoRunningUI();
    this._announce("继续自动对弈");
  }

  _toggleAutoPause() {
    if (this.autoPaused) this._resumeAuto();
    else this._pauseAuto();
  }

  async _autoLoop(token, initialDelay = 0) {
    this.autoLoopActive += 1;
    try {
      if (initialDelay > 0) await this._autoSleep(initialDelay);
      while (token === this.autoToken && this.mode === "auto" && !this.overlayOpen && this.state && !this.state.over) {
        if (!this.modelsAvailable || !this.selectedModelId) break;
        if (this.manualInFlight) {
          await Promise.allSettled([this.manualInFlight]);
          if (token !== this.autoToken) return;
        }
        const epoch = this.epoch;
        const started = performance.now();
        let data = null;
        let request = null;
        try {
          request = this.api.autoStep();
          this.autoInFlight = request;
          data = await request;
        } catch (error) {
          if (token !== this.autoToken) return;
          this.autoRunning = false;
          this.autoPaused = false;
          this._syncAutoRunningUI();
          if (error instanceof ApiError && error.code === "game_over") {
            const snap = error.payload && error.payload.snapshot;
            if (snap && this.state && Number(snap.game_id) === this.state.gameId) {
              this._resetFromSnapshot(snap, { spawn: false });
            } else {
              this._scheduleOverlay("over", this.reducedMotion ? 0 : 120);
            }
            this._setAutoStatus("over", "对局结束，可开始新游戏", this._countText());
            return;
          }
          const message = (error && error.message) || "自动落子失败";
          this._autoError = message;
          this._setAutoStatus("error", `自动落子失败：${message}`);
          this._toast(`自动对弈已停止：${message}`, 3600);
          return;
        } finally {
          if (this.autoInFlight === request) this.autoInFlight = null;
        }
        if (!data) return;
        if (epoch !== this.epoch) return;
        if (data.game_id !== undefined && this.state && Number(data.game_id) !== this.state.gameId) return;
        if (Number(data.moves) < (this.state ? this.state.moves : 0)) return;
        if (token !== this.autoToken) {
          // The loop was stopped/switched while this step was in flight; still
          // apply the committed server move so the UI never lags behind.
          if (Number(data.moves) > (this.state ? this.state.moves : -1)) {
            await this._applyMoveResponse(data, { source: "auto" });
          }
          return;
        }
        await this._applyMoveResponse(data, { source: "auto" });
        if (token !== this.autoToken || epoch !== this.epoch) return;
        if (this.overlayOpen === "win" || (data.won_now && !this.state.over)) {
          this.autoRunning = false;
          this._setAutoStatus("waiting", "已达成 2048，继续后恢复自动对弈", this._countText());
          this._syncAutoRunningUI();
          return;
        }
        if (this.state.over) {
          this.autoRunning = false;
          this._setAutoStatus("over", "对局结束，可开始新游戏", this._countText());
          this._syncAutoRunningUI();
          return;
        }
        const modelName = this._selectedModel()?.name || this.selectedModelId;
        this._setAutoStatus("running", `自动对弈中 · ${modelName}`, this._countText());
        const interval = this._intervalMs();
        const elapsed = performance.now() - started;
        const wait = Math.max(16, interval - elapsed);
        if (token === this.autoToken) await this._autoSleep(wait);
      }
    } finally {
      this.autoLoopActive = Math.max(0, this.autoLoopActive - 1);
      if (token === this.autoToken) {
        this.autoRunning = false;
        this._syncAutoRunningUI();
      }
    }
  }

  async setMode(mode) {
    if (mode !== "manual" && mode !== "auto") return;
    if (this.mode === mode) return;
    this.mode = mode;
    this.el.app.dataset.mode = mode;
    this.queuedAction = null;
    this._syncTabs();
    this._updateModeChip();
    if (mode === "manual") {
      this._stopAuto();
      this._refreshAutoStatusDefault();
      this._syncAutoRunningUI();
      return;
    }
    this._autoError = null;
    this._renderModels();
    this._refreshAutoControls();
    this._refreshAutoStatusDefault();
    await this._ensureModels();
    if (this.mode !== "auto") return;
    this._refreshAutoControls();
    this._renderModels();
    if (!this.modelsAvailable || !this.selectedModelId) {
      this._refreshAutoStatusDefault();
      this._syncAutoRunningUI();
      return;
    }
    if (this.state && this.state.over) {
      this._setAutoStatus("over", "对局结束，可开始新游戏", this._countText());
      this._syncAutoRunningUI();
      return;
    }
    if (this.overlayOpen === "win") {
      this._setAutoStatus("waiting", "已达成 2048，继续后恢复自动对弈", this._countText());
      this._syncAutoRunningUI();
      return;
    }
    if (this.overlayOpen === "over") {
      this._setAutoStatus("over", "对局结束，可开始新游戏", this._countText());
      this._syncAutoRunningUI();
      return;
    }
    this._setAutoStatus("running", `自动对弈中 · ${this._selectedModel()?.name || this.selectedModelId}`, this._countText());
    this._startAuto({ initialDelay: 140 });
    this._syncAutoRunningUI();
  }

  /* ====================================================================== */
  /*  Models                                                                 */
  /* ====================================================================== */

  _handleModelsFailure(error) {
    this.modelsLoading = false;
    this.modelsLoaded = true;
    this.modelsAvailable = false;
    this.models = [];
    this.selectedModelId = null;
    this.modelsError = (error && error.message) || "模型列表加载失败";
    this.modelsWarning = null;
    this.autoPaused = false;
    this._renderModels();
    this._refreshAutoControls();
    this._refreshAutoStatusDefault();
    this._syncAutoRunningUI();
  }

  _applyModelsPayload(payload) {
    const data = payload || {};
    this.modelsLoading = false;
    this.modelsLoaded = true;
    this.models = Array.isArray(data.models) ? data.models : [];
    this.modelsAvailable = Boolean(data.available) && this.models.length > 0;
    this.modelsError = data.error || null;
    this.modelsWarning = data.warning || null;
    // Never fall back to a different model: only accept the server-selected id
    // when that card exists and is actually available (unavailable => no selection).
    const selectedModel = this.models.find((model) => model.id === data.selected && modelIsAvailable(model));
    this.selectedModelId = this.modelsAvailable && selectedModel ? selectedModel.id : null;
    this._autoError = null;
    this.autoPaused = false;
    this._renderModels();
    this._refreshAutoControls();
    this._refreshAutoStatusDefault();
    this._syncAutoRunningUI();
  }

  async _ensureModels({ force = false } = {}) {
    if (this.modelsLoaded && !force) return this.modelsAvailable;
    if (!force && this._modelsPromise) {
      this.modelsLoading = true;
      if (!this.modelsLoaded) this._renderModels();
      try {
        const payload = await this._modelsPromise;
        this._modelsPromise = null;
        this._applyModelsPayload(payload);
      } catch (error) {
        this._modelsPromise = null;
        this._handleModelsFailure(error);
      } finally {
        this.modelsLoading = false;
      }
      return this.modelsAvailable;
    }
    this.modelsLoading = true;
    this.modelsLoaded = false;
    this.modelsError = null;
    this._renderModels();
    const request = this.api.getModels();
    this._modelsPromise = request;
    try {
      const payload = await request;
      this._modelsPromise = null;
      this._applyModelsPayload(payload);
    } catch (error) {
      this._modelsPromise = null;
      this._handleModelsFailure(error);
    } finally {
      this.modelsLoading = false;
    }
    return this.modelsAvailable;
  }

  async _handleRefreshModels() {
    if (this._refreshingModels) return;
    this._refreshingModels = true;
    this.el.refreshModels.classList.add("is-spinning");
    this.el.refreshModels.disabled = true;
    try {
      this._autoError = null;
      const ok = await this._ensureModels({ force: true });
      if (this.mode === "auto") {
        if (ok && this.selectedModelId && this.state && !this.state.over && !this.overlayOpen) {
          this.autoPaused = false;
          this._setAutoStatus("running", `自动对弈中 · ${this._selectedModel()?.name || this.selectedModelId}`, this._countText());
          this._startAuto({ initialDelay: 120 });
        } else {
          this.autoPaused = false;
          this._refreshAutoStatusDefault();
        }
      }
      this._toast(ok ? `已加载 ${this.models.length} 个模型` : "未检测到可用的 RL 模型");
    } finally {
      this._refreshingModels = false;
      this.el.refreshModels.classList.remove("is-spinning");
      this.el.refreshModels.disabled = false;
      this._syncAutoRunningUI();
    }
  }

  async _handleModelSelect(modelId) {
    if (!modelId || !this.modelsAvailable || this._modelSelecting) return;
    const target = this.models.find((model) => model.id === modelId);
    if (!target || !modelIsAvailable(target)) return; // unavailable cards are disabled: never fall back
    if (modelId === this.selectedModelId) return;
    this._modelSelecting = true;
    const hadFocus = this.el.modelArea.contains(document.activeElement);
    const findCard = (id) => Array.from(this.el.modelArea.querySelectorAll(".model-card")).find((card) => card.dataset.modelId === id) || null;
    const card = findCard(modelId);
    if (card) card.setAttribute("aria-busy", "true");
    try {
      const payload = await this.api.selectModel(modelId);
      if (Array.isArray(payload.models) && payload.models.length) this.models = payload.models;
      const selected = this.models.find((model) => model.id === (payload.selected || modelId));
      this.selectedModelId = selected && modelIsAvailable(selected) ? selected.id : null;
      this.modelsWarning = null;
      this._autoError = null;
      this._renderModels();
      this._refreshAutoControls();
      if (hadFocus) {
        const active = this.el.modelArea.querySelector(".model-card[aria-checked=\"true\"]");
        if (active) active.focus({ preventScroll: true });
      }
      if (this.mode === "auto") {
        this.autoPaused = false; // switching model clears any user pause and resumes auto play
        const modelName = this._selectedModel()?.name || this.selectedModelId;
        if (this.autoRunning) {
          this._setAutoStatus("running", `自动对弈中 · ${modelName}`, this._countText());
        } else if (this.state && !this.state.over && !this.overlayOpen) {
          this._setAutoStatus("running", `自动对弈中 · ${modelName}`, this._countText());
          this._startAuto({ initialDelay: 100 });
        } else {
          this._refreshAutoStatusDefault();
        }
      }
      this._syncAutoRunningUI();
    } catch (error) {
      this._renderModels();
      if (hadFocus) {
        const active = findCard(this.selectedModelId) || this.el.modelArea.querySelector(".model-card:not([disabled])");
        if (active) active.focus({ preventScroll: true });
      }
      const message = (error && error.message) || "未知错误";
      this._autoError = message;
      this._toast(`切换模型失败：${message}`);
      this._setAutoStatus("error", `模型选择失败：${message}`);
      console.warn("[2048] model selection failed:", error);
    } finally {
      this._modelSelecting = false;
    }
  }

  _modelGroupPlan() {
    const hasAnyGroup = this.models.some((model) => typeof model.group === "string" && model.group.trim() !== "");
    if (!hasAnyGroup) return null;
    const groups = new Map();
    this.models.forEach((model, index) => {
      const groupName = typeof model.group === "string" && model.group.trim()
        ? model.group.trim()
        : UNGROUPED_MODEL_GROUP;
      let group = groups.get(groupName);
      if (!group) {
        group = { title: groupName, firstIndex: index, order: null, entries: [] };
        groups.set(groupName, group);
      }
      group.entries.push({ model, index });
      const rawOrder = model.group_order;
      if (rawOrder !== null && rawOrder !== undefined && rawOrder !== "") {
        const order = Number(rawOrder);
        if (Number.isFinite(order)) {
          group.order = group.order === null ? order : Math.min(group.order, order);
        }
      }
    });
    return Array.from(groups.values()).sort((a, b) => {
      const aExplicit = a.order !== null;
      const bExplicit = b.order !== null;
      if (aExplicit && bExplicit && a.order !== b.order) return a.order - b.order;
      if (aExplicit !== bExplicit) return aExplicit ? -1 : 1; // explicit group_order first
      return a.firstIndex - b.firstIndex; // missing group_order -> first-appearance order
    });
  }

  _modelCardHtml(model, { tabStop = false } = {}) {
    const unavailable = !modelIsAvailable(model);
    const reason = unavailable ? modelUnavailableReason(model) : "";
    const glyph = modelGlyphInfo(model);
    const checked = !unavailable && model.id === this.selectedModelId;
    const subParts = [];
    const normalizeLabel = (value) => String(value || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    const nameText = model.name || model.id;
    const groupText = typeof model.group === "string" ? model.group.trim() : "";
    const algorithmText = model.algorithm_label || model.algorithm || "";
    // Real providers expose `algorithm_label` (e.g. "TD-Afterstate"), which equals
    // the display name and would be redundant; only show it when it adds info.
    // Mock/legacy providers have no label, so their `algorithm` string is shown.
    const hasAlgorithmLabel = Boolean(model.algorithm_label);
    const algorithmIsDistinct = Boolean(algorithmText)
      && (!hasAlgorithmLabel || normalizeLabel(algorithmText) !== normalizeLabel(nameText));
    const games = formatGames(model.trained_games);
    const evalGames = model.eval_games !== null && model.eval_games !== undefined && Number(model.eval_games) > 0
      ? Number(model.eval_games)
      : null;
    const win = formatPercent(model.win_rate);
    const score = model.mean_score !== null && model.mean_score !== undefined
      ? `均分 ${formatCompact(model.mean_score)}`
      : "";
    let metric = "";
    if (unavailable) {
      subParts.push(reason);
      metric = '<span class="model-metric"><span class="model-unavailable-tag">不可用</span></span>';
    } else {
      if (algorithmIsDistinct) subParts.push(algorithmText);
      if (games) subParts.push(games);
      if (evalGames !== null) subParts.push(`评估 ${formatCompact(evalGames)} 局`);
      if (win || score) {
        metric = `<span class="model-metric">${win ? `<span class="model-win">胜率 ${escapeHtml(win)}</span>` : ""}${score ? `<span class="model-score">${escapeHtml(score)}</span>` : ""}</span>`;
      }
    }
    const labelParts = [];
    if (groupText) labelParts.push(groupText);
    labelParts.push(nameText);
    if (unavailable) {
      labelParts.push("不可用");
      labelParts.push(reason);
    } else {
      if (algorithmIsDistinct) labelParts.push(algorithmText);
      if (model.trained_games !== null && model.trained_games !== undefined) labelParts.push(`训练 ${formatInt(model.trained_games)} 局`);
      if (evalGames !== null) labelParts.push(`评估 ${formatInt(evalGames)} 局`);
      if (win) labelParts.push(`胜率 ${win}`);
      if (model.mean_score !== null && model.mean_score !== undefined) labelParts.push(`平均得分 ${formatInt(Math.round(Number(model.mean_score)))}`);
    }
    const ariaLabel = `${labelParts.join("，")}${model.description ? `。${model.description}` : ""}`;
    let title = model.description ? String(model.description) : "";
    if (unavailable) title = title ? `${title} · 不可用：${reason}` : `不可用：${reason}`;
    const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
    const tabindex = unavailable ? "-1" : (tabStop ? "0" : "-1");
    const disabledAttr = unavailable ? ' disabled aria-disabled="true" data-unavailable="true"' : "";
    const classAttr = unavailable ? "model-card model-card--unavailable" : "model-card";
    return [
      `<button type="button" class="${classAttr}" role="radio" aria-checked="${checked}" data-model-id="${escapeHtml(model.id)}" tabindex="${tabindex}" aria-label="${escapeHtml(ariaLabel)}"${disabledAttr}${titleAttr}>`,
      `  <span class="model-glyph" data-kind="${glyph.kind}" aria-hidden="true">${escapeHtml(glyph.letter)}</span>`,
      '  <span class="model-info">',
      `    <span class="model-name">${escapeHtml(nameText)}</span>`,
      `    <span class="model-sub">${escapeHtml(subParts.join(" · ") || "RL 模型")}</span>`,
      '  </span>',
      `  ${metric}`,
      '  <span class="model-radio" aria-hidden="true"></span>',
      '</button>',
    ].join("");
  }

  _renderModels() {
    const area = this.el.modelArea;
    if (!area) return;
    if (this.modelsLoading && !this.modelsLoaded) {
      area.innerHTML = '<div class="model-loading" role="status"><span class="spinner" aria-hidden="true"></span><span>正在读取模型列表…</span></div>';
      return;
    }
    if (!this.modelsAvailable) {
      const isError = Boolean(this.modelsError);
      const title = isError ? "模型列表加载失败" : "未检测到 RL 模型";
      const text = isError
        ? `无法读取模型列表：${escapeHtml(this.modelsError)}。你仍可手动游玩，或稍后重新检测。`
        : "没有检测到可用的本地模型权重。请确认 <code>online/data/weights.bin</code> 已随站点一起部署，然后点击「刷新模型列表」重试；现在仍可手动游玩。";
      area.innerHTML = [
        '<div class="model-empty" role="status">',
        '  <span class="model-empty-icon" aria-hidden="true"><svg class="icon"><use href="#i-cpu"></use></svg></span>',
        `  <span class="model-empty-title">${title}</span>`,
        `  <p class="model-empty-text">${text}</p>`,
        '  <div class="model-empty-actions">',
        '    <button class="model-empty-retry" type="button" data-action="retry-models">',
        '      <svg class="icon" aria-hidden="true"><use href="#i-refresh"></use></svg><span>重新检测</span>',
        '    </button>',
        '  </div>',
        '</div>',
      ].join("");
      return;
    }
    const groupPlan = this._modelGroupPlan();
    const displayModels = groupPlan
      ? groupPlan.flatMap((group) => group.entries.map((entry) => entry.model))
      : this.models;
    const selectedModel = displayModels.find((model) => model.id === this.selectedModelId && modelIsAvailable(model));
    const tabStopModel = selectedModel || displayModels.find((model) => modelIsAvailable(model)) || null;
    if (!groupPlan) {
      const cards = this.models.map((model) => this._modelCardHtml(model, { tabStop: model === tabStopModel }));
      area.innerHTML = `<div class="model-list" role="radiogroup" aria-label="RL 模型">${cards.join("")}</div>`;
      return;
    }
    const sections = groupPlan.map((group, groupIndex) => {
      const headingId = `model-group-title-${groupIndex}`;
      const cards = group.entries
        .map(({ model }) => this._modelCardHtml(model, { tabStop: model === tabStopModel }))
        .join("");
      return [
        `<div class="model-group" role="group" aria-labelledby="${headingId}" data-group="${escapeHtml(group.title)}">`,
        `  <p class="model-group-title" id="${headingId}">${escapeHtml(group.title)}</p>`,
        '  <div class="model-group-cards">',
        cards,
        '  </div>',
        '</div>',
      ].join("");
    }).join("");
    area.innerHTML = `<div class="model-list model-list--grouped" role="radiogroup" aria-label="RL 模型">${sections}</div>`;
  }

  _refreshAutoControls() {
    this.el.autoControls.hidden = !this.modelsAvailable;
    this._updateAutoBadge();
  }

  _updateAutoBadge() {
    const badge = this.el.autoBadge;
    if (this.modelsAvailable && this.models.length > 0) {
      badge.hidden = false;
      badge.textContent = String(this.models.length);
    } else {
      badge.hidden = true;
      badge.textContent = "";
    }
  }

  /* ====================================================================== */
  /*  Auto status UI                                                         */
  /* ====================================================================== */

  _setAutoStatus(state, text, count = "") {
    this.el.autoStatus.dataset.state = state;
    this.el.autoStatusText.textContent = text;
    this.el.autoStepCount.textContent = count || "";
  }

  _refreshAutoStatusDefault() {
    if (this.overlayOpen === "win") {
      this._setAutoStatus("waiting", "已达成 2048，继续后恢复自动对弈", this._countText());
      return;
    }
    if (this.state && this.state.over) {
      this._setAutoStatus("over", "对局结束，可开始新游戏", this._countText());
      return;
    }
    if (!this.modelsAvailable) {
      if (this.modelsError) this._setAutoStatus("error", "模型列表加载失败，请重试");
      else if (this.modelsLoading || !this.modelsLoaded) this._setAutoStatus("idle", "正在读取模型列表…");
      else this._setAutoStatus("idle", "尚未接入 RL 模型");
      return;
    }
    if (!this.selectedModelId) {
      this._setAutoStatus("error", this.modelsWarning ? `模型选择失败：${this.modelsWarning}` : "请选择一个模型");
      return;
    }
    if (this._autoError) {
      this._setAutoStatus("error", `自动落子失败：${this._autoError}`);
      return;
    }
    if (this.autoRunning) {
      this._setAutoStatus("running", `自动对弈中 · ${this._selectedModel()?.name || this.selectedModelId}`, this._countText());
      return;
    }
    if (this.autoPaused) {
      this._setAutoStatus("paused", "自动对弈已暂停", this._countText());
      return;
    }
    this._setAutoStatus("paused", this.mode === "auto" ? "自动对弈已暂停" : "切换到自动模式后开始自动对弈", this._countText());
  }

  _updateModeChip() {
    if (!this.el.modeChipText) return;
    let text = "手动";
    if (this.mode === "auto") {
      if (this.overlayOpen === "win") text = "自动 · 待继续";
      else if (this.state && this.state.over) text = "自动 · 已结束";
      else if (this.autoRunning) text = "自动 · 对弈中";
      else if (this.autoPaused) text = "自动 · 已暂停";
      else text = "自动";
    }
    this.el.modeChipText.textContent = text;
  }

  _syncAutoRunningUI() {
    this.el.app.dataset.autoRunning = String(Boolean(this.autoRunning));
    this.el.app.dataset.autoPaused = String(Boolean(this.autoPaused));
    this._updatePauseControl();
    this._updateModeChip();
  }

  /* The Pause/Resume button only exists in auto mode while the loop is running
     or paused; manual play, game over, win waiting and error states hide it. */
  _updatePauseControl() {
    const btn = this.el.autoPauseBtn;
    if (!btn) return;
    const paused = Boolean(this.autoPaused);
    const visible = this.mode === "auto"
      && (this.autoRunning || paused)
      && this.modelsAvailable
      && Boolean(this.selectedModelId)
      && Boolean(this.state)
      && !this.state.over
      && !this.overlayOpen;
    btn.hidden = !visible;
    btn.disabled = !visible;
    btn.dataset.paused = String(paused);
    this.el.autoPauseLabel.textContent = paused ? "继续" : "暂停";
    const aria = paused ? "继续自动对弈 (Resume)" : "暂停自动对弈 (Pause)";
    btn.setAttribute("aria-label", aria);
    btn.title = aria;
  }

  _syncTabs() {
    const isAuto = this.mode === "auto";
    this.el.tabManual.classList.toggle("is-active", !isAuto);
    this.el.tabAuto.classList.toggle("is-active", isAuto);
    this.el.tabManual.setAttribute("aria-selected", String(!isAuto));
    this.el.tabAuto.setAttribute("aria-selected", String(isAuto));
    this.el.tabManual.tabIndex = isAuto ? -1 : 0;
    this.el.tabAuto.tabIndex = isAuto ? 0 : -1;
    this.el.panelManual.hidden = isAuto;
    this.el.panelAuto.hidden = !isAuto;
  }

  /* ====================================================================== */
  /*  Overlays                                                               */
  /* ====================================================================== */

  _scheduleOverlay(kind, delay) {
    if (!OVERLAY_KINDS.has(kind)) return;
    this._cancelOverlayTimer();
    this._overlayTimer = window.setTimeout(() => {
      this._overlayTimer = null;
      this._showOverlay(kind);
    }, Math.max(0, delay));
  }

  _cancelOverlayTimer() {
    if (this._overlayTimer) {
      window.clearTimeout(this._overlayTimer);
      this._overlayTimer = null;
    }
  }

  _showOverlay(kind) {
    if (!OVERLAY_KINDS.has(kind)) return;
    this._cancelOverlayTimer();
    if (this._overlayHideTimer) {
      window.clearTimeout(this._overlayHideTimer);
      this._overlayHideTimer = null;
    }
    const overlay = this.el.overlay;
    this.overlayOpen = kind;
    this.autoPaused = false; // win / game-over overlays always clear a user pause
    overlay.dataset.kind = kind;
    const score = formatInt(this.state ? this.state.score : 0);
    const best = formatInt(this.best);
    if (kind === "win") {
      this.el.overlayIcon.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#i-sparkles"></use></svg>';
      this.el.overlayEyebrow.textContent = "GOAL REACHED";
      this.el.overlayTitle.textContent = "达成 2048";
      this.el.overlayDesc.innerHTML = `本局得分 <strong>${score}</strong> · 最佳 <strong>${best}</strong>。<br>继续挑战 4096 与更高分数。`;
      this.el.overlayPrimary.textContent = "继续游戏";
      this.el.overlayPrimary.dataset.action = "continue";
      this.el.overlaySecondary.textContent = "新游戏";
      this.el.overlaySecondary.dataset.action = "new";
    } else {
      const maxTile = formatInt(this.state ? this.state.maxTile : 0);
      this.el.overlayIcon.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#i-flag"></use></svg>';
      this.el.overlayEyebrow.textContent = "GAME OVER";
      this.el.overlayTitle.textContent = "游戏结束";
      this.el.overlayDesc.innerHTML = `本局得分 <strong>${score}</strong> · 最佳 <strong>${best}</strong>，最大方块 <strong>${maxTile}</strong>。`;
      this.el.overlayPrimary.textContent = "再来一局";
      this.el.overlayPrimary.dataset.action = "new";
      this.el.overlaySecondary.textContent = "查看棋盘";
      this.el.overlaySecondary.dataset.action = "dismiss";
    }
    if (!this._focusBeforeOverlay || this._focusBeforeOverlay === document.body) {
      this._focusBeforeOverlay = document.activeElement;
    }
    overlay.hidden = false;
    overlay.classList.remove("is-open");
    void overlay.offsetWidth;
    requestAnimationFrame(() => {
      if (this.overlayOpen === kind) overlay.classList.add("is-open");
    });
    window.setTimeout(() => {
      if (this.overlayOpen === kind) this.el.overlayPrimary.focus({ preventScroll: true });
    }, this.reducedMotion ? 0 : 90);
    this._refreshAutoStatusDefault();
    this._syncAutoRunningUI();
  }

  _closeOverlay({ immediate = false, restoreFocus = true } = {}) {
    const wasOpen = Boolean(this.overlayOpen);
    this.overlayOpen = null;
    const overlay = this.el.overlay;
    overlay.classList.remove("is-open");
    if (this._overlayHideTimer) {
      window.clearTimeout(this._overlayHideTimer);
      this._overlayHideTimer = null;
    }
    if (immediate || !wasOpen || this.reducedMotion) {
      overlay.hidden = true;
    } else {
      this._overlayHideTimer = window.setTimeout(() => {
        if (!this.overlayOpen) overlay.hidden = true;
        this._overlayHideTimer = null;
      }, 300);
    }
    if (immediate) {
      this._focusBeforeOverlay = null;
    } else if (restoreFocus) {
      const previous = this._focusBeforeOverlay;
      this._focusBeforeOverlay = null;
      const target = previous && previous !== document.body && document.contains(previous)
        ? previous
        : this.el.playfield;
      if (target && typeof target.focus === "function") target.focus({ preventScroll: true });
    }
    this._refreshAutoStatusDefault();
    this._syncAutoRunningUI();
  }

  _continueFromWin() {
    this._closeOverlay({ restoreFocus: false });
    if (this.state && this.state.over) {
      this._scheduleOverlay("over", this.reducedMotion ? 0 : 240);
      return;
    }
    if (this.mode === "auto" && this.modelsAvailable && this.selectedModelId) {
      const modelName = this._selectedModel()?.name || this.selectedModelId;
      this._setAutoStatus("running", `自动对弈中 · ${modelName}`, this._countText());
      this._startAuto({ initialDelay: 160 });
      this._syncAutoRunningUI();
    }
    this.el.playfield.focus({ preventScroll: true });
  }

  _dismissOverlay() {
    this._closeOverlay({ restoreFocus: false });
    this.el.playfield.focus({ preventScroll: true });
  }

  _trapOverlayFocus(event) {
    const focusable = [this.el.overlayPrimary, this.el.overlaySecondary].filter(
      (el) => el && !el.hidden && !el.disabled,
    );
    if (!focusable.length) return;
    const active = document.activeElement;
    const index = focusable.indexOf(active);
    if (event.shiftKey) {
      if (index <= 0) {
        event.preventDefault();
        focusable[focusable.length - 1].focus();
      }
    } else if (index === -1 || index === focusable.length - 1) {
      event.preventDefault();
      focusable[0].focus();
    }
  }

  /* ====================================================================== */
  /*  Theme / performance / speed                                            */
  /* ====================================================================== */

  _applyThemeUI() {
    const dark = this.theme === "dark";
    const button = this.el.themeToggle;
    button.setAttribute("aria-label", dark ? "切换到浅色模式" : "切换到深色模式");
    button.title = dark ? "切换到浅色模式" : "切换到深色模式";
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", dark ? "#0b0c18" : "#f4f1fb");
  }

  _setTheme(theme, { persist = false } = {}) {
    this.theme = theme === "dark" ? "dark" : "light";
    this.root.dataset.theme = this.theme;
    this.ambient.setTheme(this.theme);
    this._applyThemeUI();
    if (persist) {
      try { window.localStorage.setItem(STORAGE.theme, this.theme); } catch (error) { /* ignore */ }
    }
  }

  _toggleTheme() {
    this._setTheme(this.theme === "dark" ? "light" : "dark", { persist: true });
  }

  _applyPerfUI() {
    const button = this.el.perfToggle;
    button.setAttribute("aria-pressed", String(this.perfMode));
    button.setAttribute("aria-label", this.perfMode ? "性能模式（已开启）" : "性能模式");
    button.title = this.perfMode
      ? "性能模式已开启：已关闭背景动效与毛玻璃模糊，点击恢复"
      : "性能模式：关闭背景动效与毛玻璃模糊";
  }

  _setPerf(enabled, { persist = false, toast = false } = {}) {
    this.perfMode = Boolean(enabled);
    this.root.dataset.perf = this.perfMode ? "true" : "false";
    this.effectsEnabled = !this.reducedMotion && !this.perfMode;
    this.ambient.setEnabled(!this.perfMode);
    this.fx.setEnabled(this.effectsEnabled);
    this.board.setEffectsEnabled(this.effectsEnabled);
    this._applyPerfUI();
    if (persist) {
      try { window.localStorage.setItem(STORAGE.perf, this.perfMode ? "1" : "0"); } catch (error) { /* ignore */ }
    }
    if (toast) {
      this._toast(
        this.perfMode
          ? "性能模式已开启：已关闭背景动效与毛玻璃模糊"
          : "性能模式已关闭：已恢复完整视觉效果",
      );
    }
  }

  _togglePerf() {
    this._setPerf(!this.perfMode, { persist: true, toast: true });
  }

  _applySpeedUI() {
    const info = this._speedInfo();
    this.el.speedSlider.value = String(Math.round(info.slider));
    this.el.speedSlider.style.setProperty("--fill", `${info.slider}%`);
    this.el.speedReadout.textContent = `${info.multiplier.toFixed(1)}× · ${info.interval} ms`;
    this.el.speedSlider.setAttribute(
      "aria-valuetext",
      `${info.multiplier.toFixed(1)} 倍速，每步 ${info.interval} 毫秒`,
    );
  }

  _onSpeedInput(event) {
    const value = clamp(Number(event.target.value) || 0, 0, 100);
    this.speed = value;
    this._applySpeedUI();
    try { window.localStorage.setItem(STORAGE.speed, String(Math.round(value))); } catch (error) { /* ignore */ }
    this._wakeAutoSleep();
  }

  /* ====================================================================== */
  /*  Toast & announcements                                                  */
  /* ====================================================================== */

  _toast(message, duration = 2600) {
    const toast = this.el.toast;
    if (!toast) return;
    window.clearTimeout(this._toastTimer);
    window.clearTimeout(this._toastHideTimer);
    toast.textContent = message;
    toast.hidden = false;
    void toast.offsetWidth;
    requestAnimationFrame(() => toast.classList.add("is-visible"));
    this._toastTimer = window.setTimeout(() => {
      toast.classList.remove("is-visible");
      this._toastHideTimer = window.setTimeout(() => {
        toast.hidden = true;
      }, this.reducedMotion ? 0 : 260);
    }, duration);
  }

  _announce(message) {
    if (!this.el.liveRegion || !message) return;
    this.el.liveRegion.textContent = "";
    window.setTimeout(() => {
      if (this.el.liveRegion) this.el.liveRegion.textContent = message;
    }, 30);
  }

  _announceOutcome(outcome) {
    if (!outcome) return;
    const direction = DIRECTION_LABEL[outcome.action] || outcome.action || "";
    if (!outcome.moved) {
      this._announce(`无法向${direction}移动`);
      return;
    }
    const parts = [`向${direction}移动`];
    if (outcome.reward > 0) parts.push(`合并得分加 ${outcome.reward}`);
    parts.push(`当前得分 ${this.state ? this.state.score : 0}`);
    if (outcome.won_now) parts.push("达成 2048");
    if (outcome.over) parts.push("游戏结束");
    this._announce(parts.join("，"));
  }

  _handleError(error, fallback = "操作失败") {
    const message = (error && error.message) || fallback;
    console.warn("[2048]", fallback, error);
    this._toast(`${fallback}：${message}`, 3600);
  }

  _handleFatal(error) {
    console.warn("[2048] fatal:", error);
    this._toast("页面初始化失败，请刷新重试；若通过本地文件打开，请改用本地 HTTP 服务器访问。", 7000);
  }

  /* ====================================================================== */
  /*  Event wiring                                                           */
  /* ====================================================================== */

  _bindEvents() {
    this.el.themeToggle.addEventListener("click", () => this._toggleTheme());
    this.el.perfToggle.addEventListener("click", () => this._togglePerf());
    this.el.newGameBtn.addEventListener("click", () => this._newGame());

    this.el.overlayPrimary.addEventListener("click", () => {
      if (!this.overlayOpen) return;
      if (this.el.overlayPrimary.dataset.action === "continue") this._continueFromWin();
      else this._newGame();
    });
    this.el.overlaySecondary.addEventListener("click", () => {
      if (!this.overlayOpen) return;
      if (this.el.overlaySecondary.dataset.action === "new") this._newGame();
      else this._dismissOverlay();
    });

    this.el.tabManual.addEventListener("click", () => { this.setMode("manual"); });
    this.el.tabAuto.addEventListener("click", () => { this.setMode("auto"); });
    this.el.modeSwitch.addEventListener("keydown", (event) => this._onTabListKeyDown(event));

    this.el.refreshModels.addEventListener("click", () => { this._handleRefreshModels(); });
    this.el.autoPauseBtn.addEventListener("click", () => this._toggleAutoPause());
    this.el.modelArea.addEventListener("click", (event) => {
      const target = event.target instanceof Element ? event.target : null;
      if (!target) return;
      if (target.closest('[data-action="retry-models"]')) {
        this._handleRefreshModels();
        return;
      }
      const card = target.closest(".model-card");
      if (card && card.dataset.modelId) this._handleModelSelect(card.dataset.modelId);
    });
    this.el.modelArea.addEventListener("keydown", (event) => this._onModelListKeyDown(event));
    this.el.speedSlider.addEventListener("input", (event) => this._onSpeedInput(event));
    document.addEventListener("keydown", (event) => this._onKeyDown(event));
    this._bindSwipe();

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        this.ambient.stop();
      } else if (!this.perfMode && !this.reducedMotion) {
        this.ambient.start();
      }
    });

    const listen = (query, handler) => {
      if (typeof query.addEventListener === "function") query.addEventListener("change", handler);
      else if (typeof query.addListener === "function") query.addListener(handler);
    };
    listen(this._motionQuery, (event) => this._onMotionPreferenceChange(event));
    listen(this._darkQuery, (event) => this._onColorSchemeChange(event));
  }

  _bindSwipe() {
    const playfield = this.el.playfield;
    let start = null;
    playfield.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" && event.button !== 0) return;
      const target = event.target instanceof Element ? event.target : null;
      if (target && target.closest('button, a, input, [role="button"]')) return;
      if (this.overlayOpen) return;
      start = { x: event.clientX, y: event.clientY, id: event.pointerId };
      try { playfield.setPointerCapture(event.pointerId); } catch (error) { /* ignore */ }
    });
    const finish = (event) => {
      if (!start || event.pointerId !== start.id) return;
      const dx = event.clientX - start.x;
      const dy = event.clientY - start.y;
      start = null;
      try {
        if (playfield.hasPointerCapture(event.pointerId)) playfield.releasePointerCapture(event.pointerId);
      } catch (error) { /* ignore */ }
      if (Math.max(Math.abs(dx), Math.abs(dy)) < 22) return;
      if (this.mode !== "manual" || this.overlayOpen || !this.state || this.state.over) return;
      const action = Math.abs(dx) >= Math.abs(dy)
        ? (dx > 0 ? "right" : "left")
        : (dy > 0 ? "down" : "up");
      this._manualMove(action);
    };
    playfield.addEventListener("pointerup", finish);
    playfield.addEventListener("pointercancel", () => { start = null; });
    playfield.addEventListener("dragstart", (event) => event.preventDefault());
  }

  _onTabListKeyDown(event) {
    const keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"];
    if (!keys.includes(event.key)) return;
    event.preventDefault();
    event.stopPropagation();
    let targetMode;
    if (event.key === "Home") targetMode = "manual";
    else if (event.key === "End") targetMode = "auto";
    else targetMode = this.mode === "manual" ? "auto" : "manual";
    this.setMode(targetMode);
    if (targetMode === "manual") this.el.tabManual.focus({ preventScroll: true });
    else this.el.tabAuto.focus({ preventScroll: true });
  }

  _onModelListKeyDown(event) {
    const target = event.target instanceof Element ? event.target : null;
    const card = target ? target.closest(".model-card") : null;
    if (!card) return;
    const keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"];
    if (!keys.includes(event.key)) return;
    event.preventDefault();
    event.stopPropagation();
    // Unavailable cards are disabled and skipped: arrows roam the selectable cards only.
    const cards = Array.from(this.el.modelArea.querySelectorAll(".model-card"))
      .filter((el) => !el.disabled && el.getAttribute("aria-disabled") !== "true");
    if (!cards.length) return;
    const index = cards.indexOf(card);
    if (index === -1) return;
    let nextIndex = index;
    if (event.key === "ArrowLeft" || event.key === "ArrowUp") nextIndex = (index - 1 + cards.length) % cards.length;
    else if (event.key === "ArrowRight" || event.key === "ArrowDown") nextIndex = (index + 1) % cards.length;
    else if (event.key === "Home") nextIndex = 0;
    else nextIndex = cards.length - 1;
    const nextCard = cards[nextIndex];
    nextCard.focus({ preventScroll: true });
    if (nextCard.dataset.modelId) this._handleModelSelect(nextCard.dataset.modelId);
  }

  _onKeyDown(event) {
    if (event.defaultPrevented) return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target;
    if (target instanceof HTMLElement) {
      if (target.closest("input, textarea, select") || target.isContentEditable) return;
    }
    const key = event.key;
    if (this.overlayOpen) {
      if (key === "Escape") {
        event.preventDefault();
        if (this.overlayOpen === "win") this._continueFromWin();
        else this._dismissOverlay();
        return;
      }
      if (key === "r" || key === "R") {
        event.preventDefault();
        this._newGame();
        return;
      }
      if (key === "Tab") {
        this._trapOverlayFocus(event);
        return;
      }
      return;
    }
    if (key === "r" || key === "R") {
      event.preventDefault();
      this._newGame();
      return;
    }
    if ((key === " " || key === "Spacebar") && target === this.el.playfield) {
      event.preventDefault();
      return;
    }
    const action = KEY_TO_ACTION[key];
    if (!action) return;
    event.preventDefault();
    if (this.mode !== "manual") return;
    this._manualMove(action);
  }

  _onMotionPreferenceChange(event) {
    this.reducedMotion = Boolean(event.matches);
    this.effectsEnabled = !this.reducedMotion && !this.perfMode;
    this.board.setReducedMotion(this.reducedMotion);
    this.board.setEffectsEnabled(this.effectsEnabled);
    this.ambient.setReducedMotion(this.reducedMotion);
    this.fx.setEnabled(this.effectsEnabled);
    if (this.reducedMotion) this.board.flushPending();
  }

  _onColorSchemeChange(event) {
    let stored = null;
    try { stored = window.localStorage.getItem(STORAGE.theme); } catch (error) { /* ignore */ }
    if (stored === "light" || stored === "dark") return;
    this._setTheme(event.matches ? "dark" : "light", { persist: false });
  }
}

// Expose the instance for debugging / automated UI smoke tests (non-essential).
window.__game2048 = new Game2048App();
