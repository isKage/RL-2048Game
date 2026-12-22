/**
 * In-browser replacement for GAME/static/js/api.js.
 *
 * The original Playground UI talked to a local Python HTTP server
 * (GAME/server.py + a PolicyProvider).  This static GitHub Pages build keeps
 * exactly the same method names and payload shapes, but every call is served
 * locally: the game engine is ./engine.js and the trained TD-Afterstate
 * n-tuple network is evaluated by ./policy.js from data/weights.bin.
 * There is no network request other than loading the static weight files.
 */

import { Game2048, ACTION_NAMES, coerceAction, randomSeed } from "./engine.js";
import { NtuplePolicy } from "./policy.js";

export class ApiError extends Error {
  constructor(message, { status = 0, code = "network_error", payload = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.payload = payload;
  }
}

const SERVICE_NAME = "RL-2048Game / online (GitHub Pages)";
const VERSION = "1.0.0";

export class GameApi {
  constructor(baseUrl = "") {
    this.baseUrl = String(baseUrl).replace(/\/$/, "");
    this.gameId = 0;
    this.game = null;
    this.policy = null;
    this.model = null;
    this.selectedModelId = null;
    this._policyPromise = null;
    this._startNewGame(null);
  }

  /* ------------------------------ helpers ------------------------------- */

  _startNewGame(seed) {
    const resolvedSeed = seed === null || seed === undefined ? randomSeed() : (Number(seed) >>> 0);
    this.game = new Game2048(resolvedSeed);
    this.gameId += 1;
    this.startedAt = Date.now();
  }

  _snapshot() {
    return { ...this.game.snapshot(), game_id: this.gameId };
  }

  _statePayload() {
    return { ok: true, ...this._snapshot() };
  }

  _movePayload(outcome) {
    const snapshot = this._snapshot();
    return {
      ok: true,
      ...snapshot,
      snapshot,
      outcome,
      // Convenience top-level aliases (same as GAME/server.py).
      action: outcome.action,
      changed: outcome.moved,
      moved: outcome.moved,
      reward: outcome.reward,
      won_now: outcome.won_now,
      new_tile: outcome.new_tile,
      merged: outcome.merges,
      transitions: outcome.transitions,
    };
  }

  _modelDescriptor(manifest) {
    const model = manifest.model || {};
    return {
      ...model,
      id: model.id || "post_decision_td_afterstate",
      name: model.name || "Post-Decision TD-Afterstate",
      group: model.group || "Post-Decision TD (500k)",
      group_order: model.group_order ?? 2,
      algorithm: model.algorithm || "td_afterstate",
      algorithm_label: model.algorithm_label || "TD-Afterstate (500k)",
      available: true,
    };
  }

  _modelsPayload() {
    return {
      ok: true,
      available: true,
      provider: true,
      models: [this.model],
      selected: this.selectedModelId,
      warning: null,
    };
  }

  _loadPolicy() {
    if (this.policy) return Promise.resolve(this.policy);
    if (!this._policyPromise) {
      this._policyPromise = NtuplePolicy.load()
        .then((policy) => {
          this.policy = policy;
          this.model = this._modelDescriptor(policy.manifest);
          if (!this.selectedModelId) this.selectedModelId = this.model.id;
          return policy;
        })
        .catch((error) => {
          this._policyPromise = null; // a later refresh can retry
          throw error;
        });
    }
    return this._policyPromise;
  }

  /* ---------------------------- API surface ----------------------------- */

  async getState() {
    return this._statePayload();
  }

  async newGame(seed = null) {
    if (seed !== null && seed !== undefined && !Number.isFinite(Number(seed))) {
      throw new ApiError("seed 必须是数字", { status: 400, code: "invalid_seed" });
    }
    this._startNewGame(seed);
    return this._statePayload();
  }

  async move(action) {
    let code;
    try {
      code = coerceAction(action);
    } catch (error) {
      throw new ApiError(
        `未知方向 ${String(action)}，可选：up / right / down / left`,
        { status: 400, code: "invalid_action" },
      );
    }
    const outcome = this.game.move(code);
    return this._movePayload(outcome);
  }

  async getModels() {
    try {
      await this._loadPolicy();
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      throw new ApiError(`模型权重加载失败：${message}`, { status: 0, code: "model_load_failed" });
    }
    return this._modelsPayload();
  }

  async selectModel(modelId) {
    await this.getModels();
    if (modelId !== this.model.id) {
      throw new ApiError(`未知模型 ${String(modelId)}`, { status: 404, code: "unknown_model" });
    }
    this.selectedModelId = modelId;
    return {
      ok: true,
      selected: modelId,
      model: this.model,
      models: [this.model],
    };
  }

  async autoStep() {
    if (this.game.over) {
      throw new ApiError("本局已经结束，开始新游戏继续挑战吧。", {
        status: 409,
        code: "game_over",
        payload: { snapshot: this._snapshot() },
      });
    }
    let policy;
    try {
      policy = await this._loadPolicy();
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      throw new ApiError(`模型权重加载失败：${message}`, { status: 0, code: "model_load_failed" });
    }
    const legal = this.game.legalActions();
    if (!legal.length) {
      this.game.over = true;
      throw new ApiError("本局已经结束，开始新游戏继续挑战吧。", {
        status: 409,
        code: "game_over",
        payload: { snapshot: this._snapshot() },
      });
    }
    const choice = policy.chooseAction(this.game.board);
    let action = choice ? choice.action : legal[0];
    let fallback = false;
    if (!legal.includes(action)) {
      action = legal[0];
      fallback = true;
    }
    const outcome = this.game.move(action);
    const payload = this._movePayload(outcome);
    payload.requested_action = choice ? ACTION_NAMES[choice.action] : null;
    payload.fallback = fallback;
    payload.model = this.model;
    payload.model_id = this.model.id;
    payload.models = [this.model];
    return payload;
  }

  async health() {
    return {
      ok: true,
      provider: Boolean(this.policy),
      service: SERVICE_NAME,
      version: VERSION,
      game_id: this.gameId,
      static_ok: true,
    };
  }
}
