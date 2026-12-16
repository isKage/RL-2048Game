/**
 * Thin fetch wrapper for the GAME JSON API.
 * All failures are normalised into ApiError with a friendly Chinese message,
 * an HTTP status and the server error code (e.g. "game_over", "no_provider").
 */
export class ApiError extends Error {
  constructor(message, { status = 0, code = "network_error", payload = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.payload = payload;
  }
}

export class GameApi {
  constructor(baseUrl = "") {
    this.baseUrl = String(baseUrl).replace(/\/$/, "");
  }

  async _request(method, path, body) {
    const init = {
      method,
      cache: "no-store",
      headers: { Accept: "application/json" },
    };
    if (body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, init);
    } catch (cause) {
      throw new ApiError("无法连接到游戏服务器，请确认服务仍在运行。", {
        code: "network_error",
        payload: null,
      });
    }
    let payload = null;
    const text = await response.text();
    try {
      payload = text ? JSON.parse(text) : null;
    } catch (cause) {
      payload = null;
    }
    if (!response.ok || (payload && payload.ok === false)) {
      const code = (payload && payload.error) || `http_${response.status}`;
      const message = (payload && payload.message) || `请求失败（HTTP ${response.status}）`;
      throw new ApiError(message, { status: response.status, code, payload });
    }
    if (payload === null || typeof payload !== "object") {
      throw new ApiError("服务器返回了无法解析的响应。", {
        status: response.status,
        code: "bad_response",
      });
    }
    return payload;
  }

  getState() {
    return this._request("GET", "/api/state");
  }

  newGame(seed = null) {
    const body = seed === null || seed === undefined ? {} : { seed };
    return this._request("POST", "/api/new", body);
  }

  move(action) {
    return this._request("POST", "/api/move", { action });
  }

  getModels() {
    return this._request("GET", "/api/models");
  }

  selectModel(modelId) {
    return this._request("POST", "/api/select-model", { model: modelId });
  }

  autoStep() {
    return this._request("POST", "/api/auto/step", {});
  }

  health() {
    return this._request("GET", "/api/health");
  }
}
